"""Stage 3 - segmentation fine-tuning and evaluation.

The pretrained ResNet trunk becomes the U-Net encoder.  Two knobs mirror the
paper's protocol and its extension:

*   ``seg.freeze_encoder`` reproduces the paper's frozen-feature evaluation
    (only the decoder learns), which isolates representation quality;
*   ``seg.synthetic_supervision`` mixes GAN (image, pseudo-mask) pairs into the
    labelled batches -- possible only because the generator models the joint
    distribution.

Model selection is on validation Dice; the reported numbers come from the test
split using the selected checkpoint.
"""
from __future__ import annotations

import argparse
import copy
import time
from pathlib import Path
from typing import Dict, Optional

import torch
from torch.utils.data import DataLoader

from ..config import Config
from ..data.datasets import (ConcatWithRatio, SegmentationDataset,
                             SyntheticPairDataset, build_records,
                             subsample_labels)
from ..losses import SegLoss
from ..metrics import SegMeter
from ..models.unet import UNet
from ..models.encoder import build_encoder
from ..utils import (JsonlWriter, get_device, get_logger, load_checkpoint,
                     save_checkpoint, set_seed)


def build_loaders(cfg: Config, synth_bank: Optional[str], seed: int):
    train_recs = subsample_labels(build_records(cfg.data, "train"),
                                  cfg.data.label_fraction, cfg.data.label_seed)
    train_ds = SegmentationDataset(train_recs, cfg.data.image_size, True,
                                   cfg.data.num_classes)
    if synth_bank and cfg.seg.synthetic_supervision > 0:
        extra = SyntheticPairDataset(synth_bank, cfg.data.image_size, True,
                                     cfg.data.num_classes)
        train_ds = ConcatWithRatio(train_ds, extra,
                                   cfg.seg.synthetic_supervision, seed)

    val_ds = SegmentationDataset(build_records(cfg.data, "valid"),
                                 cfg.data.image_size, False, cfg.data.num_classes)
    test_ds = SegmentationDataset(build_records(cfg.data, "test"),
                                  cfg.data.image_size, False, cfg.data.num_classes)

    pin = cfg.device.startswith("cuda")
    mk = lambda ds, sh, bs: DataLoader(ds, batch_size=bs, shuffle=sh,
                                       num_workers=cfg.seg.num_workers,
                                       pin_memory=pin, drop_last=sh and len(ds) > bs)
    return (mk(train_ds, True, cfg.seg.batch_size),
            mk(val_ds, False, max(1, cfg.seg.batch_size)),
            mk(test_ds, False, max(1, cfg.seg.batch_size)),
            len(train_recs))


def finetune_segmentation(cfg: Config, encoder_ckpt: Optional[str] = None,
                          synth_bank: Optional[str] = None, seed: int = 0,
                          tag: str = "seg") -> Dict[str, float]:
    set_seed(seed)
    device = get_device(cfg.device)
    out = cfg.run_dir / tag / f"seed{seed}"
    out.mkdir(parents=True, exist_ok=True)
    log = get_logger("gdcl.seg", out / "train.log")
    jsonl = JsonlWriter(out / "metrics.jsonl")

    train_loader, val_loader, test_loader, n_labelled = build_loaders(
        cfg, synth_bank, seed)

    encoder = build_encoder(cfg.ssl.backbone, 3)
    origin = "random init"
    if encoder_ckpt:
        state = load_checkpoint(encoder_ckpt)["encoder"]
        encoder.load_pretrained(state, strict=False)
        origin = f"pretrained ({Path(encoder_ckpt).parent.name})"
    model = UNet(encoder, cfg.seg.decoder_channels, cfg.data.num_classes).to(device)

    if cfg.seg.freeze_encoder:
        for p in model.encoder.parameters():
            p.requires_grad_(False)
        model.encoder.eval()

    enc_params = [p for p in model.encoder.parameters() if p.requires_grad]
    dec_params = [p for n, p in model.named_parameters()
                  if not n.startswith("encoder.") and p.requires_grad]
    groups = [{"params": dec_params, "lr": cfg.seg.lr}]
    if enc_params:
        groups.append({"params": enc_params,
                       "lr": cfg.seg.lr * cfg.seg.encoder_lr_mult})
    opt = torch.optim.AdamW(groups, weight_decay=cfg.seg.weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=cfg.seg.epochs)
    criterion = SegLoss(cfg.data.num_classes, cfg.seg.bce_weight,
                        cfg.seg.dice_weight)
    use_amp = cfg.seg.amp and device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    log.info(f"encoder: {origin} | labelled train images: {n_labelled} "
             f"(fraction {cfg.data.label_fraction}) | frozen="
             f"{cfg.seg.freeze_encoder} | synth_sup="
             f"{cfg.seg.synthetic_supervision} | seed={seed}")

    best = {"dice": -1.0, "epoch": -1}
    best_state = None
    patience = 0
    t0 = time.time()

    for epoch in range(cfg.seg.epochs):
        model.train()
        if cfg.seg.freeze_encoder:
            model.encoder.eval()
        total, seen = 0.0, 0
        for x, y in train_loader:
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            with torch.amp.autocast("cuda", enabled=use_amp):
                loss, _ = criterion(model(x), y)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            total += float(loss) * x.shape[0]
            seen += x.shape[0]
        sched.step()

        val = evaluate(model, val_loader, device, cfg.data.num_classes, use_amp)
        jsonl.write(epoch=epoch + 1, train_loss=total / max(seen, 1), **val)

        if val["dice"] > best["dice"]:
            best = {"dice": val["dice"], "epoch": epoch + 1}
            best_state = copy.deepcopy(model.state_dict())
            patience = 0
        else:
            patience += 1

        if (epoch + 1) % 10 == 0 or epoch == 0:
            log.info(f"epoch {epoch+1:4d}/{cfg.seg.epochs} | "
                     f"loss {total/max(seen,1):.4f} | val dice {val['dice']:.4f} "
                     f"| val iou {val['iou']:.4f} | best {best['dice']:.4f} "
                     f"@{best['epoch']} | {(time.time()-t0)/60:.1f} min")

        if cfg.seg.early_stop_patience and patience >= cfg.seg.early_stop_patience:
            log.info(f"early stop at epoch {epoch+1} "
                     f"(no val gain for {patience} epochs)")
            break

    if best_state is not None:
        model.load_state_dict(best_state)
    test = evaluate(model, test_loader, device, cfg.data.num_classes, use_amp)
    log.info("TEST | " + " | ".join(f"{k} {v:.4f}" for k, v in test.items()
                                    if k != "n"))
    save_checkpoint(out / "model.pt", model=model.state_dict(),
                    test=test, val_best=best, cfg=cfg.to_dict(), seed=seed)
    jsonl.write(split="test", **test)
    return {**test, "val_dice": best["dice"], "best_epoch": best["epoch"],
            "n_labelled": n_labelled}


@torch.no_grad()
def evaluate(model, loader, device, num_classes: int,
             use_amp: bool = False) -> Dict[str, float]:
    model.eval()
    meter = SegMeter(num_classes)
    for x, y in loader:
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        with torch.amp.autocast("cuda", enabled=use_amp):
            logits = model(x)
        meter.update(logits.float(), y)
    return meter.compute()


def main() -> None:
    ap = argparse.ArgumentParser(description="segmentation fine-tuning")
    ap.add_argument("--config", required=True)
    ap.add_argument("--encoder", default=None, help="ssl encoder.pt")
    ap.add_argument("--bank", default=None, help="synthetic bank .npz")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--tag", default="seg")
    ap.add_argument("--set", nargs="*", default=[])
    args = ap.parse_args()
    cfg = Config.load(args.config)
    if args.set:
        import yaml
        cfg.override({k: yaml.safe_load(v)
                      for k, v in (s.split("=", 1) for s in args.set)})
    res = finetune_segmentation(cfg, args.encoder, args.bank, args.seed, args.tag)
    print({k: round(v, 4) if isinstance(v, float) else v
           for k, v in res.items()})


if __name__ == "__main__":
    main()
