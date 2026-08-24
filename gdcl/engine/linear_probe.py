"""The paper's evaluation protocol, kept intact for comparison.

Section III-A3: freeze the self-supervised encoder, attach a single fully
connected layer, train only that layer, repeat over 5 seeds and report mean +/-
std accuracy.

Neither of the datasets here ships classification labels, so the probe task is
derived from the masks: a crop is positive when the lesion covers at least
``pos_threshold`` of it and negative when it contains none of it.  That keeps
the paper's Table I / Table II reproducible while the segmentation results
carry the real claim.
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path
from typing import Dict, Optional

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from ..config import Config
from ..data.datasets import (PatchClassificationDataset, build_records,
                             subsample_labels)
from ..metrics import ClsMeter
from ..models.encoder import build_encoder
from ..utils import (JsonlWriter, get_device, get_logger, load_checkpoint,
                     set_seed)


def linear_probe(cfg: Config, encoder_ckpt: Optional[str] = None,
                 seed: int = 0, epochs: int = 200,
                 pos_threshold: float = 0.15) -> Dict[str, float]:
    set_seed(seed)
    device = get_device(cfg.device)
    out = cfg.run_dir / "probe" / f"seed{seed}"
    out.mkdir(parents=True, exist_ok=True)
    log = get_logger("gdcl.probe", out / "train.log")
    jsonl = JsonlWriter(out / "metrics.jsonl")

    train_recs = subsample_labels(build_records(cfg.data, "train"),
                                  cfg.data.label_fraction, cfg.data.label_seed)
    train_ds = PatchClassificationDataset(train_recs, cfg.data.ssl_size, True,
                                          pos_threshold, seed=seed)
    test_ds = PatchClassificationDataset(build_records(cfg.data, "test"),
                                         cfg.data.ssl_size, False,
                                         pos_threshold, seed=0)
    pin = device.type == "cuda"
    train_loader = DataLoader(train_ds, batch_size=cfg.ssl.batch_size,
                              shuffle=True, num_workers=cfg.seg.num_workers,
                              pin_memory=pin)
    test_loader = DataLoader(test_ds, batch_size=cfg.ssl.batch_size,
                             shuffle=False, num_workers=cfg.seg.num_workers,
                             pin_memory=pin)

    encoder = build_encoder(cfg.ssl.backbone, 3).to(device)
    origin = "random init"
    if encoder_ckpt:
        encoder.load_pretrained(load_checkpoint(encoder_ckpt)["encoder"],
                                strict=False)
        origin = f"pretrained ({Path(encoder_ckpt).parent.name})"
    # the paper freezes the encoder and trains one FC layer
    encoder.eval()
    for p in encoder.parameters():
        p.requires_grad_(False)

    head = nn.Linear(encoder.out_dim, 2).to(device)
    opt = torch.optim.Adam(head.parameters(), lr=1e-4)
    criterion = nn.CrossEntropyLoss()
    log.info(f"linear probe | encoder: {origin} | seed={seed} | "
             f"train crops {len(train_ds)} | test crops {len(test_ds)}")

    t0 = time.time()
    for epoch in range(epochs):
        head.train()
        total, seen = 0.0, 0
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            with torch.no_grad():
                f = encoder(x)
            loss = criterion(head(f), y)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            total += float(loss) * x.shape[0]
            seen += x.shape[0]
        if (epoch + 1) % 50 == 0:
            log.info(f"epoch {epoch+1}/{epochs} loss {total/max(seen,1):.4f}")
            jsonl.write(epoch=epoch + 1, loss=total / max(seen, 1))

    meter = ClsMeter(2)
    head.eval()
    with torch.no_grad():
        for x, y in test_loader:
            x, y = x.to(device), y.to(device)
            meter.update(head(encoder(x)), y)
    res = meter.compute()
    log.info(f"TEST accuracy {res['accuracy']:.4f} "
             f"balanced {res['balanced_accuracy']:.4f} "
             f"({(time.time()-t0)/60:.1f} min)")
    jsonl.write(split="test", **res)
    return res


def main() -> None:
    ap = argparse.ArgumentParser(description="paper-style frozen linear probe")
    ap.add_argument("--config", required=True)
    ap.add_argument("--encoder", default=None)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=200)
    ap.add_argument("--set", nargs="*", default=[])
    args = ap.parse_args()
    cfg = Config.load(args.config)
    if args.set:
        import yaml
        cfg.override({k: yaml.safe_load(v)
                      for k, v in (s.split("=", 1) for s in args.set)})
    print(linear_probe(cfg, args.encoder, args.seed, args.epochs))


if __name__ == "__main__":
    main()
