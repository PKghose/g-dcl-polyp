"""Stage 2 - self-supervised pretraining.

Four settings share this file, so the ablation is a config switch:

  ssl.method = "none"    no pretraining (random init) -- paper's Table I row 1
  ssl.method = "simclr"  instance-level NT-Xent
  ssl.method = "byol"    instance-level BYOL
  ssl.method = "gdcl"    instance-level + dense correspondence (this project)

``ssl.use_synthetic`` toggles the paper's "w/ DA": generated images join the
unlabelled pool.  ``ssl.dense_weight`` toggles the contribution: style-paired
GAN views supply dense positives that no photometric augmentation can produce.
"""
from __future__ import annotations

import argparse
import math
import time
from pathlib import Path
from typing import Optional, Tuple

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from ..config import Config
from ..data.datasets import (SyntheticViewsDataset, UnlabeledViewsDataset,
                             ViewsConcat, build_records, decode_mask_channel)
from ..data.transforms import gan_to_ssl, photometric_only
from ..losses import (byol_loss, dense_correspondence_loss, nt_xent,
                      region_contrast_loss)
from ..models.encoder import build_encoder
from ..models.ssl_heads import BYOL, GDCL, SimCLR
from ..utils import (JsonlWriter, get_device, get_logger, save_checkpoint,
                     set_seed)
from .style_bank import build_or_load
from .synthesize import load_generator


# --------------------------------------------------------------------------- #
def shared_geometric(a: torch.Tensor, b: torch.Tensor, mask: torch.Tensor,
                     scale: Tuple[float, float] = (0.6, 1.0)):
    """Apply ONE random crop/flip to both views and the mask.

    Correspondence survives because the transform is identical; what varies
    between the two views stays purely photometric plus the generator's own
    fine-layer resampling.
    """
    n = a.shape[0]
    dev, dt = a.device, a.dtype
    s = torch.empty(n, device=dev, dtype=dt).uniform_(*scale)
    flip = torch.where(torch.rand(n, device=dev) < 0.5, -1.0, 1.0).to(dt)
    max_shift = (1 - s).clamp_min(0)
    tx = (torch.rand(n, device=dev, dtype=dt) * 2 - 1) * max_shift
    ty = (torch.rand(n, device=dev, dtype=dt) * 2 - 1) * max_shift

    theta = torch.zeros(n, 2, 3, device=dev, dtype=dt)
    theta[:, 0, 0] = s * flip
    theta[:, 1, 1] = s
    theta[:, 0, 2] = tx
    theta[:, 1, 2] = ty

    grid = F.affine_grid(theta, a.shape, align_corners=False)
    warp = lambda x, m: F.grid_sample(x, grid, mode=m,
                                      padding_mode="reflection",
                                      align_corners=False)
    mgrid = F.affine_grid(theta, mask.shape, align_corners=False)
    mask = F.grid_sample(mask, mgrid, mode="nearest",
                         padding_mode="reflection", align_corners=False)
    return warp(a, "bilinear"), warp(b, "bilinear"), mask


# --------------------------------------------------------------------------- #
def pretrain(cfg: Config, gan_ckpt: Optional[str] = None,
             synth_bank: Optional[str] = None, seed: int = 0) -> Optional[Path]:
    method = cfg.ssl.method
    if method == "none":
        return None

    set_seed(seed)
    device = get_device(cfg.device)
    out = cfg.run_dir / f"ssl_{method}"
    out.mkdir(parents=True, exist_ok=True)
    log = get_logger("gdcl.ssl", out / "train.log")
    jsonl = JsonlWriter(out / "metrics.jsonl")

    # ---------------- unlabelled pool ---------------- #
    parts = [UnlabeledViewsDataset(build_records(cfg.data, "train"),
                                   cfg.data.ssl_size)]
    n_real = len(parts[0])
    n_synth = 0
    if cfg.ssl.use_synthetic and synth_bank:
        syn = SyntheticViewsDataset(synth_bank, cfg.data.ssl_size)
        n_synth = len(syn)
        if n_synth:
            parts.append(syn)
    pool = ViewsConcat(parts)
    # drop_last would silently yield zero batches when the pool is smaller than
    # one batch: the epoch loop would never run and a randomly initialised
    # encoder would be saved with no error and all-zero logged losses.
    drop_last = len(pool) > cfg.ssl.batch_size
    loader = DataLoader(pool, batch_size=cfg.ssl.batch_size, shuffle=True,
                        drop_last=drop_last, num_workers=cfg.ssl.num_workers,
                        pin_memory=device.type == "cuda")
    if len(loader) == 0:
        raise RuntimeError(
            f"unlabelled pool has {len(pool)} items but the loader yields no "
            f"batches at batch_size={cfg.ssl.batch_size}")
    log.info(f"unlabelled pool: {n_real} real + {n_synth} synthetic "
             f"= {len(pool)} ({len(loader)} batches/epoch"
             f"{'' if drop_last else ', last batch kept'})")
    if len(pool) < 2 * cfg.ssl.batch_size:
        log.info(f"WARNING: only {len(loader)} batch(es) per epoch -- "
                 f"contrastive learning needs many negatives; consider "
                 f"lowering ssl.batch_size")

    # ---------------- model -------------------------- #
    encoder = build_encoder(cfg.ssl.backbone, 3).to(device)
    if method == "simclr":
        model = SimCLR(encoder, cfg.ssl.proj_dim, cfg.ssl.proj_hidden)
    elif method == "byol":
        model = BYOL(encoder, cfg.ssl.proj_dim, cfg.ssl.proj_hidden,
                     cfg.ssl.byol_tau)
    elif method == "gdcl":
        model = GDCL(encoder, cfg.ssl.proj_dim, cfg.ssl.proj_hidden,
                     cfg.ssl.dense_dim, cfg.ssl.dense_feature_stride,
                     "simclr", cfg.ssl.byol_tau)
    else:
        raise ValueError(f"unknown ssl method {method!r}")
    model = model.to(device)

    opt = torch.optim.Adam(model.parameters(), lr=cfg.ssl.lr,
                           weight_decay=cfg.ssl.weight_decay)
    steps_per_epoch = max(1, len(loader))
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt, T_max=cfg.ssl.epochs * steps_per_epoch)

    # ---------------- style-pair source -------------- #
    generator = None
    style_bank = None
    use_dense = method == "gdcl" and cfg.ssl.dense_weight > 0
    if use_dense:
        if not gan_ckpt:
            raise ValueError("ssl.method='gdcl' needs --gan: the dense loss is "
                             "defined on style-paired generator samples")
        generator, _, meta = load_generator(gan_ckpt, device)
        for p in generator.parameters():
            p.requires_grad_(False)
        if meta["img_channels"] <= 3:
            raise ValueError("the dense branch needs a 4-channel (RGB+mask) "
                             "generator; retrain with gan.joint_mask=true")
        split = resolve_style_split(generator, cfg.ssl, log)
        log.info(f"style pairs: num_ws={generator.num_ws}, coarse=[0,{split}) "
                 f"shared (<= {_res_for_index(generator, split)}px), "
                 f"fine=[{split},{generator.num_ws}) resampled")
        style_bank = build_or_load(
            generator, gan_ckpt, split, cfg.ssl.style_bank_size,
            cfg.synth.truncation_psi, device, cfg.data.num_classes,
            cfg.synth.mask_threshold, log)

    log.info(f"method={method} epochs={cfg.ssl.epochs} "
             f"batch={cfg.ssl.batch_size} device={device}")

    t0 = time.time()
    for epoch in range(cfg.ssl.epochs):
        model.train()
        agg = {"loss": 0.0, "global": 0.0, "dense": 0.0, "region": 0.0}
        seen = 0
        for v1, v2 in loader:
            v1 = v1.to(device, non_blocking=True)
            v2 = v2.to(device, non_blocking=True)

            # ---- instance-level term (the paper's objective) ---- #
            if method == "byol":
                g_loss = byol_loss(model.online(v1), model.target(v2),
                                   model.online(v2), model.target(v1))
            elif method == "simclr":
                g_loss = nt_xent(model(v1), model(v2), cfg.ssl.temperature)
            else:
                z1, _ = model(v1)
                z2, _ = model(v2)
                g_loss = nt_xent(z1, z2, cfg.ssl.temperature)

            loss = cfg.ssl.global_weight * g_loss
            d_loss = r_loss = torch.zeros((), device=device)

            # ---- dense correspondence term (the contribution) ---- #
            if use_dense:
                d_loss, r_loss = _dense_step(model, generator, cfg,
                                             device, style_bank)
                loss = loss + cfg.ssl.dense_weight * (d_loss + 0.5 * r_loss)

            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            if method == "byol":
                model.update_target(_byol_tau(cfg, epoch))

            bs = v1.shape[0]
            seen += bs
            agg["loss"] += float(loss.detach()) * bs
            agg["global"] += float(g_loss.detach()) * bs
            agg["dense"] += float(d_loss.detach()) * bs
            agg["region"] += float(r_loss.detach()) * bs

        if (epoch + 1) % max(1, cfg.ssl.log_every) == 0 or epoch == 0 \
                or epoch == cfg.ssl.epochs - 1:
            rec = {k: v / max(seen, 1) for k, v in agg.items()}
            log.info(f"epoch {epoch+1:4d}/{cfg.ssl.epochs} | "
                     f"loss {rec['loss']:.4f} | global {rec['global']:.4f} | "
                     f"dense {rec['dense']:.4f} | region {rec['region']:.4f} | "
                     f"lr {sched.get_last_lr()[0]:.2e} | "
                     f"{(time.time()-t0)/60:.1f} min")
            jsonl.write(epoch=epoch + 1, **rec,
                        lr=sched.get_last_lr()[0])

    ckpt = out / "encoder.pt"
    save_checkpoint(ckpt, encoder=encoder.state_dict_for_transfer(),
                    method=method, cfg=cfg.to_dict(), seed=seed,
                    n_real=n_real, n_synth=n_synth)
    log.info(f"done in {(time.time()-t0)/60:.1f} min -> {ckpt}")
    return ckpt


# --------------------------------------------------------------------------- #
def resolve_style_split(generator, ssl_cfg, log=None) -> int:
    """Turn ``style_split_res`` into an index, leaving at least one fine block.

    If every layer ended up shared the two views would be identical and the
    dense loss would collapse to a no-op, so the split is clamped to leave the
    highest-resolution block resampled.
    """
    if ssl_cfg.style_split is not None:
        split = int(ssl_cfg.style_split)
    else:
        split = generator.synthesis.ws_index_for_resolution(
            ssl_cfg.style_split_res)
    hi = max(0, generator.num_ws - 3)
    if split > hi:
        if log:
            log.info(f"style_split {split} would share every layer at this "
                     f"resolution; clamping to {hi}")
        split = hi
    return max(0, min(split, generator.num_ws))


def _dense_step(model: GDCL, generator, cfg: Config, device, style_bank=None):
    """One dense-correspondence update from a style pair.

    Pairs come from the precomputed bank when there is one, otherwise straight
    from the generator. The bank is the same samples, just drawn once.
    """
    n = max(2, cfg.ssl.batch_size // 2)
    with torch.no_grad():
        if style_bank is not None:
            rgb_a, rgb_b, mask = style_bank.sample(n, device)
        else:
            split = resolve_style_split(generator, cfg.ssl)
            z = generator.sample_z(n, device)
            img_a, img_b = generator.style_pair(
                z, style_split=split,
                truncation_psi=cfg.synth.truncation_psi, share_noise=True)
            # foreground map for sampling: any non-background class counts
            mask = (decode_mask_channel(img_a[:, 3:4], cfg.data.num_classes,
                                        cfg.synth.mask_threshold) > 0).float()
            rgb_a, rgb_b = img_a[:, :3], img_b[:, :3]
        # occasionally fall back to a plain photometric pair so the encoder
        # never sees dense positives that differ *only* in generator style
        if torch.rand(()).item() > cfg.ssl.style_pair_prob:
            rgb_b = rgb_a
        rgb_a = photometric_only(rgb_a, 0.3)
        rgb_b = photometric_only(rgb_b, 0.3)
        rgb_a, rgb_b, mask = shared_geometric(rgb_a, rgb_b, mask)
        x_a = gan_to_ssl(rgb_a, cfg.data.ssl_size)
        x_b = gan_to_ssl(rgb_b, cfg.data.ssl_size)

    _, da = model(x_a, dense=True)
    _, db = model(x_b, dense=True)

    d_loss = dense_correspondence_loss(
        da, db, mask=mask, temperature=cfg.ssl.dense_temperature,
        num_points=cfg.ssl.dense_points,
        boundary_ratio=cfg.ssl.boundary_negative_ratio,
        exclude_radius=cfg.ssl.dense_exclude_radius)
    r_loss = region_contrast_loss(da, db, mask,
                                  temperature=cfg.ssl.dense_temperature)
    return d_loss, r_loss


def _byol_tau(cfg: Config, epoch: int) -> float:
    """Cosine ramp of the target decay, as in the BYOL paper."""
    base = cfg.ssl.byol_tau
    return 1 - (1 - base) * (math.cos(math.pi * epoch / cfg.ssl.epochs) + 1) / 2


def _res_for_index(generator, idx: int) -> int:
    """Resolution of the synthesis block that style index ``idx - 1`` drives."""
    syn = generator.synthesis
    if idx <= 0:
        return 0
    last = syn.resolutions[0]
    for res in syn.resolutions:
        if syn.ws_index_for_resolution(res) <= idx - 1:
            last = res
    return last


def main() -> None:
    ap = argparse.ArgumentParser(description="self-supervised pretraining")
    ap.add_argument("--config", required=True)
    ap.add_argument("--gan", default=None, help="gan.pt (required for gdcl)")
    ap.add_argument("--bank", default=None, help="synthetic bank .npz")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--set", nargs="*", default=[])
    args = ap.parse_args()
    cfg = Config.load(args.config)
    if args.set:
        import yaml
        cfg.override({k: yaml.safe_load(v)
                      for k, v in (s.split("=", 1) for s in args.set)})
    pretrain(cfg, args.gan, args.bank, args.seed)


if __name__ == "__main__":
    main()
