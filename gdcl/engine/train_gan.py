"""Stage 1 - train the joint image+mask GAN.

The generator's output has four channels: RGB plus a mask channel, both in
[-1, 1].  Learning p(image, mask) jointly is what lets a synthetic sample act
as supervision later; it also means the discriminator sees whether a lesion's
appearance and its outline agree, which is a useful extra constraint at this
data scale.
"""
from __future__ import annotations

import argparse
import math
import time
from pathlib import Path
from typing import Optional

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from ..config import Config
from ..data.datasets import GANImageDataset, build_records
from ..models.ada import AdaAugment
from ..models.stylegan import (Discriminator, Generator, d_logistic_loss,
                               g_nonsaturating_loss, r1_penalty)
from ..utils import (EMA, JsonlWriter, get_device, get_logger, infinite,
                     save_checkpoint, set_seed)


def train_gan(cfg: Config, seed: int = 0,
              resume: Optional[str] = None) -> Path:
    set_seed(seed)
    device = get_device(cfg.device)
    out = cfg.run_dir / "gan"
    out.mkdir(parents=True, exist_ok=True)
    log = get_logger("gdcl.gan", out / "train.log")
    jsonl = JsonlWriter(out / "metrics.jsonl")

    img_channels = 4 if cfg.gan.joint_mask else 3
    records = build_records(cfg.data, "train")
    dataset = GANImageDataset(records, cfg.data.gan_size, cfg.gan.joint_mask,
                              num_classes=cfg.data.num_classes)
    loader = DataLoader(dataset, batch_size=cfg.gan.batch_size, shuffle=True,
                        drop_last=True, num_workers=cfg.ssl.num_workers,
                        pin_memory=device.type == "cuda", persistent_workers=False)
    stream = infinite(loader)

    g = Generator(cfg.gan.z_dim, cfg.gan.w_dim, cfg.data.gan_size,
                  img_channels, cfg.gan.mapping_layers,
                  cfg.gan.channel_base, cfg.gan.channel_max).to(device)
    d = Discriminator(cfg.data.gan_size, img_channels,
                      cfg.gan.channel_base, cfg.gan.channel_max).to(device)
    g_ema = EMA(g, decay=0.0)                 # decay set per-step from ema_kimg

    opt_g = torch.optim.Adam(g.parameters(), lr=cfg.gan.lr,
                             betas=(cfg.gan.beta1, cfg.gan.beta2))
    opt_d = torch.optim.Adam(d.parameters(), lr=cfg.gan.lr,
                             betas=(cfg.gan.beta1, cfg.gan.beta2))

    ada = AdaAugment(p=0.0).to(device) if cfg.gan.ada else None

    start_kimg = 0.0
    if resume:
        ck = torch.load(resume, map_location=device, weights_only=False)
        g.load_state_dict(ck["g"]); d.load_state_dict(ck["d"])
        g_ema.module.load_state_dict(ck["g_ema"])
        opt_g.load_state_dict(ck["opt_g"]); opt_d.load_state_dict(ck["opt_d"])
        if ada is not None and "ada_p" in ck:
            ada.p.fill_(ck["ada_p"])
        start_kimg = ck.get("kimg", 0.0)
        log.info(f"resumed from {resume} at {start_kimg:.1f} kimg")

    log.info(f"{len(dataset)} real images | {img_channels}ch @ "
             f"{cfg.data.gan_size}px | num_ws={g.num_ws} | device={device}")

    batch = cfg.gan.batch_size
    kimg = start_kimg
    step = 0
    t0 = time.time()
    next_log = kimg + cfg.gan.log_every_kimg
    next_snap = kimg + cfg.gan.snapshot_kimg
    r1_every = 16                                   # lazy regularisation
    last_rt = float("nan")

    while kimg < cfg.gan.total_kimg:
        real = next(stream).to(device, non_blocking=True)

        # ---------------- discriminator ---------------- #
        with torch.no_grad():
            z = g.sample_z(batch, device)
            fake = g(z, style_mixing_prob=cfg.gan.style_mixing_prob)
        real_in = ada(real) if ada is not None else real
        fake_in = ada(fake) if ada is not None else fake

        real_logits = d(real_in)
        fake_logits = d(fake_in)
        loss_d = d_logistic_loss(real_logits, fake_logits)

        opt_d.zero_grad(set_to_none=True)
        loss_d.backward()
        opt_d.step()

        r1_val = 0.0
        if cfg.gan.r1_gamma > 0 and step % r1_every == 0:
            real_r1 = (real_in if ada is None else ada(real)).detach() \
                .requires_grad_(True)
            logits = d(real_r1)
            pen = r1_penalty(logits, real_r1)
            loss_r1 = (cfg.gan.r1_gamma / 2) * pen * r1_every
            opt_d.zero_grad(set_to_none=True)
            loss_r1.backward()
            opt_d.step()
            r1_val = float(pen.detach())

        # ---------------- generator -------------------- #
        z = g.sample_z(batch, device)
        fake = g(z, update_w_avg=True,
                 style_mixing_prob=cfg.gan.style_mixing_prob)
        fake_in = ada(fake) if ada is not None else fake
        loss_g = g_nonsaturating_loss(d(fake_in))

        opt_g.zero_grad(set_to_none=True)
        loss_g.backward()
        opt_g.step()

        # ---------------- ema + ada -------------------- #
        decay = 0.5 ** (batch / max(cfg.gan.ema_kimg * 1000.0, 1e-8))
        g_ema.update(g, decay=decay)

        if ada is not None and step % cfg.gan.ada_interval == 0:
            last_rt = ada.tune(real_logits, cfg.gan.ada_target,
                               batch * cfg.gan.ada_interval, cfg.gan.ada_kimg)

        step += 1
        kimg += batch / 1000.0
        d_val, g_val = float(loss_d.detach()), float(loss_g.detach())

        if kimg >= next_log:
            next_log = kimg + cfg.gan.log_every_kimg
            msg = (f"kimg {kimg:7.1f}/{cfg.gan.total_kimg} | "
                   f"d {d_val:.3f} | g {g_val:.3f} | r1 {r1_val:.3f}")
            if ada is not None:
                msg += f" | ada_p {float(ada.p):.3f} | rt {last_rt:+.3f}"
            msg += f" | {(time.time()-t0)/60:.1f} min"
            log.info(msg)
            jsonl.write(kimg=kimg, loss_d=d_val, loss_g=g_val, r1=r1_val,
                        ada_p=float(ada.p) if ada else 0.0, rt=last_rt)

        if kimg >= next_snap or kimg >= cfg.gan.total_kimg:
            next_snap = kimg + cfg.gan.snapshot_kimg
            ckpt = out / "gan.pt"
            save_checkpoint(ckpt, g=g.state_dict(), d=d.state_dict(),
                            g_ema=g_ema.state_dict(),
                            opt_g=opt_g.state_dict(), opt_d=opt_d.state_dict(),
                            ada_p=float(ada.p) if ada else 0.0, kimg=kimg,
                            cfg=cfg.to_dict(), img_channels=img_channels,
                            resolution=cfg.data.gan_size)
            _save_preview(g_ema.module, out / f"preview_{int(kimg):05d}.png",
                          device, img_channels)

    log.info(f"done in {(time.time()-t0)/60:.1f} min -> {out/'gan.pt'}")
    return out / "gan.pt"


# --------------------------------------------------------------------------- #
@torch.no_grad()
def _save_preview(g: Generator, path: Path, device, img_channels: int,
                  n: int = 8) -> None:
    """Grid of samples; when a mask channel exists, show it as a red overlay."""
    from PIL import Image
    g.eval()
    z = g.sample_z(n, device)
    img = g(z, truncation_psi=0.8)
    rgb = ((img[:, :3].clamp(-1, 1) + 1) / 2)
    if img_channels > 3:
        m = (img[:, 3:4] > 0).float()
        overlay = rgb.clone()
        overlay[:, 0:1] = overlay[:, 0:1] * (1 - 0.5 * m) + 0.5 * m
        rgb = torch.cat([rgb, overlay], dim=0)
    grid = rgb.cpu().numpy().transpose(0, 2, 3, 1)
    rows = 2 if img_channels > 3 else 1
    h, w = grid.shape[1:3]
    canvas = np.zeros((rows * h, n * w, 3), np.float32)
    for i, tile in enumerate(grid):
        r, c = i // n, i % n
        canvas[r * h:(r + 1) * h, c * w:(c + 1) * w] = tile
    Image.fromarray((canvas * 255).astype(np.uint8)).save(path)
    g.train()


def main() -> None:
    ap = argparse.ArgumentParser(description="train the joint image+mask GAN")
    ap.add_argument("--config", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--resume", default=None)
    ap.add_argument("--set", nargs="*", default=[],
                    help="dotted overrides, e.g. gan.total_kimg=200")
    args = ap.parse_args()
    cfg = Config.load(args.config)
    if args.set:
        cfg.override(_parse_overrides(args.set))
    train_gan(cfg, args.seed, args.resume)


def _parse_overrides(items):
    import yaml
    return {k: yaml.safe_load(v) for k, v in (s.split("=", 1) for s in items)}


if __name__ == "__main__":
    main()
