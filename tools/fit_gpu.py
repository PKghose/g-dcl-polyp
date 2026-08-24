#!/usr/bin/env python3
"""Measure what actually fits on this GPU, then write a config that does.

Guessing VRAM from a spec sheet is unreliable: the peak is driven by activation
memory and by the R1 double-backward, not by parameter count, and on Windows the
desktop compositor quietly holds several hundred MB before Python starts.

So this runs **real training steps** for each stage at a ladder of settings,
records `torch.cuda.max_memory_allocated`, backs off on OOM, and writes the
largest configuration that fits inside a safety margin.

    python tools/fit_gpu.py --config configs/polyp.yaml --out configs/polyp_mine.yaml

Add `--headroom 0.75` to leave more slack (default 0.85 of free VRAM), or
`--stages gan ssl` to probe only some stages.
"""
from __future__ import annotations

import argparse
import copy
import gc
import sys
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from gdcl.config import Config                                    # noqa: E402
from gdcl.losses import (SegLoss, dense_correspondence_loss,      # noqa: E402
                         nt_xent)
from gdcl.models.encoder import build_encoder                     # noqa: E402
from gdcl.models.ssl_heads import GDCL                            # noqa: E402
from gdcl.models.stylegan import (Discriminator, Generator,       # noqa: E402
                                  d_logistic_loss,
                                  g_nonsaturating_loss, r1_penalty)
from gdcl.models.unet import UNet                                 # noqa: E402


# --------------------------------------------------------------------------- #
def gpu_info() -> Tuple[Optional[torch.device], float]:
    """(device, free GB). Free is what is actually available right now."""
    if not torch.cuda.is_available():
        return None, 0.0
    dev = torch.device("cuda")
    free, total = torch.cuda.mem_get_info(dev)
    name = torch.cuda.get_device_name(dev)
    print(f"GPU: {name}")
    print(f"VRAM: {total/2**30:.2f} GB total, {free/2**30:.2f} GB free "
          f"({(total-free)/2**30:.2f} GB already in use)")
    if (total - free) / total > 0.25:
        print("      NOTE: a quarter of VRAM is already taken (desktop, "
              "browser, another process). Close what you can and re-run, or "
              "the probe will size everything down to fit alongside it.")
    return dev, free / 2**30


def measure(fn: Callable[[], None], dev: torch.device) -> Optional[float]:
    """Peak allocated GB for one call, or None if it OOMs."""
    if dev.type != "cuda":                      # --self-test path
        fn()
        return 0.0
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(dev)
    try:
        fn()
        torch.cuda.synchronize(dev)
        return torch.cuda.max_memory_allocated(dev) / 2**30
    except torch.cuda.OutOfMemoryError:
        return None
    except RuntimeError as exc:
        if "out of memory" not in str(exc).lower():
            raise
        return None
    finally:
        gc.collect()
        torch.cuda.empty_cache()


# --------------------------------------------------------------------------- #
GAN_LADDER: List[Tuple[int, int, int]] = [
    (128, 16384, 256), (128, 8192, 128), (128, 4096, 96), (64, 8192, 128)]
GAN_BATCHES = (16, 8, 4)
SSL_BATCHES = (256, 128, 96, 64, 32, 16)
SEG_SIZES = (192, 128)          # fallbacks below cfg.data.image_size
SEG_BATCHES = (16, 8, 4, 2)


def probe_gan(cfg: Config, dev, budget: float) -> Dict:
    """Ladder over (resolution, channel_max, batch), widest-that-fits wins."""
    print("\n=== Stage 1: GAN ===")
    ladder: List[Tuple[int, int, int, int]] = [
        (res, base, cmax, batch)
        for res, base, cmax in GAN_LADDER for batch in GAN_BATCHES]

    for res, base, cmax, batch in ladder:
        def step():
            g = Generator(cfg.gan.z_dim, cfg.gan.w_dim, res, 4,
                          cfg.gan.mapping_layers, base, cmax).to(dev)
            d = Discriminator(res, 4, base, cmax).to(dev)
            og = torch.optim.Adam(g.parameters(), lr=1e-3)
            od = torch.optim.Adam(d.parameters(), lr=1e-3)
            real = torch.randn(batch, 4, res, res, device=dev)
            with torch.no_grad():
                fake = g(g.sample_z(batch, dev))
            loss = d_logistic_loss(d(real), d(fake))
            od.zero_grad(set_to_none=True); loss.backward(); od.step()
            # the R1 double-backward is the real peak, so it must be measured
            r = real.detach().requires_grad_(True)
            pen = r1_penalty(d(r), r)
            od.zero_grad(set_to_none=True); pen.backward(); od.step()
            lg = g_nonsaturating_loss(d(g(g.sample_z(batch, dev))))
            og.zero_grad(set_to_none=True); lg.backward(); og.step()
            del g, d, og, od

        peak = measure(step, dev)
        tag = f"  res={res:<4} channel_max={cmax:<4} batch={batch:<3}"
        if peak is None:
            print(f"{tag} OOM")
            continue
        print(f"{tag} peak {peak:.2f} GB", end="")
        if peak <= budget:
            print("  <- selected")
            return {"data.gan_size": res, "gan.channel_base": base,
                    "gan.channel_max": cmax, "gan.batch_size": batch,
                    "_peak": round(peak, 2)}
        print(f"  (over the {budget:.2f} GB budget)")
    print("  nothing fit -- train the GAN on Colab instead (see README)")
    return {}


def probe_ssl(cfg: Config, dev, budget: float, gan_res: int) -> Dict:
    """G-DCL is the heaviest arm: two global views plus two dense views."""
    print("\n=== Stage 2: SSL pretraining (G-DCL, the heaviest arm) ===")
    size = cfg.data.ssl_size
    for batch in SSL_BATCHES:
        def step():
            enc = build_encoder(cfg.ssl.backbone, 3).to(dev)
            m = GDCL(enc, cfg.ssl.proj_dim, cfg.ssl.proj_hidden,
                     cfg.ssl.dense_dim, cfg.ssl.dense_feature_stride,
                     "simclr").to(dev)
            opt = torch.optim.Adam(m.parameters(), lr=1e-4)
            v1 = torch.randn(batch, 3, size, size, device=dev)
            v2 = torch.randn(batch, 3, size, size, device=dev)
            z1, _ = m(v1); z2, _ = m(v2)
            loss = nt_xent(z1, z2, cfg.ssl.temperature)
            nd = max(2, batch // 2)                       # the dense sub-batch
            xa = torch.randn(nd, 3, size, size, device=dev)
            xb = torch.randn(nd, 3, size, size, device=dev)
            mask = (torch.rand(nd, 1, gan_res, gan_res, device=dev) > .8).float()
            _, da = m(xa, dense=True)
            _, db = m(xb, dense=True)
            loss = loss + dense_correspondence_loss(
                da, db, mask, cfg.ssl.dense_temperature,
                cfg.ssl.dense_points, cfg.ssl.boundary_negative_ratio,
                cfg.ssl.dense_exclude_radius)
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
            del m, enc, opt

        peak = measure(step, dev)
        tag = f"  ssl_size={size:<4} batch={batch:<4}"
        if peak is None:
            print(f"{tag} OOM")
            continue
        print(f"{tag} peak {peak:.2f} GB", end="")
        if peak <= budget:
            print("  <- selected")
            if batch < 64:
                print(f"      WARNING: batch {batch} gives few negatives. "
                      f"Contrastive pretraining degrades below ~64; consider "
                      f"lowering data.ssl_size to 64 to buy batch size back.")
            return {"ssl.batch_size": batch, "_peak": round(peak, 2)}
        print(f"  (over the {budget:.2f} GB budget)")
    return {}


def probe_seg(cfg: Config, dev, budget: float) -> Dict:
    print("\n=== Stage 3: U-Net segmentation ===")
    amp = True
    sizes = [cfg.data.image_size] + [s for s in SEG_SIZES
                                     if s < cfg.data.image_size]
    for size in sizes:
        for batch in SEG_BATCHES:
            def step():
                enc = build_encoder(cfg.ssl.backbone, 3).to(dev)
                net = UNet(enc, cfg.seg.decoder_channels,
                           cfg.data.num_classes).to(dev)
                opt = torch.optim.AdamW(net.parameters(), lr=1e-4)
                scaler = torch.amp.GradScaler("cuda", enabled=amp)
                crit = SegLoss(cfg.data.num_classes)
                x = torch.randn(batch, 3, size, size, device=dev)
                y = (torch.rand(batch, 1, size, size, device=dev) > .85).float() \
                    if cfg.data.num_classes == 1 else \
                    torch.randint(0, cfg.data.num_classes,
                                  (batch, size, size), device=dev)
                with torch.amp.autocast("cuda", enabled=amp):
                    loss, _ = crit(net(x), y)
                opt.zero_grad(set_to_none=True)
                scaler.scale(loss).backward(); scaler.step(opt); scaler.update()
                del net, enc, opt

            peak = measure(step, dev)
            tag = f"  image_size={size:<4} batch={batch:<3}"
            if peak is None:
                print(f"{tag} OOM")
                continue
            print(f"{tag} peak {peak:.2f} GB", end="")
            if peak <= budget:
                print("  <- selected")
                out = {"seg.batch_size": batch, "seg.amp": True,
                       "_peak": round(peak, 2)}
                if size != cfg.data.image_size:
                    out["data.image_size"] = size
                    print(f"      NOTE: dropped to {size}px. Report the "
                          f"resolution alongside your Dice -- polyp numbers "
                          f"are not comparable across input sizes.")
                return out
            print(f"  (over the {budget:.2f} GB budget)")
    return {}


# --------------------------------------------------------------------------- #
def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--out", default=None, help="where to write the tuned config")
    ap.add_argument("--headroom", type=float, default=0.85,
                    help="fraction of free VRAM to target (default 0.85)")
    ap.add_argument("--stages", nargs="*", default=["gan", "ssl", "seg"],
                    choices=["gan", "ssl", "seg"])
    ap.add_argument("--self-test", action="store_true",
                    help="exercise the probe on CPU at tiny scale; checks the "
                         "probe itself works, measures nothing")
    args = ap.parse_args()

    if args.self_test:
        return _self_test(args.config)

    dev, free = gpu_info()
    if dev is None:
        print("No CUDA device visible to PyTorch.")
        print("  - check `nvidia-smi` runs")
        print("  - check torch was installed with a CUDA build "
              "(torch.__version__ should end in +cu###, not +cpu)")
        return 2

    budget = free * args.headroom
    print(f"Budget: {budget:.2f} GB ({args.headroom:.0%} of free)\n"
          f"Probing with real training steps -- brief spikes are expected.")

    cfg = Config.load(args.config)
    overrides: Dict[str, object] = {}
    peaks: Dict[str, float] = {}

    if "gan" in args.stages:
        r = probe_gan(cfg, dev, budget)
        peaks["gan"] = r.pop("_peak", float("nan"))
        overrides.update(r)
    gan_res = int(overrides.get("data.gan_size", cfg.data.gan_size))

    if "ssl" in args.stages:
        r = probe_ssl(cfg, dev, budget, gan_res)
        peaks["ssl"] = r.pop("_peak", float("nan"))
        overrides.update(r)
    if "seg" in args.stages:
        r = probe_seg(cfg, dev, budget)
        peaks["seg"] = r.pop("_peak", float("nan"))
        overrides.update(r)

    print("\n" + "=" * 60)
    if not overrides:
        print("Nothing fit at any setting. See the low-VRAM section of the "
              "README: run Stage 1 on Colab and only Stages 2-3 locally.")
        return 1

    print("Measured peaks:", ", ".join(f"{k} {v:.2f} GB"
                                       for k, v in peaks.items()))
    print("\nSettings chosen:")
    for k, v in overrides.items():
        print(f"  {k}: {v}")

    out = Path(args.out or args.config.replace(".yaml", "_fitted.yaml"))
    tuned = Config.from_dict(copy.deepcopy(cfg.to_dict()))
    tuned.override(overrides)
    tuned.run_name = f"{cfg.run_name}-fitted"
    tuned.save(out)
    print(f"\nWrote {out}. Run the pipeline with --config {out}.")
    print("If you still hit OOM mid-run, re-run with --headroom 0.7 "
          "(fragmentation grows over a long run).")
    return 0


def _self_test(config_path: str) -> int:
    """Run every probe body on CPU at toy scale, so the probe is itself tested."""
    global GAN_LADDER, GAN_BATCHES, SSL_BATCHES, SEG_SIZES, SEG_BATCHES
    dev = torch.device("cpu")
    cfg = Config.load(config_path)
    cfg.data.ssl_size = 32
    cfg.data.image_size = 64
    cfg.gan.z_dim = cfg.gan.w_dim = 32
    cfg.gan.mapping_layers = 2
    cfg.ssl.proj_dim = cfg.ssl.dense_dim = 16
    cfg.ssl.proj_hidden = 32
    cfg.ssl.dense_points = 8
    cfg.seg.decoder_channels = [64, 32, 16, 16, 8]

    GAN_LADDER = [(32, 1024, 32)]
    GAN_BATCHES = (2,)
    SSL_BATCHES = (4,)
    SEG_SIZES = ()
    SEG_BATCHES = (2,)

    print("self-test on CPU at toy scale (measures nothing; checks it runs)\n")
    try:
        results = {"gan": probe_gan(cfg, dev, 1e9),
                   "ssl": probe_ssl(cfg, dev, 1e9, 32),
                   "seg": probe_seg(cfg, dev, 1e9)}
    except Exception as exc:                                   # noqa: BLE001
        import traceback
        traceback.print_exc(limit=4)
        print(f"\nSELF-TEST FAILED: {type(exc).__name__}: {exc}")
        return 1
    missing = [k for k, v in results.items() if not v]
    if missing:
        print(f"\nSELF-TEST FAILED: no setting selected for {missing}")
        return 1
    for k, v in results.items():
        print(f"  {k} -> {v}")
    print("\nSELF-TEST PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
