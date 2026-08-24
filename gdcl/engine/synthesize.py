"""Stage 1b - draw synthetic (image, pseudo-mask) samples and curate them.

The paper adds 20k generated images to the unlabelled pool without inspecting
them.  At 428 real images a meaningful share of draws are off-manifold, and a
bad sample is worse here than there because its mask channel will be used as
supervision.  So each candidate passes three filters:

1.  *mask plausibility* -- foreground area inside the range spanned by the real
    masks, and no more than a couple of connected components each of which is
    large enough to be a lesion rather than speckle;
2.  *discriminator realism* -- keep the top ``d_score_keep`` fraction by D score;
3.  *mask/RGB agreement* -- reject samples whose mask channel is nearly
    constant (the generator sometimes emits an empty or full mask).

The surviving bank is written to a single .npz so it loads instantly and the
whole thing can be version-controlled by hash.
"""
from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np
import torch

from ..config import Config
from ..data.datasets import (build_records, decode_mask_channel,
                             foreground_stats)
from ..models.stylegan import Discriminator, Generator
from ..utils import get_device, get_logger, set_seed


# --------------------------------------------------------------------------- #
def load_generator(ckpt_path: str | Path, device, use_ema: bool = True
                   ) -> Tuple[Generator, Optional[Discriminator], Dict]:
    ck = torch.load(ckpt_path, map_location=device, weights_only=False)
    cfg = Config.from_dict(ck["cfg"])
    img_channels = ck.get("img_channels", 4)
    res = ck.get("resolution", cfg.data.gan_size)
    g = Generator(cfg.gan.z_dim, cfg.gan.w_dim, res, img_channels,
                  cfg.gan.mapping_layers, cfg.gan.channel_base,
                  cfg.gan.channel_max).to(device)
    g.load_state_dict(ck["g_ema"] if use_ema else ck["g"])
    g.eval()
    d = None
    if "d" in ck:
        d = Discriminator(res, img_channels, cfg.gan.channel_base,
                          cfg.gan.channel_max).to(device)
        d.load_state_dict(ck["d"])
        d.eval()
    return g, d, {"cfg": cfg, "img_channels": img_channels, "resolution": res}


# --------------------------------------------------------------------------- #
def connected_components(mask: np.ndarray) -> Tuple[int, np.ndarray]:
    """Label 4-connected components with a union-find pass (no OpenCV needed)."""
    h, w = mask.shape
    labels = np.zeros((h, w), np.int32)
    parent: list[int] = [0]

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[max(ra, rb)] = min(ra, rb)

    nxt = 1
    for y in range(h):
        for x in range(w):
            if not mask[y, x]:
                continue
            up = labels[y - 1, x] if y > 0 else 0
            left = labels[y, x - 1] if x > 0 else 0
            if up and left:
                labels[y, x] = min(up, left)
                union(up, left)
            elif up or left:
                labels[y, x] = up or left
            else:
                labels[y, x] = nxt
                parent.append(nxt)
                nxt += 1

    if nxt == 1:
        return 0, labels
    roots = np.array([find(i) for i in range(nxt)], np.int32)
    remap = {r: i + 1 for i, r in enumerate(sorted(set(roots[1:].tolist())))}
    out = np.zeros_like(labels)
    for i in range(1, nxt):
        out[labels == i] = remap[roots[i]]
    return len(remap), out


def mask_is_plausible(mask: np.ndarray, min_area: float, max_area: float,
                      max_components: int, min_component_area: float
                      ) -> Tuple[bool, str]:
    area = float(mask.mean())
    if area < min_area:
        return False, "area_low"
    if area > max_area:
        return False, "area_high"
    # downsample before the component pass; we only need topology
    small = mask[::2, ::2]
    n, labels = connected_components(small)
    if n == 0:
        return False, "empty"
    sizes = np.bincount(labels.ravel())[1:] / labels.size
    big = int((sizes >= min_component_area).sum())
    if big == 0:
        return False, "speckle"
    if big > max_components:
        return False, "fragmented"
    return True, "ok"


# --------------------------------------------------------------------------- #
@torch.no_grad()
def synthesize(cfg: Config, gan_ckpt: str | Path, seed: int = 0,
               out_path: Optional[Path] = None) -> Path:
    set_seed(seed)
    device = get_device(cfg.device)
    out_dir = cfg.run_dir / "synth"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = Path(out_path) if out_path else out_dir / "bank.npz"
    log = get_logger("gdcl.synth", out_dir / "synthesize.log")

    g, d, meta = load_generator(gan_ckpt, device)
    has_mask = meta["img_channels"] > 3

    sc = cfg.synth
    min_area, max_area = sc.min_area, sc.max_area
    if has_mask and sc.curate and (min_area is None or max_area is None):
        stats = foreground_stats(build_records(cfg.data, "train"))
        min_area = min_area if min_area is not None else max(stats["p01"] * 0.5,
                                                             1e-4)
        max_area = max_area if max_area is not None else min(stats["p99"] * 1.5,
                                                             0.95)
        log.info(f"real mask area: mean={stats['mean']:.4f} "
                 f"p01={stats['p01']:.4f} p99={stats['p99']:.4f} -> "
                 f"keep [{min_area:.4f}, {max_area:.4f}]")

    images, masks, scores = [], [], []
    reasons: Dict[str, int] = {}
    drawn = 0
    target = sc.num_samples
    max_draws = target * 20

    while len(images) < target and drawn < max_draws:
        n = min(sc.batch_size, max(1, (target - len(images)) * 2))
        z = g.sample_z(n, device)
        img = g(z, truncation_psi=sc.truncation_psi)
        drawn += n
        dscore = d(img).cpu().numpy() if d is not None else np.zeros(n)

        rgb = ((img[:, :3].clamp(-1, 1) + 1) * 127.5).round().to(torch.uint8)
        rgb = rgb.permute(0, 2, 3, 1).cpu().numpy()
        if has_mask:
            # class indices, not just foreground -- see decode_mask_channel
            m = decode_mask_channel(img[:, 3], cfg.data.num_classes,
                                    sc.mask_threshold)
            m = m.cpu().numpy().astype(np.uint8)
        else:
            m = np.zeros(rgb.shape[:3], np.uint8)

        for i in range(n):
            if has_mask and sc.curate:
                ok, why = mask_is_plausible((m[i] > 0).astype(np.uint8),
                                            min_area, max_area,
                                            sc.max_components,
                                            sc.min_component_area)
                reasons[why] = reasons.get(why, 0) + 1
                if not ok:
                    continue
            else:
                reasons["ok"] = reasons.get("ok", 0) + 1
            images.append(rgb[i]); masks.append(m[i])
            scores.append(float(dscore[i]))
            if len(images) >= target:
                break

    images = np.stack(images) if images else np.zeros((0, 1, 1, 3), np.uint8)
    masks = np.stack(masks) if len(masks) else np.zeros((0, 1, 1), np.uint8)
    scores = np.asarray(scores, np.float32)

    # discriminator-realism filter, applied last so the area filter does the
    # cheap work first
    if d is not None and sc.curate and 0.0 < sc.d_score_keep < 1.0 and len(scores):
        thr = float(np.quantile(scores, 1.0 - sc.d_score_keep))
        keep = scores >= thr
        log.info(f"D-score filter: keep {int(keep.sum())}/{len(scores)} "
                 f"(threshold {thr:.3f})")
        images, masks, scores = images[keep], masks[keep], scores[keep]

    np.savez_compressed(out_path, images=images, masks=masks, scores=scores,
                        truncation_psi=np.float32(sc.truncation_psi))
    kept = len(images)
    log.info(f"drew {drawn}, kept {kept} ({kept/max(drawn,1):.1%}) -> {out_path}")
    log.info("reject reasons: " + ", ".join(
        f"{k}={v}" for k, v in sorted(reasons.items(), key=lambda kv: -kv[1])))
    if kept:
        log.info(f"kept mask: foreground={float((masks>0).mean()):.4f} "
                 f"class values={sorted(np.unique(masks).tolist())}")
    return out_path


def main() -> None:
    ap = argparse.ArgumentParser(description="sample and curate the GAN bank")
    ap.add_argument("--config", required=True)
    ap.add_argument("--gan", required=True, help="path to gan.pt")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=None)
    ap.add_argument("--set", nargs="*", default=[])
    args = ap.parse_args()
    cfg = Config.load(args.config)
    if args.set:
        import yaml
        cfg.override({k: yaml.safe_load(v)
                      for k, v in (s.split("=", 1) for s in args.set)})
    synthesize(cfg, args.gan, args.seed, args.out)


if __name__ == "__main__":
    main()
