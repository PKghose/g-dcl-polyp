"""Precomputed bank of style-paired samples.

Generating style pairs inside the training loop runs the full generator twice
per step, which measured at ~82% of G-DCL pretraining wall-clock (6.6 h/arm vs
46 min for SimCLR on the same data).  The generator is frozen, so those samples
can be drawn once and reused -- exactly as the unlabelled image pool is reused
across epochs.

A bank of N pairs reused over 120 epochs sees each pair about as often as the
3,928-image pool sees each image, so this is the same reuse regime rather than
a weaker one.  Arrays are stored uncompressed and opened with mmap, so the bank
costs disk rather than RAM.

The cache is keyed by (style_split, N, truncation), because the split is what
defines the pair: the style-split-0 control needs its own bank.
"""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Optional, Tuple

import numpy as np
import torch


class StyleBank:
    """Memory-mapped (view_a, view_b, mask) triples in generator space."""

    def __init__(self, root: Path):
        self.root = Path(root)
        self.a = np.load(self.root / "view_a.npy", mmap_mode="r")
        self.b = np.load(self.root / "view_b.npy", mmap_mode="r")
        self.mask = np.load(self.root / "mask.npy", mmap_mode="r")
        self.meta = json.loads((self.root / "meta.json").read_text())
        if not (len(self.a) == len(self.b) == len(self.mask)):
            raise ValueError(f"ragged style bank at {self.root}")

    def __len__(self) -> int:
        return len(self.a)

    def sample(self, n: int, device, generator: Optional[torch.Generator] = None
               ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """n random pairs as (rgb_a, rgb_b, mask) — RGB in [-1,1], mask in {0,1}."""
        idx = torch.randint(0, len(self), (n,), generator=generator).numpy()
        idx.sort()                      # sorted gather is far kinder to mmap
        to = lambda arr: torch.from_numpy(np.ascontiguousarray(arr[idx]))
        a = to(self.a).to(device).permute(0, 3, 1, 2).float() / 127.5 - 1.0
        b = to(self.b).to(device).permute(0, 3, 1, 2).float() / 127.5 - 1.0
        m = to(self.mask).to(device).unsqueeze(1).float()
        return a, b, m


# --------------------------------------------------------------------------- #
def bank_dir(gan_ckpt: str | Path, split: int, size: int,
             truncation: float) -> Path:
    return (Path(gan_ckpt).parent / "style_bank" /
            f"split{split}_n{size}_psi{truncation:g}")


@torch.no_grad()
def build_bank(generator, gan_ckpt: str | Path, split: int, size: int,
               truncation: float, device, batch: int = 32,
               num_classes: int = 1, mask_threshold: float = 0.0,
               log=None) -> Path:
    """Draw `size` style pairs and write them to a memory-mappable cache."""
    from ..data.datasets import decode_mask_channel

    out = bank_dir(gan_ckpt, split, size, truncation)
    out.mkdir(parents=True, exist_ok=True)
    res = generator.img_resolution

    a_mm = np.lib.format.open_memmap(out / "view_a.npy", mode="w+",
                                     dtype=np.uint8, shape=(size, res, res, 3))
    b_mm = np.lib.format.open_memmap(out / "view_b.npy", mode="w+",
                                     dtype=np.uint8, shape=(size, res, res, 3))
    m_mm = np.lib.format.open_memmap(out / "mask.npy", mode="w+",
                                     dtype=np.uint8, shape=(size, res, res))

    t0 = time.time()
    done = 0
    while done < size:
        n = min(batch, size - done)
        z = generator.sample_z(n, device)
        img_a, img_b = generator.style_pair(z, style_split=split,
                                            truncation_psi=truncation,
                                            share_noise=True)
        to_u8 = lambda t: (((t[:, :3].clamp(-1, 1) + 1) * 127.5).round()
                           .to(torch.uint8).permute(0, 2, 3, 1).cpu().numpy())
        a_mm[done:done + n] = to_u8(img_a)
        b_mm[done:done + n] = to_u8(img_b)
        m_mm[done:done + n] = (decode_mask_channel(
            img_a[:, 3], num_classes, mask_threshold) > 0
        ).to(torch.uint8).cpu().numpy()
        done += n
        if log and (done % (batch * 50) == 0 or done == size):
            log.info(f"  style bank {done}/{size} "
                     f"({(time.time()-t0)/60:.1f} min)")

    a_mm.flush(); b_mm.flush(); m_mm.flush()
    del a_mm, b_mm, m_mm

    # a pair whose two views are identical carries no learning signal; record
    # the spread so a degenerate bank is visible rather than silent
    a = np.load(out / "view_a.npy", mmap_mode="r")
    b = np.load(out / "view_b.npy", mmap_mode="r")
    k = min(256, size)
    diff = float(np.abs(a[:k].astype(np.int16) - b[:k].astype(np.int16)).mean() / 127.5)
    fg = float((np.load(out / "mask.npy", mmap_mode="r")[:k] > 0).mean())

    (out / "meta.json").write_text(json.dumps({
        "size": size, "resolution": res, "style_split": split,
        "truncation_psi": truncation, "num_ws": int(generator.num_ws),
        "mean_view_diff": round(diff, 5), "mask_foreground": round(fg, 5),
        "built_seconds": round(time.time() - t0, 1),
    }, indent=2))
    if log:
        log.info(f"  style bank ready: {size} pairs @ {res}px, "
                 f"view diff {diff:.4f}, mask fg {fg:.4f}, "
                 f"{(time.time()-t0)/60:.1f} min -> {out}")
    return out


def build_or_load(generator, gan_ckpt, split: int, size: int,
                  truncation: float, device, num_classes: int = 1,
                  mask_threshold: float = 0.0, log=None) -> Optional[StyleBank]:
    """Return a cached bank, building it if absent. size<=0 disables banking."""
    if size <= 0:
        return None
    out = bank_dir(gan_ckpt, split, size, truncation)
    if (out / "meta.json").is_file():
        bank = StyleBank(out)
        if log:
            log.info(f"  style bank (cached): {len(bank)} pairs, "
                     f"view diff {bank.meta.get('mean_view_diff')}")
        return bank
    if log:
        log.info(f"  building style bank: {size} pairs, split={split} "
                 f"(one-off; reused by every later run with this split)")
    build_bank(generator, gan_ckpt, split, size, truncation, device,
               num_classes=num_classes, mask_threshold=mask_threshold, log=log)
    return StyleBank(out)
