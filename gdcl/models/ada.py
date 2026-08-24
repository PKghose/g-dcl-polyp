"""Adaptive discriminator augmentation (Karras et al., 2020), condensed.

With only a few hundred real images the discriminator memorises the training
set within a few hundred kimg and the generator collapses.  ADA counters this
by showing *augmented* images to D -- both real and fake -- and tuning the
augmentation probability p online so that D's outputs on real data stay at a
target level of overfitting.

The augmentations here are the "leak-free" geometric + colour subset:
horizontal flip, 90-degree rotation, integer translation, isotropic scale, and
brightness / contrast / saturation.  Every op is applied per-sample with
probability p, and geometry goes through a single composed affine warp so the
mask channel stays registered with RGB.
"""
from __future__ import annotations

import math
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


class AdaAugment(nn.Module):
    def __init__(self, p: float = 0.0, xflip: float = 1.0, rotate90: float = 1.0,
                 translate: float = 1.0, scale: float = 1.0,
                 brightness: float = 1.0, contrast: float = 1.0,
                 saturation: float = 1.0, translate_max: float = 0.125,
                 scale_std: float = 0.2):
        super().__init__()
        self.register_buffer("p", torch.tensor(float(p)))
        self.xflip, self.rotate90 = xflip, rotate90
        self.translate, self.scale = translate, scale
        self.brightness, self.contrast = brightness, contrast
        self.saturation = saturation
        self.translate_max, self.scale_std = translate_max, scale_std

    # ------------------------------------------------------------------ #
    def _mask(self, b, prob, device):
        """Per-sample 0/1 selector: apply this op with probability p*prob."""
        return (torch.rand(b, device=device) < self.p * prob).float()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if float(self.p) <= 0.0:
            return x
        b, c, h, w = x.shape
        dev, dt = x.device, x.dtype

        # ---- geometry: build one affine matrix per sample ---------------- #
        theta = torch.eye(2, 3, device=dev, dtype=dt).unsqueeze(0).repeat(b, 1, 1)

        if self.xflip > 0:
            m = self._mask(b, self.xflip, dev)
            sign = 1.0 - 2.0 * m * (torch.rand(b, device=dev) < 1.0).float()
            theta[:, 0, 0] *= sign

        if self.rotate90 > 0:
            m = self._mask(b, self.rotate90, dev)
            k = torch.randint(0, 4, (b,), device=dev).float() * m
            ang = k * (math.pi / 2)
            cos, sin = torch.cos(ang), torch.sin(ang)
            rot = torch.zeros(b, 2, 3, device=dev, dtype=dt)
            rot[:, 0, 0], rot[:, 0, 1] = cos, -sin
            rot[:, 1, 0], rot[:, 1, 1] = sin, cos
            theta = _compose(rot, theta)

        if self.scale > 0:
            m = self._mask(b, self.scale, dev)
            s = torch.exp2(torch.randn(b, device=dev, dtype=dt) * self.scale_std)
            s = torch.where(m > 0, s, torch.ones_like(s))
            theta[:, 0, 0] *= s
            theta[:, 0, 1] *= s
            theta[:, 1, 0] *= s
            theta[:, 1, 1] *= s

        if self.translate > 0:
            m = self._mask(b, self.translate, dev)
            t = (torch.rand(b, 2, device=dev, dtype=dt) * 2 - 1) \
                * self.translate_max * m.unsqueeze(1)
            theta[:, :, 2] += t

        grid = F.affine_grid(theta, x.shape, align_corners=False)
        x = F.grid_sample(x, grid, mode="bilinear", padding_mode="reflection",
                          align_corners=False)

        # ---- colour: RGB only, so a mask channel is never distorted ------ #
        rgb = x[:, :3]
        if self.brightness > 0:
            m = self._mask(b, self.brightness, dev).view(b, 1, 1, 1)
            rgb = rgb + m * torch.randn(b, 1, 1, 1, device=dev, dtype=dt) * 0.2
        if self.contrast > 0:
            m = self._mask(b, self.contrast, dev).view(b, 1, 1, 1)
            f = torch.exp2(torch.randn(b, 1, 1, 1, device=dev, dtype=dt) * 0.5)
            f = torch.where(m > 0, f, torch.ones_like(f))
            mean = rgb.mean(dim=(1, 2, 3), keepdim=True)
            rgb = (rgb - mean) * f + mean
        if self.saturation > 0:
            m = self._mask(b, self.saturation, dev).view(b, 1, 1, 1)
            f = torch.exp2(torch.randn(b, 1, 1, 1, device=dev, dtype=dt) * 1.0)
            f = torch.where(m > 0, f, torch.ones_like(f))
            grey = rgb.mean(dim=1, keepdim=True)
            rgb = (rgb - grey) * f + grey
        x = torch.cat([rgb, x[:, 3:]], dim=1) if c > 3 else rgb
        return x

    # ------------------------------------------------------------------ #
    @torch.no_grad()
    def tune(self, real_logits: torch.Tensor, target: float,
             num_images: int, ada_kimg: float) -> float:
        """Nudge p toward the overfitting target using r_t = E[sign(D(real))]."""
        rt = real_logits.detach().sign().mean().item()
        adjust = (rt - target) * num_images / max(ada_kimg * 1000.0, 1.0)
        self.p.copy_((self.p + adjust).clamp_(0.0, 1.0))
        return rt


def _compose(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Compose two (B, 2, 3) affine matrices: result = a @ b (homogeneous)."""
    b_ = torch.cat([b, torch.tensor([0.0, 0.0, 1.0], device=b.device,
                                    dtype=b.dtype).view(1, 1, 3)
                    .repeat(b.shape[0], 1, 1)], dim=1)
    a_ = torch.cat([a, torch.tensor([0.0, 0.0, 1.0], device=a.device,
                                    dtype=a.dtype).view(1, 1, 3)
                    .repeat(a.shape[0], 1, 1)], dim=1)
    return torch.bmm(a_, b_)[:, :2]
