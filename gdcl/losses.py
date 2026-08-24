"""Objectives.

Instance-level (the paper's): NT-Xent for SimCLR, cosine loss for BYOL.

Dense (this project's contribution): a correspondence InfoNCE over *style-paired*
GAN samples.  Because the two views share the coarse style vectors and the noise
maps, pixel (i, j) in view A and pixel (i, j) in view B depict the same piece of
anatomy under different appearance -- so they form a positive pair whose
negatives are *other locations in the same image*.  That is a much harder and
much more segmentation-relevant discrimination than "is this the same image",
and no photometric augmentation can supply it: colour jitter shifts every pixel
by the same transform, while resampling StyleGAN's fine layers resamples the
texture statistics themselves.
"""
from __future__ import annotations

from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


# --------------------------------------------------------------------------- #
# instance-level
# --------------------------------------------------------------------------- #
def nt_xent(z1: torch.Tensor, z2: torch.Tensor,
            temperature: float = 0.5) -> torch.Tensor:
    """SimCLR loss over 2N views; z1/z2 are assumed L2-normalised."""
    n = z1.shape[0]
    z = torch.cat([z1, z2], dim=0)
    sim = (z @ z.t()) / temperature
    sim.fill_diagonal_(float("-inf"))
    targets = torch.cat([torch.arange(n, 2 * n), torch.arange(0, n)]).to(z.device)
    return F.cross_entropy(sim, targets)


def byol_loss(p1, z2, p2, z1) -> torch.Tensor:
    """Symmetric negative cosine similarity, scaled to BYOL's 2-2cos form."""
    def one(p, z):
        return 2 - 2 * (F.normalize(p, dim=1) *
                        F.normalize(z.detach(), dim=1)).sum(dim=1)
    return (one(p1, z2) + one(p2, z1)).mean()


# --------------------------------------------------------------------------- #
# dense correspondence  (the contribution)
# --------------------------------------------------------------------------- #
def boundary_map(mask: torch.Tensor, kernel: int = 3) -> torch.Tensor:
    """Morphological gradient of a soft mask: high on the lesion boundary."""
    pad = kernel // 2
    dil = F.max_pool2d(mask, kernel, stride=1, padding=pad)
    ero = -F.max_pool2d(-mask, kernel, stride=1, padding=pad)
    return (dil - ero).clamp(0, 1)


def sample_correspondences(shape: Tuple[int, int, int],
                           device,
                           mask: Optional[torch.Tensor] = None,
                           num_points: int = 64,
                           boundary_ratio: float = 0.5,
                           generator: Optional[torch.Generator] = None
                           ) -> torch.Tensor:
    """Pick `num_points` flat spatial indices per image.

    A share `boundary_ratio` of them is drawn from the lesion boundary, where
    features must actually change over a few pixels; the rest are uniform.
    Returns a (B, P) long tensor of indices into the flattened h*w grid.
    """
    b, h, w = shape
    hw = h * w
    p = int(num_points)
    n_bnd = int(round(p * boundary_ratio)) if mask is not None else 0
    n_uni = p - n_bnd

    out = []
    if n_uni > 0:
        out.append(torch.randint(0, hw, (b, n_uni), device=device,
                                 generator=generator))
    if n_bnd > 0:
        weight = boundary_map(mask).flatten(1) + 1e-6      # (B, hw)
        # a flat mask (all fg or all bg) degenerates to uniform sampling
        weight = weight / weight.sum(dim=1, keepdim=True)
        out.append(torch.multinomial(weight, n_bnd, replacement=True,
                                     generator=generator))
    idx = torch.cat(out, dim=1)
    return idx[:, torch.randperm(p, device=device, generator=generator)]


def gather_points(feat: torch.Tensor, idx: torch.Tensor) -> torch.Tensor:
    """(B, D, h, w) + (B, P) -> (B, P, D)."""
    b, d = feat.shape[0], feat.shape[1]
    flat = feat.flatten(2)                                  # (B, D, hw)
    gathered = flat.gather(2, idx.unsqueeze(1).expand(b, d, idx.shape[1]))
    return gathered.permute(0, 2, 1).contiguous()


def _exclusion_mask(idx: torch.Tensor, h: int, w: int,
                    radius: float) -> torch.Tensor:
    """(B, P, P) bool: True where two sampled points are within `radius`.

    Neighbouring stride-8 locations share most of their receptive field, so
    treating them as negatives injects label noise.  We drop them instead.
    """
    y = (idx // w).float()
    x = (idx % w).float()
    dy = y.unsqueeze(2) - y.unsqueeze(1)
    dx = x.unsqueeze(2) - x.unsqueeze(1)
    return (dy * dy + dx * dx) <= radius * radius


def dense_correspondence_loss(da: torch.Tensor, db: torch.Tensor,
                              mask: Optional[torch.Tensor] = None,
                              temperature: float = 0.2,
                              num_points: int = 64,
                              boundary_ratio: float = 0.5,
                              exclude_radius: float = 1.5,
                              symmetric: bool = True) -> torch.Tensor:
    """InfoNCE over corresponding locations of two style-paired views.

    da, db : (B, D, h, w), L2-normalised along D, spatially registered.
    mask   : (B, 1, h, w) soft foreground map used only to bias sampling.
    """
    if da.shape != db.shape:
        raise ValueError(f"dense feature shape mismatch: "
                         f"{tuple(da.shape)} vs {tuple(db.shape)}")
    b, d, h, w = da.shape
    if mask is not None and mask.shape[-2:] != (h, w):
        mask = F.interpolate(mask, size=(h, w), mode="bilinear",
                             align_corners=False)

    idx = sample_correspondences((b, h, w), da.device, mask,
                                 num_points, boundary_ratio)
    fa = gather_points(da, idx)                              # (B, P, D)
    fb = gather_points(db, idx)

    logits = torch.bmm(fa, fb.transpose(1, 2)) / temperature  # (B, P, P)
    p = idx.shape[1]
    eye = torch.eye(p, dtype=torch.bool, device=da.device).unsqueeze(0)
    if exclude_radius > 0:
        near = _exclusion_mask(idx, h, w, exclude_radius) & ~eye
        logits = logits.masked_fill(near, float("-inf"))

    target = torch.arange(p, device=da.device).unsqueeze(0).expand(b, p)
    loss = F.cross_entropy(logits.reshape(b * p, p), target.reshape(-1))
    if symmetric:
        loss = 0.5 * (loss + F.cross_entropy(
            logits.transpose(1, 2).reshape(b * p, p), target.reshape(-1)))
    return loss


def region_contrast_loss(da: torch.Tensor, db: torch.Tensor,
                         mask: torch.Tensor,
                         temperature: float = 0.2,
                         min_pixels: int = 4) -> torch.Tensor:
    """Foreground / background prototype contrast across a style pair.

    Complements the point-wise loss with an object-level term: the lesion
    prototype in view A should match the lesion prototype in view B and differ
    from every background prototype in the batch.
    """
    b, d, h, w = da.shape
    if mask.shape[-2:] != (h, w):
        mask = F.interpolate(mask, size=(h, w), mode="bilinear",
                             align_corners=False)
    m = (mask > 0.5).float()
    valid = (m.flatten(1).sum(1) >= min_pixels) & \
            ((1 - m).flatten(1).sum(1) >= min_pixels)
    if valid.sum() < 2:
        return da.new_zeros(())

    def proto(feat, sel):
        num = (feat * sel).flatten(2).sum(-1)
        den = sel.flatten(2).sum(-1).clamp_min(1e-6)
        return F.normalize(num / den, dim=1)

    fg_a, bg_a = proto(da, m)[valid], proto(da, 1 - m)[valid]
    fg_b, bg_b = proto(db, m)[valid], proto(db, 1 - m)[valid]

    queries = torch.cat([fg_a, bg_a], dim=0)                 # (2V, D)
    keys = torch.cat([fg_b, bg_b], dim=0)
    logits = queries @ keys.t() / temperature
    target = torch.arange(queries.shape[0], device=da.device)
    return F.cross_entropy(logits, target)


# --------------------------------------------------------------------------- #
# segmentation
# --------------------------------------------------------------------------- #
def soft_dice_loss(logits: torch.Tensor, target: torch.Tensor,
                   eps: float = 1.0, num_classes: int = 1) -> torch.Tensor:
    # NOTE: force fp32. Under autocast the logits arrive as fp16 and sigmoid is
    # not on the CUDA fp32 cast list, so `probs.sum()` over B*H*W elements
    # overflows fp16's 65504 ceiling, the denominator becomes inf, and the whole
    # term silently collapses to a constant 1.0 with zero gradient.
    logits = logits.float()
    if num_classes == 1:
        probs = torch.sigmoid(logits)
        t = target.float()
    else:
        probs = torch.softmax(logits, dim=1)
        t = F.one_hot(target.long(), num_classes).permute(0, 3, 1, 2).float()
    dims = (0, 2, 3)
    inter = (probs * t).sum(dims)
    card = probs.sum(dims) + t.sum(dims)
    return 1.0 - ((2 * inter + eps) / (card + eps)).mean()


class SegLoss(nn.Module):
    """BCE (or CE) + soft Dice -- the standard pairing for small lesion masks."""

    def __init__(self, num_classes: int = 1, bce_weight: float = 0.5,
                 dice_weight: float = 0.5, pos_weight: Optional[float] = None):
        super().__init__()
        self.num_classes = num_classes
        self.bce_weight, self.dice_weight = bce_weight, dice_weight
        self.pos_weight = pos_weight

    def forward(self, logits: torch.Tensor, target: torch.Tensor):
        logits = logits.float()                    # see soft_dice_loss
        if self.num_classes == 1:
            pw = (torch.tensor(self.pos_weight, device=logits.device)
                  if self.pos_weight else None)
            ce = F.binary_cross_entropy_with_logits(
                logits, target.float(), pos_weight=pw)
        else:
            ce = F.cross_entropy(logits, target.long())
        dice = soft_dice_loss(logits, target, num_classes=self.num_classes)
        return self.bce_weight * ce + self.dice_weight * dice, \
            {"ce": ce.detach(), "dice": dice.detach()}
