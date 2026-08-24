"""Self-supervised heads: SimCLR, BYOL, and the dense correspondence head.

The dense head is the piece the method turns on.  It is a 1x1 projector over a
stride-8 feature map, so a projected vector still belongs to a *location*
rather than to the image as a whole -- which is what a segmentation decoder
actually needs and what instance-level SSL explicitly throws away.
"""
from __future__ import annotations

import copy
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .encoder import ResNetEncoder


class MLPHead(nn.Module):
    def __init__(self, in_dim: int, hidden: int, out_dim: int,
                 use_bn: bool = True):
        super().__init__()
        layers = [nn.Linear(in_dim, hidden)]
        if use_bn:
            layers.append(nn.BatchNorm1d(hidden))
        layers += [nn.ReLU(inplace=True), nn.Linear(hidden, out_dim)]
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


class DenseProjector(nn.Module):
    """1x1 conv projector: (B, C, h, w) -> L2-normalised (B, D, h, w)."""

    def __init__(self, in_dim: int, hidden: int, out_dim: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_dim, hidden, 1),
            nn.BatchNorm2d(hidden),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden, out_dim, 1),
        )

    def forward(self, x):
        return F.normalize(self.net(x), dim=1)


# --------------------------------------------------------------------------- #
class SimCLR(nn.Module):
    def __init__(self, encoder: ResNetEncoder, proj_dim: int = 128,
                 hidden: int = 512):
        super().__init__()
        self.encoder = encoder
        self.projector = MLPHead(encoder.out_dim, hidden, proj_dim)

    def forward(self, x):
        return F.normalize(self.projector(self.encoder(x)), dim=1)


class BYOL(nn.Module):
    """Online / target pair with a predictor on the online branch."""

    def __init__(self, encoder: ResNetEncoder, proj_dim: int = 128,
                 hidden: int = 512, tau: float = 0.996):
        super().__init__()
        self.encoder = encoder
        self.projector = MLPHead(encoder.out_dim, hidden, proj_dim)
        self.predictor = MLPHead(proj_dim, hidden, proj_dim)
        self.tau = tau
        self.target_encoder = copy.deepcopy(encoder)
        self.target_projector = copy.deepcopy(self.projector)
        for p in list(self.target_encoder.parameters()) + \
                list(self.target_projector.parameters()):
            p.requires_grad_(False)

    def online(self, x):
        return self.predictor(self.projector(self.encoder(x)))

    @torch.no_grad()
    def target(self, x):
        return self.target_projector(self.target_encoder(x))

    @torch.no_grad()
    def update_target(self, tau: Optional[float] = None):
        t = self.tau if tau is None else tau
        for tgt, src in ((self.target_encoder, self.encoder),
                         (self.target_projector, self.projector)):
            for pt, ps in zip(tgt.parameters(), src.parameters()):
                pt.mul_(t).add_(ps.detach(), alpha=1 - t)
            for bt, bs in zip(tgt.buffers(), src.buffers()):
                bt.copy_(bs)


# --------------------------------------------------------------------------- #
class GDCL(nn.Module):
    """Global SSL head + dense correspondence head over a shared encoder.

    ``method`` selects which instance-level objective rides alongside the dense
    loss, so the ablation grid (simclr / byol / dense-only / both) is a config
    switch rather than a second model.
    """

    def __init__(self, encoder: ResNetEncoder, proj_dim: int = 128,
                 hidden: int = 512, dense_dim: int = 64,
                 dense_stride: int = 8, method: str = "simclr",
                 byol_tau: float = 0.996):
        super().__init__()
        self.encoder = encoder
        self.method = method
        self.dense_stride = dense_stride
        self.projector = MLPHead(encoder.out_dim, hidden, proj_dim)
        self.dense_projector = DenseProjector(
            encoder.channels_at_stride(dense_stride), hidden, dense_dim)
        self.predictor = (MLPHead(proj_dim, hidden, proj_dim)
                          if method == "byol" else None)
        if method == "byol":
            self.target_encoder = copy.deepcopy(encoder)
            self.target_projector = copy.deepcopy(self.projector)
            for p in list(self.target_encoder.parameters()) + \
                    list(self.target_projector.parameters()):
                p.requires_grad_(False)
            self.tau = byol_tau

    # ------------------------------------------------------------------ #
    def forward(self, x: torch.Tensor, dense: bool = False
                ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        feats = self.encoder.forward_features(x)
        pooled = self.encoder.avgpool(feats[-1]).flatten(1)
        z = self.projector(pooled)
        if self.predictor is not None:
            z = self.predictor(z)
        else:
            z = F.normalize(z, dim=1)
        d = None
        if dense:
            idx = self.encoder.feature_strides.index(self.dense_stride)
            d = self.dense_projector(feats[idx])
        return z, d

    @torch.no_grad()
    def target_forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.target_projector(self.target_encoder(x))

    @torch.no_grad()
    def update_target(self, tau: Optional[float] = None):
        if self.predictor is None:
            return
        t = self.tau if tau is None else tau
        for tgt, src in ((self.target_encoder, self.encoder),
                         (self.target_projector, self.projector)):
            for pt, ps in zip(tgt.parameters(), src.parameters()):
                pt.mul_(t).add_(ps.detach(), alpha=1 - t)
            for bt, bs in zip(tgt.buffers(), src.buffers()):
                bt.copy_(bs)
