"""U-Net with a ResNet encoder, so the SSL-pretrained trunk transfers directly."""
from __future__ import annotations

from typing import List, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from .encoder import ResNetEncoder


class ConvBNReLU(nn.Sequential):
    def __init__(self, in_ch, out_ch, kernel=3, padding=1):
        super().__init__(
            nn.Conv2d(in_ch, out_ch, kernel, padding=padding, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )


class SCSEBlock(nn.Module):
    """Concurrent spatial + channel squeeze-excite; cheap and helps small data."""

    def __init__(self, ch: int, reduction: int = 16):
        super().__init__()
        hidden = max(1, ch // reduction)
        self.c_se = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(ch, hidden, 1), nn.ReLU(inplace=True),
            nn.Conv2d(hidden, ch, 1), nn.Sigmoid())
        self.s_se = nn.Sequential(nn.Conv2d(ch, 1, 1), nn.Sigmoid())

    def forward(self, x):
        return x * self.c_se(x) + x * self.s_se(x)


class DecoderBlock(nn.Module):
    def __init__(self, in_ch: int, skip_ch: int, out_ch: int,
                 attention: bool = True):
        super().__init__()
        self.conv1 = ConvBNReLU(in_ch + skip_ch, out_ch)
        self.conv2 = ConvBNReLU(out_ch, out_ch)
        self.attn = SCSEBlock(out_ch) if attention else nn.Identity()

    def forward(self, x, skip: Optional[torch.Tensor] = None):
        x = F.interpolate(x, scale_factor=2, mode="nearest")
        if skip is not None:
            if x.shape[-2:] != skip.shape[-2:]:
                x = F.interpolate(x, size=skip.shape[-2:], mode="nearest")
            x = torch.cat([x, skip], dim=1)
        return self.attn(self.conv2(self.conv1(x)))


class UNet(nn.Module):
    """Encoder strides [2,4,8,16,32] -> five decoder blocks back to full res."""

    def __init__(self, encoder: ResNetEncoder,
                 decoder_channels: List[int] = (256, 128, 64, 32, 16),
                 num_classes: int = 1, attention: bool = True,
                 dropout: float = 0.1):
        super().__init__()
        self.encoder = encoder
        enc_ch = list(encoder.feature_channels)          # [f0..f4], low->high
        skips = list(reversed(enc_ch[:-1])) + [0]        # f3, f2, f1, f0, none
        dec = list(decoder_channels)
        if len(dec) != 5:
            raise ValueError("decoder_channels must have 5 entries")

        blocks = []
        in_ch = enc_ch[-1]
        for skip_ch, out_ch in zip(skips, dec):
            blocks.append(DecoderBlock(in_ch, skip_ch, out_ch, attention))
            in_ch = out_ch
        self.blocks = nn.ModuleList(blocks)
        self.dropout = nn.Dropout2d(dropout) if dropout > 0 else nn.Identity()
        self.head = nn.Conv2d(dec[-1], num_classes, 3, padding=1)
        self.num_classes = num_classes

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        size = x.shape[-2:]
        f0, f1, f2, f3, f4 = self.encoder.forward_features(x)
        skips = [f3, f2, f1, f0, None]
        y = f4
        for block, skip in zip(self.blocks, skips):
            y = block(y, skip)
        y = self.head(self.dropout(y))
        if y.shape[-2:] != size:
            y = F.interpolate(y, size=size, mode="bilinear",
                              align_corners=False)
        return y
