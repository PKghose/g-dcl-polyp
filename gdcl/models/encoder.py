"""ResNet encoder exposing both a pooled vector and multi-scale feature maps.

The paper uses a ResNet-18 trunk; the same trunk has to serve three consumers
here:

*   the instance-level SSL heads (pooled 512-d vector),
*   the dense correspondence head (a stride-8 feature map, where spatial
    structure still survives),
*   the U-Net decoder (all five stages, for skip connections).
"""
from __future__ import annotations

from typing import Dict, List

import torch
import torch.nn as nn
from torchvision.models import resnet18, resnet34, resnet50

_BUILDERS = {"resnet18": resnet18, "resnet34": resnet34, "resnet50": resnet50}


class ResNetEncoder(nn.Module):
    """Feature strides: [2, 4, 8, 16, 32] with matching channel counts."""

    def __init__(self, name: str = "resnet18", in_channels: int = 3,
                 pretrained: bool = False):
        super().__init__()
        if name not in _BUILDERS:
            raise ValueError(f"unknown backbone {name!r}; "
                             f"choose from {sorted(_BUILDERS)}")
        net = _BUILDERS[name](weights="DEFAULT" if pretrained else None)
        if in_channels != 3:
            old = net.conv1
            conv = nn.Conv2d(in_channels, old.out_channels, old.kernel_size,
                             old.stride, old.padding, bias=False)
            with torch.no_grad():
                w = old.weight.mean(dim=1, keepdim=True)
                conv.weight.copy_(w.repeat(1, in_channels, 1, 1))
            net.conv1 = conv

        self.stem = nn.Sequential(net.conv1, net.bn1, net.relu)   # stride 2
        self.pool = net.maxpool                                    # stride 4
        self.layer1 = net.layer1                                   # stride 4
        self.layer2 = net.layer2                                   # stride 8
        self.layer3 = net.layer3                                   # stride 16
        self.layer4 = net.layer4                                   # stride 32
        self.avgpool = nn.AdaptiveAvgPool2d(1)

        expansion = 4 if name == "resnet50" else 1
        self.feature_channels: List[int] = [
            64, 64 * expansion, 128 * expansion,
            256 * expansion, 512 * expansion]
        self.feature_strides: List[int] = [2, 4, 8, 16, 32]
        self.out_dim = self.feature_channels[-1]

    # ------------------------------------------------------------------ #
    def forward_features(self, x: torch.Tensor) -> List[torch.Tensor]:
        f0 = self.stem(x)
        f1 = self.layer1(self.pool(f0))
        f2 = self.layer2(f1)
        f3 = self.layer3(f2)
        f4 = self.layer4(f3)
        return [f0, f1, f2, f3, f4]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Pooled embedding -- what the instance-level SSL heads consume."""
        return self.avgpool(self.forward_features(x)[-1]).flatten(1)

    def feature_at_stride(self, x: torch.Tensor, stride: int) -> torch.Tensor:
        feats = self.forward_features(x)
        return feats[self._stride_index(stride)]

    def _stride_index(self, stride: int) -> int:
        if stride not in self.feature_strides:
            raise ValueError(f"stride {stride} not in {self.feature_strides}")
        return self.feature_strides.index(stride)

    def channels_at_stride(self, stride: int) -> int:
        return self.feature_channels[self._stride_index(stride)]

    # ------------------------------------------------------------------ #
    def state_dict_for_transfer(self) -> Dict[str, torch.Tensor]:
        return {k: v.detach().cpu() for k, v in self.state_dict().items()}

    def load_pretrained(self, state: Dict[str, torch.Tensor],
                        strict: bool = True) -> None:
        missing, unexpected = self.load_state_dict(state, strict=False)
        if strict and (missing or unexpected):
            raise RuntimeError(
                f"encoder weight mismatch; missing={missing[:5]} "
                f"unexpected={unexpected[:5]}")


def build_encoder(name: str = "resnet18", in_channels: int = 3,
                  pretrained: bool = False) -> ResNetEncoder:
    return ResNetEncoder(name, in_channels, pretrained)
