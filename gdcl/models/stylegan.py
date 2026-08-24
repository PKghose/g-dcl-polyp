"""A compact StyleGAN2 (skip generator / residual discriminator).

Faithful to the parts that matter for this project and deliberately free of
custom CUDA ops, so it runs unmodified on Colab, on a workstation GPU, and on
CPU for smoke tests:

*   equalised-learning-rate linear/conv layers
*   a mapping network z -> w with a running w average for truncation
*   weight-modulated convolutions with demodulation
*   per-layer noise injection, skip-connection RGB outputs
*   residual discriminator with minibatch standard deviation
*   R1 gradient penalty and (optionally) adaptive discriminator augmentation

Two project-specific details:

1.  ``img_channels`` defaults to 4 -- RGB plus a mask channel -- so the
    generator learns the *joint* distribution p(image, mask) and every sample
    it draws carries a spatially consistent pseudo-label.

2.  ``Generator.style_pair`` exposes the operation the method is built on:
    hold the coarse style vectors fixed and resample only the fine ones, which
    yields two images with the same layout but different appearance.
"""
from __future__ import annotations

import math
from typing import List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


# --------------------------------------------------------------------------- #
# primitives
# --------------------------------------------------------------------------- #
class EqualizedLinear(nn.Module):
    def __init__(self, in_features: int, out_features: int, bias: bool = True,
                 lr_mul: float = 1.0, bias_init: float = 0.0,
                 activation: Optional[str] = None):
        super().__init__()
        self.weight = nn.Parameter(
            torch.randn(out_features, in_features) / lr_mul)
        self.bias = (nn.Parameter(torch.full((out_features,), float(bias_init)))
                     if bias else None)
        self.scale = lr_mul / math.sqrt(in_features)
        self.lr_mul = lr_mul
        self.activation = activation

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = self.weight * self.scale
        b = self.bias * self.lr_mul if self.bias is not None else None
        x = F.linear(x, w, b)
        if self.activation == "lrelu":
            x = F.leaky_relu(x, 0.2) * math.sqrt(2.0)
        return x


class EqualizedConv2d(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, kernel: int = 3,
                 stride: int = 1, padding: int = 1, bias: bool = True):
        super().__init__()
        self.weight = nn.Parameter(torch.randn(out_ch, in_ch, kernel, kernel))
        self.bias = nn.Parameter(torch.zeros(out_ch)) if bias else None
        self.scale = 1.0 / math.sqrt(in_ch * kernel * kernel)
        self.stride, self.padding = stride, padding

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.conv2d(x, self.weight * self.scale, self.bias,
                        stride=self.stride, padding=self.padding)


def _blur_kernel(device, dtype):
    k = torch.tensor([1.0, 3.0, 3.0, 1.0], device=device, dtype=dtype)
    k = torch.outer(k, k)
    return k / k.sum()


class Blur(nn.Module):
    """Low-pass filter used after upsampling / before downsampling."""

    def __init__(self):
        super().__init__()
        self.register_buffer("kernel", _blur_kernel("cpu", torch.float32),
                             persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        c = x.shape[1]
        k = self.kernel.to(dtype=x.dtype, device=x.device)
        k = k.expand(c, 1, 4, 4)
        x = F.pad(x, (2, 1, 2, 1), mode="reflect")
        return F.conv2d(x, k, groups=c)


class NoiseInjection(nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = nn.Parameter(torch.zeros(1))

    def forward(self, x: torch.Tensor,
                noise: Optional[torch.Tensor] = None) -> torch.Tensor:
        if noise is None:
            noise = torch.randn(x.shape[0], 1, x.shape[2], x.shape[3],
                                device=x.device, dtype=x.dtype)
        return x + self.weight * noise


def normalise_2nd_moment(x: torch.Tensor, dim: int = 1,
                         eps: float = 1e-8) -> torch.Tensor:
    return x * (x.square().mean(dim=dim, keepdim=True) + eps).rsqrt()


# --------------------------------------------------------------------------- #
# generator
# --------------------------------------------------------------------------- #
class MappingNetwork(nn.Module):
    def __init__(self, z_dim: int = 512, w_dim: int = 512,
                 num_layers: int = 8, lr_mul: float = 0.01,
                 w_avg_beta: float = 0.995):
        super().__init__()
        self.z_dim, self.w_dim = z_dim, w_dim
        self.w_avg_beta = w_avg_beta
        layers: List[nn.Module] = []
        dim = z_dim
        for _ in range(num_layers):
            layers.append(EqualizedLinear(dim, w_dim, lr_mul=lr_mul,
                                          activation="lrelu"))
            dim = w_dim
        self.net = nn.Sequential(*layers)
        self.register_buffer("w_avg", torch.zeros(w_dim))

    def forward(self, z: torch.Tensor, truncation_psi: float = 1.0,
                update_w_avg: bool = False) -> torch.Tensor:
        w = self.net(normalise_2nd_moment(z))
        if update_w_avg and self.training:
            with torch.no_grad():
                self.w_avg.copy_(w.detach().mean(0).lerp(
                    self.w_avg, self.w_avg_beta))
        if truncation_psi != 1.0:
            w = self.w_avg.lerp(w, truncation_psi)
        return w


class ModulatedConv2d(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, w_dim: int, kernel: int = 3,
                 demodulate: bool = True, up: bool = False):
        super().__init__()
        self.in_ch, self.out_ch, self.kernel = in_ch, out_ch, kernel
        self.demodulate, self.up = demodulate, up
        self.weight = nn.Parameter(
            torch.randn(1, out_ch, in_ch, kernel, kernel))
        self.affine = EqualizedLinear(w_dim, in_ch, bias_init=1.0)
        self.scale = 1.0 / math.sqrt(in_ch * kernel * kernel)
        self.padding = kernel // 2
        self.blur = Blur() if up else None

    def forward(self, x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
        b, c, h, wd = x.shape
        style = self.affine(w).view(b, 1, c, 1, 1)
        weight = self.weight * self.scale * style               # (B,O,I,k,k)
        if self.demodulate:
            d = torch.rsqrt(weight.square().sum(dim=(2, 3, 4)) + 1e-8)
            weight = weight * d.view(b, self.out_ch, 1, 1, 1)

        if self.up:
            x = F.interpolate(x, scale_factor=2, mode="nearest")
            h, wd = h * 2, wd * 2

        x = x.reshape(1, b * c, h, wd)
        weight = weight.reshape(b * self.out_ch, c, self.kernel, self.kernel)
        x = F.conv2d(x, weight, padding=self.padding, groups=b)
        x = x.reshape(b, self.out_ch, h, wd)
        if self.blur is not None:
            x = self.blur(x)
        return x


class StyledConv(nn.Module):
    def __init__(self, in_ch, out_ch, w_dim, kernel=3, up=False):
        super().__init__()
        self.conv = ModulatedConv2d(in_ch, out_ch, w_dim, kernel, up=up)
        self.noise = NoiseInjection()
        self.bias = nn.Parameter(torch.zeros(out_ch))

    def forward(self, x, w, noise=None):
        x = self.conv(x, w)
        x = self.noise(x, noise)
        x = x + self.bias.view(1, -1, 1, 1)
        return F.leaky_relu(x, 0.2) * math.sqrt(2.0)


class ToRGB(nn.Module):
    def __init__(self, in_ch: int, w_dim: int, img_channels: int = 4):
        super().__init__()
        self.conv = ModulatedConv2d(in_ch, img_channels, w_dim, kernel=1,
                                    demodulate=False)
        self.bias = nn.Parameter(torch.zeros(img_channels))

    def forward(self, x, w):
        return self.conv(x, w) + self.bias.view(1, -1, 1, 1)


class SynthesisNetwork(nn.Module):
    """Skip-connection generator: every block contributes to the output image."""

    def __init__(self, w_dim: int = 512, img_resolution: int = 128,
                 img_channels: int = 4, channel_base: int = 16384,
                 channel_max: int = 512):
        super().__init__()
        if img_resolution < 4 or (img_resolution & (img_resolution - 1)):
            raise ValueError("img_resolution must be a power of two >= 4")
        self.w_dim = w_dim
        self.img_resolution = img_resolution
        self.img_channels = img_channels
        res_log2 = int(math.log2(img_resolution))
        self.resolutions = [2 ** i for i in range(2, res_log2 + 1)]

        def nf(res):
            return min(channel_base // res, channel_max)

        self.const = nn.Parameter(torch.randn(1, nf(4), 4, 4))
        self.conv0 = StyledConv(nf(4), nf(4), w_dim)
        self.torgb0 = ToRGB(nf(4), w_dim, img_channels)

        self.convs_a = nn.ModuleList()
        self.convs_b = nn.ModuleList()
        self.torgbs = nn.ModuleList()
        self.blur = Blur()
        in_ch = nf(4)
        for res in self.resolutions[1:]:
            out_ch = nf(res)
            self.convs_a.append(StyledConv(in_ch, out_ch, w_dim, up=True))
            self.convs_b.append(StyledConv(out_ch, out_ch, w_dim))
            self.torgbs.append(ToRGB(out_ch, w_dim, img_channels))
            in_ch = out_ch

        # 2 style vectors for the 4x4 block, then 3 per doubling
        self.num_ws = 2 + 3 * len(self.convs_a)

    def ws_index_for_resolution(self, res: int) -> int:
        """First style index that acts at resolution >= `res`."""
        if res <= 4:
            return 0
        idx = 2
        for r in self.resolutions[1:]:
            if r >= res:
                return idx
            idx += 3
        return self.num_ws

    def forward(self, ws: torch.Tensor,
                noise: Optional[List[Optional[torch.Tensor]]] = None
                ) -> torch.Tensor:
        if ws.dim() != 3 or ws.shape[1] != self.num_ws:
            raise ValueError(
                f"expected ws of shape (B, {self.num_ws}, {self.w_dim}), "
                f"got {tuple(ws.shape)}")
        b = ws.shape[0]
        n = iter(noise) if noise is not None else None

        def nxt():
            return next(n) if n is not None else None

        x = self.const.expand(b, -1, -1, -1)
        x = self.conv0(x, ws[:, 0], nxt())
        img = self.torgb0(x, ws[:, 1])

        k = 2
        for conv_a, conv_b, torgb in zip(self.convs_a, self.convs_b,
                                         self.torgbs):
            x = conv_a(x, ws[:, k], nxt())
            x = conv_b(x, ws[:, k + 1], nxt())
            img = self.blur(F.interpolate(img, scale_factor=2,
                                          mode="nearest"))
            img = img + torgb(x, ws[:, k + 2])
            k += 3
        return img


class Generator(nn.Module):
    def __init__(self, z_dim: int = 512, w_dim: int = 512,
                 img_resolution: int = 128, img_channels: int = 4,
                 mapping_layers: int = 8, channel_base: int = 16384,
                 channel_max: int = 512):
        super().__init__()
        self.z_dim, self.w_dim = z_dim, w_dim
        self.img_resolution, self.img_channels = img_resolution, img_channels
        self.mapping = MappingNetwork(z_dim, w_dim, mapping_layers)
        self.synthesis = SynthesisNetwork(w_dim, img_resolution, img_channels,
                                          channel_base, channel_max)
        self.num_ws = self.synthesis.num_ws

    # -- w-space helpers --------------------------------------------------- #
    def broadcast(self, w: torch.Tensor) -> torch.Tensor:
        return w.unsqueeze(1).repeat(1, self.num_ws, 1)

    def sample_z(self, n: int, device) -> torch.Tensor:
        return torch.randn(n, self.z_dim, device=device)

    def get_ws(self, z: torch.Tensor, truncation_psi: float = 1.0,
               update_w_avg: bool = False,
               style_mixing_prob: float = 0.0) -> torch.Tensor:
        ws = self.broadcast(self.mapping(z, truncation_psi, update_w_avg))
        if style_mixing_prob > 0 and torch.rand(()).item() < style_mixing_prob:
            z2 = torch.randn_like(z)
            ws2 = self.broadcast(self.mapping(z2, truncation_psi))
            cut = int(torch.randint(1, self.num_ws, ()).item())
            ws = torch.cat([ws[:, :cut], ws2[:, cut:]], dim=1)
        return ws

    def forward(self, z: torch.Tensor, truncation_psi: float = 1.0,
                update_w_avg: bool = False,
                style_mixing_prob: float = 0.0) -> torch.Tensor:
        return self.synthesis(
            self.get_ws(z, truncation_psi, update_w_avg, style_mixing_prob))

    # -- the operation the method rests on --------------------------------- #
    @torch.no_grad()
    def style_pair(self, z: torch.Tensor, style_split: int = 4,
                   truncation_psi: float = 1.0,
                   share_noise: bool = True,
                   z_fine: Optional[torch.Tensor] = None
                   ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Two images that share spatial layout but differ in appearance.

        Style vectors ``[0, style_split)`` drive the coarse blocks and are held
        fixed; ``[style_split, num_ws)`` drive the fine blocks and are
        resampled from a second latent.  Per-layer noise is shared by default
        so that even the stochastic detail stays registered -- what changes is
        texture, colour and lighting, not geometry.

        Returns two (B, C, H, W) tensors in roughly [-1, 1] whose pixel (i, j)
        are in correspondence.
        """
        split = max(0, min(int(style_split), self.num_ws))
        ws_a = self.broadcast(self.mapping(z, truncation_psi))
        z2 = torch.randn_like(z) if z_fine is None else z_fine
        ws_b = self.broadcast(self.mapping(z2, truncation_psi))
        ws_b = torch.cat([ws_a[:, :split], ws_b[:, split:]], dim=1)

        noise = self.sample_noise(z.shape[0], z.device, z.dtype) \
            if share_noise else None
        img_a = self.synthesis(ws_a, noise)
        img_b = self.synthesis(ws_b, noise)
        return img_a, img_b

    def sample_noise(self, batch: int, device, dtype=torch.float32
                     ) -> List[torch.Tensor]:
        """One noise map per StyledConv, in the order the synthesis consumes."""
        out = [torch.randn(batch, 1, 4, 4, device=device, dtype=dtype)]
        for res in self.synthesis.resolutions[1:]:
            out.append(torch.randn(batch, 1, res, res, device=device,
                                   dtype=dtype))
            out.append(torch.randn(batch, 1, res, res, device=device,
                                   dtype=dtype))
        return out


# --------------------------------------------------------------------------- #
# discriminator
# --------------------------------------------------------------------------- #
class DiscriminatorBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int):
        super().__init__()
        self.conv0 = EqualizedConv2d(in_ch, in_ch, 3)
        self.conv1 = EqualizedConv2d(in_ch, out_ch, 3)
        self.skip = EqualizedConv2d(in_ch, out_ch, 1, padding=0, bias=False)
        self.blur = Blur()

    def forward(self, x):
        y = self.skip(self.blur(F.avg_pool2d(x, 2)))
        x = F.leaky_relu(self.conv0(x), 0.2) * math.sqrt(2.0)
        x = F.leaky_relu(self.conv1(x), 0.2) * math.sqrt(2.0)
        x = self.blur(F.avg_pool2d(x, 2))
        return (x + y) * (1.0 / math.sqrt(2.0))


class MinibatchStdLayer(nn.Module):
    def __init__(self, group_size: int = 4, num_channels: int = 1):
        super().__init__()
        self.group_size, self.num_channels = group_size, num_channels

    def forward(self, x):
        n, c, h, w = x.shape
        g = min(self.group_size, n)
        while n % g:
            g -= 1
        f = self.num_channels
        y = x.reshape(g, -1, f, c // f, h, w)
        y = y - y.mean(0, keepdim=True)
        y = y.square().mean(0)
        y = (y + 1e-8).sqrt().mean(dim=(2, 3, 4))
        y = y.reshape(-1, f, 1, 1).repeat(g, 1, h, w)
        return torch.cat([x, y], dim=1)


class Discriminator(nn.Module):
    def __init__(self, img_resolution: int = 128, img_channels: int = 4,
                 channel_base: int = 16384, channel_max: int = 512):
        super().__init__()
        res_log2 = int(math.log2(img_resolution))
        resolutions = [2 ** i for i in range(res_log2, 2, -1)]

        def nf(res):
            return min(channel_base // res, channel_max)

        self.from_rgb = EqualizedConv2d(img_channels, nf(img_resolution), 1,
                                        padding=0)
        blocks = []
        in_ch = nf(img_resolution)
        for res in resolutions:
            out_ch = nf(res // 2)
            blocks.append(DiscriminatorBlock(in_ch, out_ch))
            in_ch = out_ch
        self.blocks = nn.Sequential(*blocks)
        self.mbstd = MinibatchStdLayer()
        self.conv_out = EqualizedConv2d(in_ch + 1, in_ch, 3)
        self.fc = EqualizedLinear(in_ch * 4 * 4, in_ch, activation="lrelu")
        self.out = EqualizedLinear(in_ch, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = F.leaky_relu(self.from_rgb(x), 0.2) * math.sqrt(2.0)
        x = self.blocks(x)
        x = self.mbstd(x)
        x = F.leaky_relu(self.conv_out(x), 0.2) * math.sqrt(2.0)
        x = self.fc(x.flatten(1))
        return self.out(x).squeeze(1)


# --------------------------------------------------------------------------- #
# losses
# --------------------------------------------------------------------------- #
def d_logistic_loss(real_logits, fake_logits):
    return (F.softplus(-real_logits) + F.softplus(fake_logits)).mean()


def g_nonsaturating_loss(fake_logits):
    return F.softplus(-fake_logits).mean()


def r1_penalty(real_logits, real_images):
    grad, = torch.autograd.grad(real_logits.sum(), real_images,
                                create_graph=True)
    return grad.square().sum(dim=(1, 2, 3)).mean()
