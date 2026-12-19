from __future__ import annotations

import torch
import torch.nn as nn

from . import pad_to_multiple, unpad_to_size


class _DoubleConv(nn.Module):
    """Standard two-layer 3x3 convolutional block without normalization for illumination fidelity."""

    def __init__(self, in_ch: int, out_ch: int) -> None:
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, bias=True),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1, bias=True),
            nn.LeakyReLU(0.2, inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class _ResizeUpBlock(nn.Module):
    """Bilinear upsampling + 3x3 conv to avoid transposed-conv checkerboard artifacts."""

    def __init__(self, in_ch: int, skip_ch: int, out_ch: int) -> None:
        super().__init__()
        self.up = nn.Sequential(
            nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
            nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, bias=True),
            nn.LeakyReLU(0.2, inplace=True),
        )
        self.conv = _DoubleConv(out_ch + skip_ch, out_ch)

    def forward(self, x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        x = self.up(x)
        x = torch.cat([x, skip], dim=1)
        return self.conv(x)


class UNetStandard(nn.Module):
    """Baseline 2: Symmetric 4-level RGB U-Net adapted from Chen et al. (2018)."""

    def __init__(
        self,
        in_channels: int = 3,
        out_channels: int = 3,
        base_channels: int = 32,
    ) -> None:
        super().__init__()
        c1, c2, c3, c4, c5 = (
            base_channels,
            base_channels * 2,
            base_channels * 4,
            base_channels * 8,
            base_channels * 16,
        )

        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)
        self.enc1 = _DoubleConv(in_channels, c1)
        self.enc2 = _DoubleConv(c1, c2)
        self.enc3 = _DoubleConv(c2, c3)
        self.enc4 = _DoubleConv(c3, c4)
        self.bottleneck = _DoubleConv(c4, c5)

        self.dec4 = _ResizeUpBlock(c5, c4, c4)
        self.dec3 = _ResizeUpBlock(c4, c3, c3)
        self.dec2 = _ResizeUpBlock(c3, c2, c2)
        self.dec1 = _ResizeUpBlock(c2, c1, c1)

        self.out_conv = nn.Conv2d(c1, out_channels, kernel_size=1, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        padded, orig_size = pad_to_multiple(x, multiple=16)

        e1 = self.enc1(padded)
        e2 = self.enc2(self.pool(e1))
        e3 = self.enc3(self.pool(e2))
        e4 = self.enc4(self.pool(e3))
        b = self.bottleneck(self.pool(e4))

        d4 = self.dec4(b, e4)
        d3 = self.dec3(d4, e3)
        d2 = self.dec2(d3, e2)
        d1 = self.dec1(d2, e1)

        out = padded + self.out_conv(d1)
        return unpad_to_size(out, orig_size)
