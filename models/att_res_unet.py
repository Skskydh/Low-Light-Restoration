from __future__ import annotations

import torch
import torch.nn as nn

from . import pad_to_multiple, unpad_to_size


class ChannelAttention(nn.Module):
    """Lightweight channel attention to emphasize texture channels and suppress noisy channels."""

    def __init__(self, channels: int, reduction: int = 8) -> None:
        super().__init__()
        hidden = max(4, channels // reduction)
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        self.mlp = nn.Sequential(
            nn.Conv2d(channels, hidden, kernel_size=1, bias=False),
            nn.GELU(),
            nn.Conv2d(hidden, channels, kernel_size=1, bias=False),
        )
        self.sigmoid = nn.Sigmoid()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        attn = self.mlp(self.avg_pool(x)) + self.mlp(self.max_pool(x))
        return x * self.sigmoid(attn)


class SpatialAttention(nn.Module):
    """Lightweight spatial attention gate to preserve structural edges over dark noisy regions."""

    def __init__(self, kernel_size: int = 7) -> None:
        super().__init__()
        padding = kernel_size // 2
        self.conv = nn.Conv2d(2, 1, kernel_size=kernel_size, padding=padding, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        avg_map = torch.mean(x, dim=1, keepdim=True)
        max_map, _ = torch.max(x, dim=1, keepdim=True)
        attn = self.sigmoid(self.conv(torch.cat([avg_map, max_map], dim=1)))
        return x * attn


class LightAttentionBlock(nn.Module):
    """Sequential Channel + Spatial Attention module."""

    def __init__(self, channels: int, reduction: int = 8) -> None:
        super().__init__()
        self.channel_att = ChannelAttention(channels, reduction=reduction)
        self.spatial_att = SpatialAttention(kernel_size=7)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.spatial_att(self.channel_att(x))


class ResidualBlock(nn.Module):
    """Two-layer residual block with 1x1 projection shortcut for stable gradient flow."""

    def __init__(self, in_ch: int, out_ch: int) -> None:
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, bias=True),
            nn.GELU(),
            nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1, bias=True),
        )
        self.shortcut = (
            nn.Identity()
            if in_ch == out_ch
            else nn.Conv2d(in_ch, out_ch, kernel_size=1, bias=True)
        )
        self.act = nn.GELU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(self.body(x) + self.shortcut(x))


class _AttResUpBlock(nn.Module):
    """Decoder stage with resize-convolution upsampling, skip attention, and residual block."""

    def __init__(
        self, in_ch: int, skip_ch: int, out_ch: int, use_attention: bool = True
    ) -> None:
        super().__init__()
        self.up = nn.Sequential(
            nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
            nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, bias=True),
            nn.GELU(),
        )
        self.skip_att = LightAttentionBlock(skip_ch) if use_attention else nn.Identity()
        self.reduce = nn.Conv2d(out_ch + skip_ch, out_ch, kernel_size=1, bias=True)
        self.res_block = ResidualBlock(out_ch, out_ch)

    def forward(self, x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        x = self.up(x)
        skip = self.skip_att(skip)
        fused = self.reduce(torch.cat([x, skip], dim=1))
        return self.res_block(fused)


class AttentionGuidedResUNet(nn.Module):
    """Proposed Model: Attention-Guided Residual U-Net for RGB low-light restoration."""

    def __init__(
        self,
        in_channels: int = 3,
        out_channels: int = 3,
        base_channels: int = 32,
        use_attention: bool = True,
    ) -> None:
        super().__init__()
        c1, c2, c3, c4, c5 = (
            base_channels,
            base_channels * 2,
            base_channels * 4,
            base_channels * 8,
            base_channels * 16,
        )

        self.stem = nn.Conv2d(in_channels, c1, kernel_size=3, padding=1, bias=True)
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)

        self.enc1 = ResidualBlock(c1, c1)
        self.enc2 = ResidualBlock(c1, c2)
        self.enc3 = ResidualBlock(c2, c3)
        self.enc4 = ResidualBlock(c3, c4)

        self.bottleneck = ResidualBlock(c4, c5)
        self.bottleneck_att = LightAttentionBlock(c5) if use_attention else nn.Identity()

        self.dec4 = _AttResUpBlock(c5, c4, c4, use_attention=use_attention)
        self.dec3 = _AttResUpBlock(c4, c3, c3, use_attention=use_attention)
        self.dec2 = _AttResUpBlock(c3, c2, c2, use_attention=use_attention)
        self.dec1 = _AttResUpBlock(c2, c1, c1, use_attention=use_attention)

        self.refine = ResidualBlock(c1, c1)
        self.out_conv = nn.Conv2d(c1, out_channels, kernel_size=3, padding=1, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        padded, orig_size = pad_to_multiple(x, multiple=16)

        e1 = self.enc1(self.stem(padded))
        e2 = self.enc2(self.pool(e1))
        e3 = self.enc3(self.pool(e2))
        e4 = self.enc4(self.pool(e3))

        b = self.bottleneck_att(self.bottleneck(self.pool(e4)))

        d4 = self.dec4(b, e4)
        d3 = self.dec3(d4, e3)
        d2 = self.dec2(d3, e2)
        d1 = self.dec1(d2, e1)

        out = padded + self.out_conv(self.refine(d1))
        return unpad_to_size(out, orig_size)
