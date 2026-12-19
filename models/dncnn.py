from __future__ import annotations

import torch
import torch.nn as nn


class DnCNN(nn.Module):
    """Baseline 1: Flat 3x3 CNN with BatchNorm and global residual learning (adapted for RGB)."""

    def __init__(
        self,
        in_channels: int = 3,
        out_channels: int = 3,
        num_features: int = 64,
        depth: int = 17,
    ) -> None:
        super().__init__()
        if depth < 3:
            raise ValueError(f"DnCNN depth must be >= 3, got {depth}.")

        layers = [
            nn.Conv2d(in_channels, num_features, kernel_size=3, padding=1, bias=True),
            nn.ReLU(inplace=True),
        ]
        for _ in range(depth - 2):
            layers.extend(
                [
                    nn.Conv2d(num_features, num_features, kernel_size=3, padding=1, bias=False),
                    nn.BatchNorm2d(num_features),
                    nn.ReLU(inplace=True),
                ]
            )
        layers.append(nn.Conv2d(num_features, out_channels, kernel_size=3, padding=1, bias=True))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Additive residual allows simultaneous brightness recovery and noise suppression in RGB.
        return x + self.net(x)
