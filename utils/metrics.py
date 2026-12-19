from __future__ import annotations

import math

import torch
import torch.nn as nn

from losses.restoration_loss import compute_ssim


@torch.no_grad()
def compute_psnr(
    pred: torch.Tensor, target: torch.Tensor, data_range: float = 1.0
) -> float:
    """Compute mean PSNR (dB) over a batch of normalized images."""
    pred_clamped = torch.clamp(pred.float(), 0.0, data_range)
    target_clamped = torch.clamp(target.float(), 0.0, data_range)
    mse = torch.mean((pred_clamped - target_clamped) ** 2, dim=(1, 2, 3))
    psnr_vals = []
    for val in mse:
        mse_item = float(val.item())
        if mse_item < 1e-12:
            psnr_vals.append(100.0)
        else:
            psnr_vals.append(10.0 * math.log10((data_range**2) / mse_item))
    return sum(psnr_vals) / len(psnr_vals)


@torch.no_grad()
def compute_ssim_metric(
    pred: torch.Tensor, target: torch.Tensor, data_range: float = 1.0
) -> float:
    """Compute mean SSIM metric over clamped predictions."""
    pred_clamped = torch.clamp(pred.float(), 0.0, data_range)
    target_clamped = torch.clamp(target.float(), 0.0, data_range)
    return float(compute_ssim(pred_clamped, target_clamped, data_range=data_range).item())


def count_parameters(model: nn.Module) -> int:
    """Return total number of trainable parameters."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
