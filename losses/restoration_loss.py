from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


def _create_gaussian_window(
    window_size: int, sigma: float, channels: int, device: torch.device, dtype: torch.dtype
) -> torch.Tensor:
    """Create a normalized 2D Gaussian kernel shaped (channels, 1, window_size, window_size)."""
    coords = torch.arange(window_size, device=device, dtype=dtype) - window_size // 2
    gauss_1d = torch.exp(-(coords**2) / (2.0 * sigma**2))
    gauss_1d = gauss_1d / gauss_1d.sum()
    gauss_2d = gauss_1d.unsqueeze(1) @ gauss_1d.unsqueeze(0)
    return gauss_2d.unsqueeze(0).unsqueeze(0).repeat(channels, 1, 1, 1)


def compute_ssim(
    pred: torch.Tensor,
    target: torch.Tensor,
    window_size: int = 11,
    sigma: float = 1.5,
    data_range: float = 1.0,
) -> torch.Tensor:
    """Compute differentiable mean SSIM (Wang et al., 2004) across a batch of RGB images."""
    # Force float32 so SSIM variance terms remain numerically stable under AMP.
    pred_f = pred.float()
    target_f = target.float()
    channels = pred_f.shape[1]
    pad = window_size // 2

    window = _create_gaussian_window(
        window_size, sigma, channels, pred_f.device, pred_f.dtype
    )

    mu_x = F.conv2d(pred_f, window, padding=pad, groups=channels)
    mu_y = F.conv2d(target_f, window, padding=pad, groups=channels)

    mu_x_sq = mu_x * mu_x
    mu_y_sq = mu_y * mu_y
    mu_xy = mu_x * mu_y

    sigma_x_sq = F.conv2d(pred_f * pred_f, window, padding=pad, groups=channels) - mu_x_sq
    sigma_y_sq = F.conv2d(target_f * target_f, window, padding=pad, groups=channels) - mu_y_sq
    sigma_xy = F.conv2d(pred_f * target_f, window, padding=pad, groups=channels) - mu_xy

    c1 = (0.01 * data_range) ** 2
    c2 = (0.03 * data_range) ** 2

    numerator = (2.0 * mu_xy + c1) * (2.0 * sigma_xy + c2)
    denominator = (mu_x_sq + mu_y_sq + c1) * (sigma_x_sq + sigma_y_sq + c2)
    ssim_map = numerator / (denominator + 1e-8)
    return ssim_map.mean()


class SSIMLoss(nn.Module):
    """Structural dissimilarity loss: 1 - SSIM(pred, target)."""

    def __init__(self, window_size: int = 11, data_range: float = 1.0) -> None:
        super().__init__()
        self.window_size = window_size
        self.data_range = data_range

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        return 1.0 - compute_ssim(
            pred, target, window_size=self.window_size, data_range=self.data_range
        )


class CombinedL1SSIMLoss(nn.Module):
    """Combined L1 pixel reconstruction and SSIM structural loss (Eq. 2)."""

    def __init__(self, lambda_l1: float = 1.0, lambda_ssim: float = 0.5) -> None:
        super().__init__()
        self.lambda_l1 = lambda_l1
        self.lambda_ssim = lambda_ssim
        self.l1 = nn.L1Loss()
        self.ssim_loss = SSIMLoss()

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        loss_l1 = self.l1(pred.float(), target.float())
        loss_ssim = self.ssim_loss(pred, target)
        return self.lambda_l1 * loss_l1 + self.lambda_ssim * loss_ssim


def build_loss(cfg: dict) -> nn.Module:
    """Instantiate loss function from experiment config."""
    loss_cfg = cfg["loss"]
    name = loss_cfg["name"].lower()

    if name == "l2":
        return nn.MSELoss()
    if name == "l1":
        return nn.L1Loss()
    if name == "ssim":
        return SSIMLoss()
    if name == "l1_ssim":
        return CombinedL1SSIMLoss(
            lambda_l1=loss_cfg.get("lambda_l1", 1.0),
            lambda_ssim=loss_cfg.get("lambda_ssim", 0.5),
        )
    raise ValueError(f"Unknown loss name: '{name}'.")
