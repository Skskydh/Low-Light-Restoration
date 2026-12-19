from __future__ import annotations

from typing import Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


def pad_to_multiple(x: torch.Tensor, multiple: int = 16) -> Tuple[torch.Tensor, Tuple[int, int]]:
    """Reflect-pad (B, C, H, W) tensor so H and W are divisible by `multiple`."""
    _, _, height, width = x.shape
    pad_h = (multiple - height % multiple) % multiple
    pad_w = (multiple - width % multiple) % multiple
    if pad_h == 0 and pad_w == 0:
        return x, (height, width)
    pad_mode = "reflect" if (pad_h < height and pad_w < width) else "replicate"
    padded = F.pad(x, (0, pad_w, 0, pad_h), mode=pad_mode)
    return padded, (height, width)


def unpad_to_size(x: torch.Tensor, orig_size: Tuple[int, int]) -> torch.Tensor:
    """Crop padded tensor back to original (H, W) spatial dimensions."""
    orig_h, orig_w = orig_size
    return x[:, :, :orig_h, :orig_w]


def build_model(cfg: dict) -> nn.Module:
    """Instantiate baseline or proposed restoration model from config."""
    from .att_res_unet import AttentionGuidedResUNet
    from .dncnn import DnCNN
    from .unet import UNetStandard

    m_cfg = cfg["model"]
    name = m_cfg["name"].lower()

    if name == "dncnn":
        return DnCNN(
            in_channels=m_cfg.get("in_channels", 3),
            out_channels=m_cfg.get("out_channels", 3),
            num_features=m_cfg.get("num_features", 64),
            depth=m_cfg.get("depth", 17),
        )
    if name == "unet":
        return UNetStandard(
            in_channels=m_cfg.get("in_channels", 3),
            out_channels=m_cfg.get("out_channels", 3),
            base_channels=m_cfg.get("base_channels", 32),
        )
    if name == "att_res_unet":
        return AttentionGuidedResUNet(
            in_channels=m_cfg.get("in_channels", 3),
            out_channels=m_cfg.get("out_channels", 3),
            base_channels=m_cfg.get("base_channels", 32),
            use_attention=m_cfg.get("use_attention", True),
        )
    raise ValueError(f"Unknown model name: '{name}'.")


__all__ = ["build_model", "pad_to_multiple", "unpad_to_size"]
