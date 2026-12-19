from __future__ import annotations

import csv
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image


def tensor_to_pil(tensor: torch.Tensor) -> Image.Image:
    """Convert a (3, H, W) or (1, 3, H, W) tensor in [0, 1] to a PIL RGB image."""
    if tensor.dim() == 4:
        tensor = tensor.squeeze(0)
    arr = torch.clamp(tensor.detach().cpu(), 0.0, 1.0).permute(1, 2, 0).numpy()
    return Image.fromarray((arr * 255.0).round().astype(np.uint8))


def save_comparison_grid(
    samples: List[Tuple[str, torch.Tensor, torch.Tensor, torch.Tensor]],
    out_path: str | Path,
) -> None:
    """Save side-by-side (Input | Restored | Ground Truth) validation grid."""
    if not samples:
        return
    rows = len(samples)
    fig, axes = plt.subplots(rows, 3, figsize=(12, 3.5 * rows))
    if rows == 1:
        axes = np.expand_dims(axes, axis=0)

    titles = ["Low-Light Input", "Model Restored", "Normal-Light GT"]
    for row_idx, (name, low, pred, high) in enumerate(samples):
        for col_idx, img_t in enumerate((low, pred, high)):
            ax = axes[row_idx, col_idx]
            ax.imshow(tensor_to_pil(img_t))
            ax.axis("off")
            if row_idx == 0:
                ax.set_title(titles[col_idx], fontsize=11, fontweight="bold")
        axes[row_idx, 0].set_ylabel(name, fontsize=9)

    plt.tight_layout()
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def save_zoomed_patch_comparison(
    images: Dict[str, Image.Image],
    out_path: str | Path,
    roi: Optional[Tuple[int, int, int]] = None,
) -> None:
    """Save full image + zoomed-in patch comparison across models for error analysis."""
    if not images:
        return

    names = list(images.keys())
    first_w, first_h = images[names[0]].size
    if roi is None:
        patch_size = min(96, first_w // 4, first_h // 4)
        roi_x = (first_w - patch_size) // 2
        roi_y = (first_h - patch_size) // 2
    else:
        roi_x, roi_y, patch_size = roi

    cols = len(names)
    fig, axes = plt.subplots(2, cols, figsize=(3.4 * cols, 6.2))
    if cols == 1:
        axes = np.expand_dims(axes, axis=1)

    for idx, label in enumerate(names):
        img = images[label]
        ax_full = axes[0, idx]
        ax_full.imshow(img)
        rect = patches.Rectangle(
            (roi_x, roi_y),
            patch_size,
            patch_size,
            linewidth=1.8,
            edgecolor="lime",
            facecolor="none",
        )
        ax_full.add_patch(rect)
        ax_full.set_title(label, fontsize=10, fontweight="bold")
        ax_full.axis("off")

        crop = img.crop((roi_x, roi_y, roi_x + patch_size, roi_y + patch_size))
        ax_zoom = axes[1, idx]
        ax_zoom.imshow(crop)
        ax_zoom.set_title("Zoomed Patch", fontsize=9)
        ax_zoom.axis("off")

    plt.tight_layout()
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def plot_training_curves(history_csv: str | Path, out_path: str | Path) -> None:
    """Plot training loss and validation PSNR/SSIM curves from history CSV."""
    epochs, train_losses, val_epochs, val_psnrs, val_ssims = [], [], [], [], []
    with open(history_csv, "r", newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            ep = int(row["epoch"])
            epochs.append(ep)
            train_losses.append(float(row["train_loss"]))
            if row["val_psnr"]:
                val_epochs.append(ep)
                val_psnrs.append(float(row["val_psnr"]))
                val_ssims.append(float(row["val_ssim"]))

    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    axes[0].plot(epochs, train_losses, label="Train Loss")
    axes[0].set_title("Training Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].grid(True, alpha=0.3)

    if val_epochs:
        axes[1].plot(val_epochs, val_psnrs, color="tab:green", marker="o", markersize=3)
        axes[1].set_title("Validation PSNR (dB)")
        axes[1].set_xlabel("Epoch")
        axes[1].grid(True, alpha=0.3)

        axes[2].plot(val_epochs, val_ssims, color="tab:orange", marker="o", markersize=3)
        axes[2].set_title("Validation SSIM")
        axes[2].set_xlabel("Epoch")
        axes[2].grid(True, alpha=0.3)

    plt.tight_layout()
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
