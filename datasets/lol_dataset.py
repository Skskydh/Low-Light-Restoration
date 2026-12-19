from __future__ import annotations

import random
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}


def collect_paired_paths(low_dir: str | Path, high_dir: str | Path) -> List[Tuple[Path, Path]]:
    """Collect and validate 1-to-1 paired low-light and normal-light image paths."""
    low_path = Path(low_dir)
    high_path = Path(high_dir)

    if not low_path.is_dir() or not high_path.is_dir():
        raise FileNotFoundError(
            f"Expected directories '{low_path}' and '{high_path}' to exist."
        )

    low_files = {
        p.name: p for p in sorted(low_path.iterdir()) if p.suffix.lower() in IMAGE_EXTENSIONS
    }
    high_files = {
        p.name: p for p in sorted(high_path.iterdir()) if p.suffix.lower() in IMAGE_EXTENSIONS
    }

    if not low_files:
        raise ValueError(f"No images found in '{low_path}'.")

    missing_in_high = sorted(set(low_files) - set(high_files))
    missing_in_low = sorted(set(high_files) - set(low_files))
    if missing_in_high or missing_in_low:
        raise ValueError(
            f"Mismatched image pairs between '{low_path}' and '{high_path}'. "
            f"Missing in high: {missing_in_high[:5]}, Missing in low: {missing_in_low[:5]}"
        )

    return [(low_files[name], high_files[name]) for name in sorted(low_files)]


def split_train_val_pairs(
    low_dir: str | Path,
    high_dir: str | Path,
    val_ratio: float = 0.1,
    seed: int = 42,
) -> Tuple[List[Tuple[Path, Path]], List[Tuple[Path, Path]]]:
    """Deterministically split paired training data into train and validation subsets."""
    pairs = collect_paired_paths(low_dir, high_dir)
    if not 0.0 < val_ratio < 1.0:
        raise ValueError(f"val_ratio must be in (0, 1), got {val_ratio}.")

    shuffled = list(pairs)
    random.Random(seed).shuffle(shuffled)
    val_count = max(1, int(round(len(shuffled) * val_ratio)))
    val_pairs = sorted(shuffled[:val_count], key=lambda item: item[0].name)
    train_pairs = sorted(shuffled[val_count:], key=lambda item: item[0].name)
    return train_pairs, val_pairs


def _load_rgb_tensor(path: Path) -> torch.Tensor:
    """Load an RGB image as a float32 tensor in [0.0, 1.0] with shape (3, H, W)."""
    with Image.open(path) as img:
        arr = np.asarray(img.convert("RGB"), dtype=np.float32) / 255.0
    return torch.from_numpy(arr).permute(2, 0, 1).contiguous()


def _sync_random_crop(
    low: torch.Tensor, high: torch.Tensor, patch_size: int
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Crop an aligned (patch_size, patch_size) region from low and high tensors."""
    _, height, width = low.shape
    if height < patch_size or width < patch_size:
        raise ValueError(
            f"Image size ({height}, {width}) is smaller than patch_size ({patch_size})."
        )
    top = random.randint(0, height - patch_size)
    left = random.randint(0, width - patch_size)
    return (
        low[:, top : top + patch_size, left : left + patch_size],
        high[:, top : top + patch_size, left : left + patch_size],
    )


def _sync_geometric_augment(
    low: torch.Tensor, high: torch.Tensor
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Apply identical flips and 90-degree rotations to preserve pair alignment."""
    if random.random() < 0.5:
        low = torch.flip(low, dims=[2])
        high = torch.flip(high, dims=[2])
    if random.random() < 0.5:
        low = torch.flip(low, dims=[1])
        high = torch.flip(high, dims=[1])
    k = random.randint(0, 3)
    if k > 0:
        low = torch.rot90(low, k=k, dims=[1, 2])
        high = torch.rot90(high, k=k, dims=[1, 2])
    return low, high


class LOLDataset(Dataset):
    """PyTorch Dataset for paired LOL low-light / normal-light restoration."""

    def __init__(
        self,
        pairs: List[Tuple[Path, Path]],
        mode: str = "train",
        patch_size: int = 128,
        patches_per_image: int = 1,
    ) -> None:
        if mode not in {"train", "eval"}:
            raise ValueError(f"mode must be 'train' or 'eval', got '{mode}'.")
        self.pairs = pairs
        self.mode = mode
        self.patch_size = patch_size
        self.patches_per_image = patches_per_image if mode == "train" else 1

    def __len__(self) -> int:
        return len(self.pairs) * self.patches_per_image

    def __getitem__(self, index: int) -> Dict[str, torch.Tensor | str]:
        pair_idx = index % len(self.pairs)
        low_path, high_path = self.pairs[pair_idx]

        low = _load_rgb_tensor(low_path)
        high = _load_rgb_tensor(high_path)

        if self.mode == "train":
            low, high = _sync_random_crop(low, high, self.patch_size)
            low, high = _sync_geometric_augment(low, high)

        return {"low": low, "high": high, "name": low_path.name}


def build_dataloaders(cfg: dict) -> Tuple[DataLoader, DataLoader, DataLoader]:
    """Create train, validation, and LOL-test DataLoaders from configuration."""
    data_cfg = cfg["data"]
    root = Path(data_cfg["root_dir"])

    train_pairs, val_pairs = split_train_val_pairs(
        root / "our485" / "low",
        root / "our485" / "high",
        val_ratio=data_cfg.get("val_ratio", 0.1),
        seed=cfg.get("seed", 42),
    )
    test_pairs = collect_paired_paths(root / "eval15" / "low", root / "eval15" / "high")

    train_ds = LOLDataset(
        train_pairs,
        mode="train",
        patch_size=data_cfg.get("patch_size", 128),
        patches_per_image=data_cfg.get("patches_per_image", 4),
    )
    val_ds = LOLDataset(val_pairs, mode="eval")
    test_ds = LOLDataset(test_pairs, mode="eval")

    pin_memory = torch.cuda.is_available()
    num_workers = data_cfg.get("num_workers", 2) if pin_memory else 0

    train_loader = DataLoader(
        train_ds,
        batch_size=cfg["train"]["batch_size"],
        shuffle=True,
        num_workers=num_workers,
        pin_memory=pin_memory,
        drop_last=True,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=1,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )
    test_loader = DataLoader(
        test_ds,
        batch_size=1,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )
    return train_loader, val_loader, test_loader
