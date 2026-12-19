from __future__ import annotations

import os
import shutil
from pathlib import Path

from datasets.lol_dataset import IMAGE_EXTENSIONS, collect_paired_paths


def prepare_lol_dataset(target_root: str | Path = "data/LOL") -> None:
    """Download LOL dataset via kagglehub (no manual zip) and populate data/LOL/."""
    target_path = Path(target_root)
    cache_dir = Path(".cache/kagglehub").resolve()
    cache_dir.mkdir(parents=True, exist_ok=True)
    os.environ["KAGGLEHUB_CACHE"] = str(cache_dir)

    import kagglehub

    downloaded = Path(kagglehub.dataset_download("soumikrakshit/lol-dataset"))
    print(f"Downloaded dataset cache: {downloaded}")

    for subset in ("our485", "eval15"):
        matches = [p for p in downloaded.rglob(subset) if p.is_dir()]
        if not matches:
            raise FileNotFoundError(f"Could not locate '{subset}' inside '{downloaded}'.")
        src_subset = matches[0]
        for split in ("low", "high"):
            src_dir = src_subset / split
            dst_dir = target_path / subset / split
            dst_dir.mkdir(parents=True, exist_ok=True)
            for item in src_dir.iterdir():
                if item.is_file() and item.suffix.lower() in IMAGE_EXTENSIONS:
                    shutil.copy2(item, dst_dir / item.name)

    train_pairs = collect_paired_paths(target_path / "our485" / "low", target_path / "our485" / "high")
    test_pairs = collect_paired_paths(target_path / "eval15" / "low", target_path / "eval15" / "high")
    print(f"Verified LOL dataset: our485={len(train_pairs)} pairs, eval15={len(test_pairs)} pairs.")


if __name__ == "__main__":
    prepare_lol_dataset()
