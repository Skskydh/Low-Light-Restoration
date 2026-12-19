from __future__ import annotations

import argparse
import csv
import time
from pathlib import Path
from typing import Dict, List, Tuple

import torch
import yaml
from PIL import Image

from datasets import LOLDataset, collect_paired_paths
from models import build_model
from utils import (
    compute_psnr,
    compute_ssim_metric,
    count_parameters,
    save_zoomed_patch_comparison,
    tensor_to_pil,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate single or multiple trained models on LOL-test (eval15)."
    )
    parser.add_argument("--config", type=str, help="YAML config for single-model evaluation.")
    parser.add_argument("--checkpoint", type=str, help="Checkpoint (.pth) for single evaluation.")
    parser.add_argument(
        "--experiments",
        nargs="+",
        help="Compare multiple experiments formatted as config.yaml:checkpoint.pth",
    )
    parser.add_argument(
        "--data-dir",
        type=str,
        default="data/LOL/eval15",
        help="Path to LOL-test directory containing low/ and high/.",
    )
    parser.add_argument(
        "--out-dir",
        type=str,
        default="results/eval15_comparison",
        help="Output directory for comparison summary and zoomed plots.",
    )
    return parser.parse_args()


def load_model_from_ckpt(
    cfg_path: str, ckpt_path: str, device: torch.device
) -> Tuple[dict, torch.nn.Module]:
    with open(cfg_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    model = build_model(cfg).to(device)
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    state_dict = ckpt["model_state_dict"] if "model_state_dict" in ckpt else ckpt
    model.load_state_dict(state_dict)
    model.eval()
    return cfg, model


@torch.no_grad()
def evaluate_single_experiment(
    cfg: dict,
    model: torch.nn.Module,
    test_loader: torch.utils.data.DataLoader,
    device: torch.device,
    save_dir: Path,
) -> Tuple[dict, Dict[str, Image.Image]]:
    save_images_dir = save_dir / "images"
    save_images_dir.mkdir(parents=True, exist_ok=True)

    psnr_list: List[float] = []
    ssim_list: List[float] = []
    latencies_ms: List[float] = []
    restored_pils: Dict[str, Image.Image] = {}

    csv_path = save_dir / "eval15_metrics.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["image", "psnr_db", "ssim", "latency_ms"])

        for batch in test_loader:
            low = batch["low"].to(device)
            high = batch["high"].to(device)
            name = batch["name"][0]

            if device.type == "cuda":
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            pred = torch.clamp(model(low), 0.0, 1.0)
            if device.type == "cuda":
                torch.cuda.synchronize()
            elapsed_ms = (time.perf_counter() - t0) * 1000.0

            psnr_val = compute_psnr(pred, high)
            ssim_val = compute_ssim_metric(pred, high)

            psnr_list.append(psnr_val)
            ssim_list.append(ssim_val)
            latencies_ms.append(elapsed_ms)

            pil_pred = tensor_to_pil(pred[0])
            pil_pred.save(save_images_dir / name)
            restored_pils[name] = pil_pred

            writer.writerow([name, f"{psnr_val:.4f}", f"{ssim_val:.4f}", f"{elapsed_ms:.2f}"])

    summary = {
        "experiment": cfg["experiment_name"],
        "model": cfg["model"]["name"],
        "loss": cfg["loss"]["name"],
        "params": count_parameters(model),
        "mean_psnr": sum(psnr_list) / len(psnr_list),
        "mean_ssim": sum(ssim_list) / len(ssim_list),
        "mean_latency_ms": sum(latencies_ms) / len(latencies_ms),
    }
    return summary, restored_pils


def main() -> None:
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    pairs = collect_paired_paths(
        Path(args.data_dir) / "low", Path(args.data_dir) / "high"
    )
    test_ds = LOLDataset(pairs, mode="eval")
    test_loader = torch.utils.data.DataLoader(test_ds, batch_size=1, shuffle=False)

    exp_specs: List[Tuple[str, str]] = []
    if args.experiments:
        for spec in args.experiments:
            cfg_p, ckpt_p = spec.split(":", maxsplit=1)
            exp_specs.append((cfg_p, ckpt_p))
    elif args.config and args.checkpoint:
        exp_specs.append((args.config, args.checkpoint))
    else:
        raise ValueError("Provide either (--config and --checkpoint) or --experiments.")

    # Compute raw input baseline on LOL-test for direct reference.
    raw_psnrs, raw_ssims = [], []
    input_pils: Dict[str, Image.Image] = {}
    gt_pils: Dict[str, Image.Image] = {}
    for batch in test_loader:
        name = batch["name"][0]
        low, high = batch["low"], batch["high"]
        raw_psnrs.append(compute_psnr(low, high))
        raw_ssims.append(compute_ssim_metric(low, high))
        input_pils[name] = tensor_to_pil(low[0])
        gt_pils[name] = tensor_to_pil(high[0])

    print(
        f"Raw LOL-test Input -> Mean PSNR: {sum(raw_psnrs)/len(raw_psnrs):.3f} dB | "
        f"Mean SSIM: {sum(raw_ssims)/len(raw_ssims):.4f}"
    )

    all_summaries: List[dict] = []
    all_restored: Dict[str, Dict[str, Image.Image]] = {}

    for cfg_path, ckpt_path in exp_specs:
        cfg, model = load_model_from_ckpt(cfg_path, ckpt_path, device)
        save_dir = Path(cfg["paths"]["result_dir"]) / "eval15"
        summary, restored_pils = evaluate_single_experiment(
            cfg, model, test_loader, device, save_dir
        )
        all_summaries.append(summary)
        all_restored[summary["experiment"]] = restored_pils
        print(
            f"[{summary['experiment']}] Params: {summary['params']:,} | "
            f"PSNR: {summary['mean_psnr']:.3f} dB | SSIM: {summary['mean_ssim']:.4f} | "
            f"Latency: {summary['mean_latency_ms']:.1f} ms"
        )

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    summary_csv = out_dir / "comparison_summary.csv"
    with open(summary_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "experiment",
                "model",
                "loss",
                "params",
                "mean_psnr",
                "mean_ssim",
                "mean_latency_ms",
            ],
        )
        writer.writeheader()
        writer.writerows(all_summaries)

    # Generate zoomed-in patch comparisons for the first 5 test images.
    zoom_dir = out_dir / "zoomed_comparisons"
    for name in list(input_pils.keys())[:5]:
        panel: Dict[str, Image.Image] = {"Low-Light Input": input_pils[name]}
        for exp_name, img_map in all_restored.items():
            panel[exp_name] = img_map[name]
        panel["Ground Truth"] = gt_pils[name]
        save_zoomed_patch_comparison(panel, zoom_dir / f"zoom_{Path(name).stem}.png")

    print(f"Saved summary table to '{summary_csv}' and zoomed comparisons to '{zoom_dir}'.")


if __name__ == "__main__":
    main()
