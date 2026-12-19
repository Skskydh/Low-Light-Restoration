from __future__ import annotations

import argparse
import csv
from pathlib import Path
from typing import Dict, List, Tuple

import torch
import torch.nn as nn
import yaml
from tqdm import tqdm

from datasets import build_dataloaders
from losses import build_loss
from models import build_model
from utils import (
    compute_psnr,
    compute_ssim_metric,
    count_parameters,
    plot_training_curves,
    save_comparison_grid,
    set_seed,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train low-light restoration model on LOL.")
    parser.add_argument("--config", type=str, required=True, help="Path to YAML config file.")
    parser.add_argument("--resume", type=str, default=None, help="Optional checkpoint path.")
    parser.add_argument("--epochs", type=int, default=None, help="Override epoch count from config.")
    parser.add_argument("--batch-size", type=int, default=None, help="Override batch size from config.")
    parser.add_argument(
        "--patches-per-image",
        type=int,
        default=None,
        help="Override patches_per_image from config.",
    )
    return parser.parse_args()


def load_config(path: str | Path) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def train_one_epoch(
    model: nn.Module,
    loader: torch.utils.data.DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    scaler: torch.amp.GradScaler,
    device: torch.device,
    use_amp: bool,
    grad_clip: float,
) -> float:
    model.train()
    running_loss = 0.0
    pbar = tqdm(loader, desc="Train", leave=False)

    for batch in pbar:
        low = batch["low"].to(device, non_blocking=True)
        high = batch["high"].to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast(device_type=device.type, enabled=use_amp):
            pred = model(low)
            loss = criterion(pred, high)

        scaler.scale(loss).backward()
        if grad_clip > 0:
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=grad_clip)
        scaler.step(optimizer)
        scaler.update()

        loss_val = float(loss.item())
        running_loss += loss_val
        pbar.set_postfix(loss=f"{loss_val:.4f}")

    return running_loss / max(1, len(loader))


@torch.no_grad()
def validate(
    model: nn.Module,
    loader: torch.utils.data.DataLoader,
    device: torch.device,
    max_samples_to_save: int = 3,
) -> Tuple[float, float, List[Tuple[str, torch.Tensor, torch.Tensor, torch.Tensor]]]:
    model.eval()
    psnr_total = 0.0
    ssim_total = 0.0
    visual_samples: List[Tuple[str, torch.Tensor, torch.Tensor, torch.Tensor]] = []

    for idx, batch in enumerate(loader):
        low = batch["low"].to(device, non_blocking=True)
        high = batch["high"].to(device, non_blocking=True)
        name = batch["name"][0]

        pred = torch.clamp(model(low), 0.0, 1.0)
        psnr_total += compute_psnr(pred, high)
        ssim_total += compute_ssim_metric(pred, high)

        if idx < max_samples_to_save:
            visual_samples.append((name, low[0].cpu(), pred[0].cpu(), high[0].cpu()))

    count = max(1, len(loader))
    return psnr_total / count, ssim_total / count, visual_samples


def save_checkpoint(
    path: Path,
    epoch: int,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler._LRScheduler,
    best_psnr: float,
    best_ssim: float,
    cfg: dict,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict(),
            "best_psnr": best_psnr,
            "best_ssim": best_ssim,
            "config": cfg,
        },
        path,
    )


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config)
    if args.epochs is not None:
        cfg["train"]["epochs"] = args.epochs
    if args.batch_size is not None:
        cfg["train"]["batch_size"] = args.batch_size
    if args.patches_per_image is not None:
        cfg["data"]["patches_per_image"] = args.patches_per_image

    set_seed(cfg.get("seed", 42))

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    t_cfg = cfg["train"]
    use_amp = bool(t_cfg.get("use_amp", True) and device.type == "cuda")

    ckpt_dir = Path(cfg["paths"]["checkpoint_dir"])
    res_dir = Path(cfg["paths"]["result_dir"])
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    res_dir.mkdir(parents=True, exist_ok=True)

    train_loader, val_loader, _ = build_dataloaders(cfg)
    model = build_model(cfg).to(device)
    criterion = build_loss(cfg).to(device)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=t_cfg["lr"],
        betas=(0.9, 0.999),
        weight_decay=t_cfg.get("weight_decay", 1e-4),
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=t_cfg["epochs"],
        eta_min=t_cfg.get("min_lr", 1e-6),
    )
    scaler = torch.amp.GradScaler(device.type, enabled=use_amp)

    start_epoch = 1
    best_psnr = -1.0
    best_ssim = -1.0

    if args.resume:
        ckpt = torch.load(args.resume, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model_state_dict"])
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        scheduler.load_state_dict(ckpt["scheduler_state_dict"])
        start_epoch = int(ckpt["epoch"]) + 1
        best_psnr = float(ckpt.get("best_psnr", -1.0))
        best_ssim = float(ckpt.get("best_ssim", -1.0))
        print(f"Resumed from '{args.resume}' at epoch {start_epoch}.")

    print(
        f"Experiment: {cfg['experiment_name']} | Device: {device} | "
        f"Model: {cfg['model']['name']} ({count_parameters(model):,} params) | "
        f"Loss: {cfg['loss']['name']}"
    )

    history_path = res_dir / "history.csv"
    write_header = not (args.resume and history_path.exists())
    if write_header:
        with open(history_path, "w", newline="", encoding="utf-8") as f:
            csv.writer(f).writerow(["epoch", "lr", "train_loss", "val_psnr", "val_ssim"])

    val_interval = 1 if t_cfg["epochs"] <= 10 else t_cfg.get("val_interval", 5)
    sample_interval = t_cfg.get("save_sample_interval", 25)
    grad_clip = t_cfg.get("grad_clip", 1.0)

    for epoch in range(start_epoch, t_cfg["epochs"] + 1):
        train_loss = train_one_epoch(
            model, train_loader, criterion, optimizer, scaler, device, use_amp, grad_clip
        )
        scheduler.step()
        current_lr = optimizer.param_groups[0]["lr"]

        val_psnr_str = ""
        val_ssim_str = ""

        if epoch % val_interval == 0 or epoch == t_cfg["epochs"]:
            val_psnr, val_ssim, visual_samples = validate(model, val_loader, device)
            val_psnr_str = f"{val_psnr:.4f}"
            val_ssim_str = f"{val_ssim:.4f}"

            print(
                f"Epoch [{epoch:03d}/{t_cfg['epochs']:03d}] "
                f"LR: {current_lr:.2e} | Loss: {train_loss:.4f} | "
                f"Val PSNR: {val_psnr:.3f} dB | Val SSIM: {val_ssim:.4f}"
            )

            if val_psnr > best_psnr:
                best_psnr = val_psnr
                save_checkpoint(
                    ckpt_dir / "best_psnr.pth",
                    epoch,
                    model,
                    optimizer,
                    scheduler,
                    best_psnr,
                    best_ssim,
                    cfg,
                )
            if val_ssim > best_ssim:
                best_ssim = val_ssim
                save_checkpoint(
                    ckpt_dir / "best_ssim.pth",
                    epoch,
                    model,
                    optimizer,
                    scheduler,
                    best_psnr,
                    best_ssim,
                    cfg,
                )

            if epoch % sample_interval == 0 or epoch == t_cfg["epochs"]:
                save_comparison_grid(
                    visual_samples, res_dir / "val_samples" / f"epoch_{epoch:03d}.png"
                )
        else:
            print(
                f"Epoch [{epoch:03d}/{t_cfg['epochs']:03d}] "
                f"LR: {current_lr:.2e} | Loss: {train_loss:.4f}"
            )

        with open(history_path, "a", newline="", encoding="utf-8") as f:
            csv.writer(f).writerow(
                [epoch, f"{current_lr:.8f}", f"{train_loss:.6f}", val_psnr_str, val_ssim_str]
            )

        save_checkpoint(
            ckpt_dir / "last.pth",
            epoch,
            model,
            optimizer,
            scheduler,
            best_psnr,
            best_ssim,
            cfg,
        )

    plot_training_curves(history_path, res_dir / "training_curves.png")
    print(f"Training finished. Best Val PSNR: {best_psnr:.3f} dB | Best Val SSIM: {best_ssim:.4f}")


if __name__ == "__main__":
    main()
