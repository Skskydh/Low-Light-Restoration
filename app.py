from __future__ import annotations

import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import gradio as gr
import numpy as np
import torch
import yaml
from PIL import Image

from models import build_model
from utils import compute_psnr, compute_ssim_metric, tensor_to_pil

CONFIG_TO_CHECKPOINT: List[Tuple[str, str, str]] = [
    ("Proposed: Att-ResUNet (L1+SSIM)", "configs/att_res_unet_l1_ssim.yaml", "checkpoints/att_res_unet_l1_ssim/best_psnr.pth"),
    ("Ablation: Att-ResUNet (L1)", "configs/att_res_unet_l1.yaml", "checkpoints/att_res_unet_l1/best_psnr.pth"),
    ("Ablation: Att-ResUNet (L2)", "configs/att_res_unet_l2.yaml", "checkpoints/att_res_unet_l2/best_psnr.pth"),
    ("Baseline 2: U-Net Standar (L1+SSIM)", "configs/unet_l1_ssim.yaml", "checkpoints/unet_l1_ssim/best_psnr.pth"),
    ("Baseline 1: DnCNN (L1)", "configs/dncnn_l1.yaml", "checkpoints/dncnn_l1/best_psnr.pth"),
]

_MODEL_CACHE: Dict[str, torch.nn.Module] = {}
_DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _discover_available_models() -> Dict[str, Tuple[str, str]]:
    available = {}
    for label, cfg_path, ckpt_path in CONFIG_TO_CHECKPOINT:
        if Path(cfg_path).exists() and Path(ckpt_path).exists():
            available[label] = (cfg_path, ckpt_path)
    return available


def _get_model(label: str, available: Dict[str, Tuple[str, str]]) -> torch.nn.Module:
    if label in _MODEL_CACHE:
        return _MODEL_CACHE[label]
    cfg_path, ckpt_path = available[label]
    with open(cfg_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    model = build_model(cfg).to(_DEVICE)
    ckpt = torch.load(ckpt_path, map_location=_DEVICE, weights_only=False)
    state_dict = ckpt["model_state_dict"] if "model_state_dict" in ckpt else ckpt
    model.load_state_dict(state_dict)
    model.eval()
    _MODEL_CACHE[label] = model
    return model


@torch.no_grad()
def run_inference(
    low_img: Optional[Image.Image],
    gt_img: Optional[Image.Image],
    model_label: str,
) -> Tuple[Optional[Image.Image], str]:
    if low_img is None:
        return None, "Unggah citra low-light terlebih dahulu."

    available = _discover_available_models()
    if model_label not in available:
        return None, f"Checkpoint untuk '{model_label}' belum ditemukan. Jalankan train.py terlebih dahulu."

    model = _get_model(model_label, available)
    arr = np.asarray(low_img.convert("RGB"), dtype=np.float32) / 255.0
    low_t = torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0).to(_DEVICE)

    if _DEVICE.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    pred_t = torch.clamp(model(low_t), 0.0, 1.0)
    if _DEVICE.type == "cuda":
        torch.cuda.synchronize()
    latency_ms = (time.perf_counter() - t0) * 1000.0

    pred_pil = tensor_to_pil(pred_t[0])
    info = f"**Model:** {model_label}\n**Resolusi:** {low_img.size[0]}x{low_img.size[1]}\n**Waktu Inferensi:** {latency_ms:.1f} ms ({_DEVICE.type.upper()})"

    if gt_img is not None:
        gt_arr = np.asarray(gt_img.convert("RGB").resize(low_img.size), dtype=np.float32) / 255.0
        gt_t = torch.from_numpy(gt_arr).permute(2, 0, 1).unsqueeze(0).to(_DEVICE)
        psnr_val = compute_psnr(pred_t, gt_t)
        ssim_val = compute_ssim_metric(pred_t, gt_t)
        info += f"\n**PSNR:** {psnr_val:.3f} dB\n**SSIM:** {ssim_val:.4f}"

    return pred_pil, info


def build_demo() -> gr.Blocks:
    available = _discover_available_models()
    choices = list(available.keys()) if available else [item[0] for item in CONFIG_TO_CHECKPOINT]

    sample_dir = Path("data/LOL/eval15/low")
    gt_dir = Path("data/LOL/eval15/high")
    examples = []
    if sample_dir.is_dir():
        for p in sorted(sample_dir.glob("*.png"))[:4]:
            gt_p = gt_dir / p.name
            examples.append([str(p), str(gt_p) if gt_p.exists() else None, choices[0]])

    with gr.Blocks(title="Low-Light Image Restoration Demo") as demo:
        gr.Markdown(
            "# Restorasi & Reduksi Noise Citra Low-Light (Dataset LOL)\n"
            "Purwarupa demonstrasi untuk membandingkan **Attention-Guided Residual U-Net**, "
            "**U-Net Standar**, dan **DnCNN** pada domain RGB."
        )
        with gr.Row():
            low_input = gr.Image(type="pil", label="Citra Low-Light Input")
            gt_input = gr.Image(type="pil", label="Ground Truth Normal-Light (Opsional)")
            restored_output = gr.Image(type="pil", label="Hasil Restorasi")

        with gr.Row():
            model_dropdown = gr.Dropdown(choices=choices, value=choices[0], label="Pilih Model")
            run_btn = gr.Button("Proses Restorasi", variant="primary")

        metrics_md = gr.Markdown("Status: Siap memproses.")
        run_btn.click(
            fn=run_inference,
            inputs=[low_input, gt_input, model_dropdown],
            outputs=[restored_output, metrics_md],
        )

        if examples:
            gr.Examples(
                examples=examples,
                inputs=[low_input, gt_input, model_dropdown],
                label="Contoh dari LOL-test (eval15)",
            )

    return demo


if __name__ == "__main__":
    app = build_demo()
    app.launch()
