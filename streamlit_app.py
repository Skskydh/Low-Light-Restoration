from __future__ import annotations

import os
import time
from io import BytesIO
from pathlib import Path
from typing import Dict, List, Optional, Tuple

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
import torch
import yaml
from PIL import Image, ImageDraw

try:
    torch.set_num_threads(1)
except Exception:
    pass

from models import build_model
from utils import compute_psnr, compute_ssim_metric, count_parameters, tensor_to_pil

BASE_DIR = Path(__file__).resolve().parent


def resolve_app_path(path_like: str | Path) -> Path:
    """Resolve relative paths against BASE_DIR so deployment CWD never breaks lookups."""
    p = Path(path_like)
    return p if p.is_absolute() else (BASE_DIR / p)

st.set_page_config(
    page_title="Low-Light Restoration Factory — Dataset LOL",
    page_icon="⚡",
    layout="wide",
)

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}

NAV_PAGES = [
    ("beranda", "🏠 Beranda"),
    ("data", "1. Sumber Data LOL"),
    ("model", "2. Arsitektur Model"),
    ("run", "3. Proses & Uji"),
    ("compare", "4. Perbandingan & Zoom"),
    ("benchmark", "5. Tabel & Kurva"),
]

MODEL_CATALOG = [
    {
        "key": "dncnn_l1",
        "title": "DnCNN",
        "subtitle": "Baseline 1",
        "badge": "RINGAN • CEPAT",
        "accent": "#2B6BF3",
        "params_tag": "558K PARAMS",
        "architecture_flow": "Input RGB → Conv 3×3 + ReLU → [Conv+BN+ReLU]×15 → Conv 3×3 → (+ Input)",
        "role": "Mengukur kapasitas reduksi noise CNN datar tanpa ekstraksi fitur multiskala.",
        "config": "configs/dncnn_l1.yaml",
        "checkpoint_dir": "checkpoints/dncnn_l1",
        "default_on": True,
    },
    {
        "key": "unet_l1_ssim",
        "title": "U-Net Standar",
        "subtitle": "Baseline 2",
        "badge": "MULTISKALA",
        "accent": "#00A878",
        "params_tag": "8.63M PARAMS",
        "architecture_flow": "Encoder 4-Level (MaxPool) → Bottleneck → Decoder Bilinear Resize-Conv + Skip → (+ Input)",
        "role": "Mengukur kontribusi fitur multiskala dalam memulihkan iluminasi global.",
        "config": "configs/unet_l1_ssim.yaml",
        "checkpoint_dir": "checkpoints/unet_l1_ssim",
        "default_on": True,
    },
    {
        "key": "att_res_unet_l1_ssim",
        "title": "Att-ResUNet",
        "subtitle": "Model Usulan",
        "badge": "REKOMENDASI",
        "accent": "#FF4D8D",
        "params_tag": "8.31M PARAMS",
        "architecture_flow": "Residual Encoder 4-Level → Attention Bottleneck → Channel+Spatial Skip Gate → Residual Decoder",
        "role": "Menekan noise sensor sekaligus menjaga ketajaman tepi & warna (L1+SSIM).",
        "config": "configs/att_res_unet_l1_ssim.yaml",
        "checkpoint_dir": "checkpoints/att_res_unet_l1_ssim",
        "default_on": True,
    },
]

ABLATION_CATALOG = [
    {
        "key": "dncnn_l2",
        "title": "DnCNN (L2)",
        "subtitle": "Ablasi",
        "badge": "ABLASI L2",
        "accent": "#64748B",
        "config": "configs/dncnn_l2.yaml",
        "checkpoint_dir": "checkpoints/dncnn_l2",
    },
    {
        "key": "unet_l2",
        "title": "U-Net (L2)",
        "subtitle": "Ablasi",
        "badge": "ABLASI L2",
        "accent": "#64748B",
        "config": "configs/unet_l2.yaml",
        "checkpoint_dir": "checkpoints/unet_l2",
    },
    {
        "key": "att_res_unet_l2",
        "title": "Att-ResUNet (L2)",
        "subtitle": "Ablasi",
        "badge": "ABLASI L2",
        "accent": "#F59E0B",
        "config": "configs/att_res_unet_l2.yaml",
        "checkpoint_dir": "checkpoints/att_res_unet_l2",
    },
    {
        "key": "att_res_unet_l1",
        "title": "Att-ResUNet (L1)",
        "subtitle": "Ablasi",
        "badge": "ABLASI L1",
        "accent": "#F59E0B",
        "config": "configs/att_res_unet_l1.yaml",
        "checkpoint_dir": "checkpoints/att_res_unet_l1",
    },
    {
        "key": "res_unet_no_att_l1_ssim",
        "title": "ResUNet No-Attn",
        "subtitle": "Ablasi",
        "badge": "NO-ATT",
        "accent": "#F59E0B",
        "config": "configs/res_unet_no_att_l1_ssim.yaml",
        "checkpoint_dir": "checkpoints/res_unet_no_att_l1_ssim",
    },
]

LITERATURE_BENCHMARKS = [
    {"Metode": "Input Mentah LOL-test (Li et al., 2022)", "PSNR (dB)": 7.773, "SSIM": 0.181},
    {"Metode": "Zero-DCE (Guo et al., 2020)", "PSNR (dB)": 14.861, "SSIM": 0.589},
    {"Metode": "Retinex-Net (Wei et al., 2018)", "PSNR (dB)": 16.774, "SSIM": 0.462},
    {"Metode": "KinD (Acuan Terawasi, Li et al., 2022)", "PSNR (dB)": 17.648, "SSIM": 0.779},
]


def resolve_checkpoint(ckpt_dir: str, preferred: str = "best_psnr.pth") -> Optional[Path]:
    """Return available checkpoint path inside ckpt_dir, prioritizing preferred."""
    d = resolve_app_path(ckpt_dir)
    if not d.is_dir():
        return None
    for fname in (preferred, "best_psnr.pth", "infer_best_psnr.pth", "best_ssim.pth", "last.pth"):
        candidate = d / fname
        if candidate.is_file():
            return candidate
    return None


def list_available_ckpt_files(ckpt_dir: str) -> List[str]:
    d = resolve_app_path(ckpt_dir)
    if not d.is_dir():
        return []
    return [f for f in ("best_psnr.pth", "infer_best_psnr.pth", "best_ssim.pth", "last.pth") if (d / f).is_file()]


def inject_pop_art_css() -> None:
    st.html(
        """
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@500;700;800&family=Space+Grotesk:wght@700&display=swap');

        html, body, [class*="css"] {
            font-family: 'Plus Jakarta Sans', sans-serif;
        }
        .stApp {
            background-color: #FFFDF5;
            color: #111827;
        }
        header[data-testid="stHeader"] {
            background: transparent !important;
            height: 2.5rem !important;
        }
        .block-container {
            padding-top: 3.4rem !important;
            padding-bottom: 2.5rem !important;
            max-width: 1220px !important;
        }

        /* Colored Band Containers via st.container(key=...) */
        .st-key-nav_bar {
            background-color: #FFD800 !important;
            border: 3px solid #111827 !important;
            border-radius: 12px !important;
            padding: 10px 12px !important;
            box-shadow: 5px 5px 0 #111827 !important;
            margin-bottom: 16px !important;
        }
        .st-key-band_yellow,
        .st-key-band_yellow_bench {
            background-color: #FFD800 !important;
            border: 3px solid #111827 !important;
            border-radius: 14px !important;
            padding: 18px 20px !important;
            box-shadow: 6px 6px 0 #111827 !important;
            margin-bottom: 16px !important;
        }
        .st-key-band_pink {
            background-color: #FF9EBB !important;
            border: 3px solid #111827 !important;
            border-radius: 14px !important;
            padding: 18px 20px !important;
            box-shadow: 6px 6px 0 #111827 !important;
            margin-bottom: 16px !important;
        }
        .st-key-band_green {
            background-color: #74C686 !important;
            border: 3px solid #111827 !important;
            border-radius: 14px !important;
            padding: 18px 20px !important;
            box-shadow: 6px 6px 0 #111827 !important;
            margin-bottom: 16px !important;
        }
        .st-key-band_cyan {
            background-color: #8CE0F8 !important;
            border: 3px solid #111827 !important;
            border-radius: 14px !important;
            padding: 18px 20px !important;
            box-shadow: 6px 6px 0 #111827 !important;
            margin-bottom: 16px !important;
        }

        /* Nav Buttons inside nav_bar */
        .st-key-nav_bar div.stButton > button {
            border: 2.5px solid #111827 !important;
            border-radius: 999px !important;
            font-weight: 800 !important;
            font-size: 0.8rem !important;
            padding: 0.35rem 0.6rem !important;
            box-shadow: 2px 2px 0 #111827 !important;
        }
        .st-key-nav_bar div.stButton > button[kind="secondary"] {
            background: #FFFDF5 !important;
            color: #111827 !important;
        }
        .st-key-nav_bar div.stButton > button[kind="primary"] {
            background: #2B6BF3 !important;
            color: #FFFFFF !important;
        }

        /* Primary Action Buttons */
        div.stButton > button[kind="primary"] {
            background: #2B6BF3 !important;
            color: #FFFFFF !important;
            border: 3px solid #111827 !important;
            border-radius: 10px !important;
            font-weight: 800 !important;
            box-shadow: 4px 4px 0 #111827 !important;
        }
        div.stButton > button[kind="primary"]:hover {
            background: #1D4ED8 !important;
        }

        /* Crisp Inputs, Uploaders, Selectboxes, Expanders, Images, Tabs */
        div[data-baseweb="input"], div[data-baseweb="select"] > div {
            background-color: #FFFDF5 !important;
            border: 2px solid #111827 !important;
            border-radius: 8px !important;
            color: #111827 !important;
        }
        section[data-testid="stFileUploaderDropzone"] {
            background-color: #FFFDF5 !important;
            border: 2.5px dashed #111827 !important;
            border-radius: 10px !important;
            color: #111827 !important;
        }
        div[data-testid="stExpander"] {
            background-color: #FFFDF5 !important;
            border: 2.5px solid #111827 !important;
            border-radius: 10px !important;
            box-shadow: 3px 3px 0 #111827 !important;
        }
        div[data-testid="stImage"] img {
            border: 2.5px solid #111827 !important;
            border-radius: 8px !important;
            background: #111827;
        }
        button[data-baseweb="tab"] {
            background: #FFFDF5 !important;
            border: 2px solid #111827 !important;
            border-radius: 8px 8px 0 0 !important;
            font-weight: 800 !important;
            color: #111827 !important;
            margin-right: 4px !important;
        }
        button[data-baseweb="tab"][aria-selected="true"] {
            background: #FFD800 !important;
        }
        </style>
        """
    )


def render_hero() -> None:
    st.html(
        """
        <div style="background:#2B6BF3;border:3px solid #111827;border-radius:14px;padding:18px 24px;box-shadow:6px 6px 0 #111827;display:flex;justify-content:space-between;align-items:center;gap:20px;flex-wrap:wrap;margin-bottom:14px;">
          <div style="flex:1.5;min-width:280px;">
            <div style="display:inline-block;background:#111827;color:#FFD800;padding:4px 12px;border-radius:8px;font-size:0.75rem;font-weight:800;margin-bottom:10px;">
              ⚡ UAS DEEP LEARNING 2026 • UIN SGD BANDUNG
            </div>
            <div>
              <div style="background:#1E4FD0;border:3.5px solid #FFD800;border-radius:10px;padding:10px 16px;box-shadow:4px 4px 0 #111827;margin-bottom:10px;display:inline-block;">
                <h1 style="font-family:'Space Grotesk',sans-serif;margin:0;color:#FFD800;font-size:1.72rem;line-height:1.15;text-shadow:2px 2px 0 #111827;">
                  LOW-LIGHT RESTORATION FACTORY
                </h1>
              </div>
            </div>
            <div style="color:#FFFFFF;font-size:0.92rem;font-weight:600;line-height:1.45;margin-bottom:12px;max-width:660px;">
              Sistem uji coba &amp; perbandingan interaktif restorasi citra gelap dunia nyata pada domain RGB
              menggunakan <b>DnCNN</b>, <b>U-Net Standar</b>, dan <b>Attention-Guided Residual U-Net</b>.
            </div>
            <div style="display:flex;flex-wrap:wrap;gap:8px;">
              <span style="background:#FFD800;color:#111827;border:2px solid #111827;border-radius:8px;padding:3px 10px;font-size:0.74rem;font-weight:800;">485 TRAIN / 15 LOL-TEST</span>
              <span style="background:#FF9EBB;color:#111827;border:2px solid #111827;border-radius:8px;padding:3px 10px;font-size:0.74rem;font-weight:800;">RGB 400×600 PNG</span>
              <span style="background:#74C686;color:#111827;border:2px solid #111827;border-radius:8px;padding:3px 10px;font-size:0.74rem;font-weight:800;">L1 + SSIM</span>
            </div>
          </div>

          <div style="flex:0.9;min-width:250px;background:#FFFDF5;border:3px solid #111827;border-radius:12px;padding:12px 14px;box-shadow:4px 4px 0 #111827;">
            <div style="font-size:0.74rem;font-weight:800;color:#2B6BF3;letter-spacing:0.06em;margin-bottom:8px;">
              PIPELINE EKSPERIMEN UAS DEEP LEARNING
            </div>
            <div style="display:flex;flex-direction:column;gap:6px;font-size:0.79rem;font-weight:700;color:#111827;">
              <div style="background:#DBEAFE;border:1.8px solid #111827;border-radius:7px;padding:4px 9px;">1. Baseline 1 → DnCNN (CNN Datar)</div>
              <div style="background:#D1FAE5;border:1.8px solid #111827;border-radius:7px;padding:4px 9px;">2. Baseline 2 → U-Net Standar (Multiskala)</div>
              <div style="background:#FCE7F3;border:1.8px solid #111827;border-radius:7px;padding:4px 9px;">3. Usulan → Att-ResUNet (Residual + Attention)</div>
            </div>
          </div>
        </div>
        """
    )


def render_band_header(title: str, subtitle: str) -> None:
    st.html(
        f"""
        <div style="display:flex;flex-direction:column;align-items:center;margin-bottom:12px;">
          <div style="background:#FFD800;color:#111827;border:3px solid #111827;border-radius:999px;padding:5px 22px;font-family:'Space Grotesk',sans-serif;font-size:1.02rem;font-weight:800;box-shadow:4px 4px 0 #111827;">
            {title}
          </div>
          <div style="margin-top:5px;background:#FFFDF5;color:#111827;border:2px solid #111827;border-radius:6px;padding:2px 10px;font-size:0.7rem;font-weight:800;letter-spacing:0.06em;">
            ◀ &nbsp; {subtitle} &nbsp; ▶
          </div>
        </div>
        """
    )


def render_pop_metric(label: str, value: str, pink_header: bool = False) -> None:
    if pink_header:
        st.html(
            f'<div style="background:#FFFDF5;border:3px solid #111827;border-radius:10px;overflow:hidden;text-align:center;box-shadow:4px 4px 0 #111827;">'
            f'<div style="background:#FF9EBB;border-bottom:2.5px solid #111827;padding:4px 8px;font-size:0.72rem;font-weight:800;color:#111827;">{label}</div>'
            f'<div style="padding:9px 8px;font-family:\'Space Grotesk\',sans-serif;font-size:1rem;font-weight:800;color:#111827;">{value}</div></div>'
        )
    else:
        st.html(
            f'<div style="background:#FFFDF5;border:3px solid #111827;border-radius:10px;padding:10px 8px;text-align:center;box-shadow:4px 4px 0 #111827;">'
            f'<div style="font-size:0.72rem;font-weight:800;color:#475569;text-transform:uppercase;margin-bottom:3px;">{label}</div>'
            f'<div style="font-family:\'Space Grotesk\',sans-serif;font-size:1.08rem;font-weight:800;color:#111827;">{value}</div></div>'
        )


@st.cache_resource(max_entries=3, show_spinner=False)
def load_trained_model(cfg_path: str, ckpt_path: str) -> Tuple[dict, torch.nn.Module, torch.device]:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    with open(resolve_app_path(cfg_path), "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    model = build_model(cfg).to(device)
    ckpt = torch.load(resolve_app_path(ckpt_path), map_location=device, weights_only=False)
    state_dict = ckpt["model_state_dict"] if "model_state_dict" in ckpt else ckpt
    model.load_state_dict(state_dict)
    model.eval()
    return cfg, model, device


def scan_dataset_folder(low_dir: Path, high_dir: Optional[Path]) -> List[Tuple[str, Path, Optional[Path]]]:
    if not low_dir.is_dir():
        return []
    low_files = sorted(
        p for p in low_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
    )
    items: List[Tuple[str, Path, Optional[Path]]] = []
    for lp in low_files:
        hp = (high_dir / lp.name) if (high_dir and (high_dir / lp.name).is_file()) else None
        items.append((lp.name, lp, hp))
    return items


@st.cache_data(max_entries=2, show_spinner=False)
def load_default_lol_items(folder_str: str) -> List[Tuple[str, Image.Image, Optional[Image.Image]]]:
    low_path = resolve_app_path(folder_str)
    high_guess = low_path.parent / "high"
    scanned = scan_dataset_folder(low_path, high_guess if high_guess.is_dir() else None)
    loaded: List[Tuple[str, Image.Image, Optional[Image.Image]]] = []
    for name, lp, hp in scanned:
        with Image.open(lp) as im_l:
            pil_l = im_l.convert("RGB")
        pil_h = None
        if hp is not None:
            with Image.open(hp) as im_h:
                pil_h = im_h.convert("RGB")
        loaded.append((name, pil_l, pil_h))
    return loaded


@torch.no_grad()
def infer_single_image(
    model: torch.nn.Module, device: torch.device, low_pil: Image.Image, gt_pil: Optional[Image.Image]
) -> Tuple[Image.Image, float, Optional[float], Optional[float]]:
    arr = np.asarray(low_pil.convert("RGB"), dtype=np.float32) / 255.0
    low_t = torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0).to(device)

    if device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    pred_t = torch.clamp(model(low_t), 0.0, 1.0)
    if device.type == "cuda":
        torch.cuda.synchronize()
    latency_ms = (time.perf_counter() - t0) * 1000.0

    psnr_val: Optional[float] = None
    ssim_val: Optional[float] = None
    if gt_pil is not None:
        gt_arr = np.asarray(gt_pil.convert("RGB").resize(low_pil.size), dtype=np.float32) / 255.0
        gt_t = torch.from_numpy(gt_arr).permute(2, 0, 1).unsqueeze(0).to(device)
        psnr_val = compute_psnr(pred_t, gt_t)
        ssim_val = compute_ssim_metric(pred_t, gt_t)

    return tensor_to_pil(pred_t[0]), latency_ms, psnr_val, ssim_val


def draw_roi_and_crop(img: Image.Image, roi_x: int, roi_y: int, patch_size: int) -> Tuple[Image.Image, Image.Image]:
    boxed = img.copy()
    draw = ImageDraw.Draw(boxed)
    draw.rectangle(
        [roi_x, roi_y, roi_x + patch_size, roi_y + patch_size],
        outline="#22c55e",
        width=3,
    )
    crop = img.crop((roi_x, roi_y, roi_x + patch_size, roi_y + patch_size)).resize(
        (256, 256), resample=Image.NEAREST
    )
    return boxed, crop


def execute_restoration_batch(
    dataset_items: List[Tuple[str, Image.Image, Optional[Image.Image]]],
    selected_models: List[dict],
) -> None:
    progress_bar = st.progress(0)
    status_box = st.empty()

    total_tasks = len(dataset_items) * len(selected_models)
    done_tasks = 0
    t_start = time.perf_counter()

    per_image_results: Dict[str, Dict[str, dict]] = {name: {} for name, _, _ in dataset_items}
    model_aggregates: List[dict] = []

    for spec in selected_models:
        cfg, model, device = load_trained_model(spec["config"], spec["checkpoint"])
        psnrs, ssims, lats = [], [], []

        for idx, (fname, pil_l, pil_h) in enumerate(dataset_items, start=1):
            pred_pil, lat_ms, psnr_v, ssim_v = infer_single_image(model, device, pil_l, pil_h)
            per_image_results[fname][spec["key"]] = {
                "title": spec["title"],
                "image": pred_pil,
                "latency_ms": lat_ms,
                "psnr": psnr_v,
                "ssim": ssim_v,
            }
            lats.append(lat_ms)
            if psnr_v is not None:
                psnrs.append(psnr_v)
            if ssim_v is not None:
                ssims.append(ssim_v)

            done_tasks += 1
            progress_bar.progress(int(done_tasks / total_tasks * 100))
            status_box.info(f"Memproses [{spec['title']}] -> File {idx}/{len(dataset_items)}: {fname}")

        model_aggregates.append(
            {
                "Eksperimen": spec["key"],
                "Model": spec["title"],
                "Loss": cfg["loss"]["name"].upper(),
                "Parameter": f"{count_parameters(model):,}",
                "Mean PSNR (dB)": round(sum(psnrs) / len(psnrs), 3) if psnrs else None,
                "Mean SSIM": round(sum(ssims) / len(ssims), 4) if ssims else None,
                "Mean Latensi (ms)": round(sum(lats) / len(lats), 2),
            }
        )

    total_elapsed = time.perf_counter() - t_start
    status_box.success(f"Selesai memproses {total_tasks} inferensi dalam {total_elapsed:.2f} detik!")

    raw_psnrs, raw_ssims = [], []
    for fname, pil_l, pil_h in dataset_items:
        if pil_h is not None:
            l_arr = np.asarray(pil_l, dtype=np.float32) / 255.0
            h_arr = np.asarray(pil_h.resize(pil_l.size), dtype=np.float32) / 255.0
            l_t = torch.from_numpy(l_arr).permute(2, 0, 1).unsqueeze(0)
            h_t = torch.from_numpy(h_arr).permute(2, 0, 1).unsqueeze(0)
            raw_psnrs.append(compute_psnr(l_t, h_t))
            raw_ssims.append(compute_ssim_metric(l_t, h_t))
            per_image_results[fname]["__raw__"] = {"psnr": raw_psnrs[-1], "ssim": raw_ssims[-1]}

    st.session_state["eval_state"] = {
        "dataset_items": dataset_items,
        "selected_models": selected_models,
        "per_image_results": per_image_results,
        "model_aggregates": model_aggregates,
        "total_elapsed": total_elapsed,
        "raw_psnr": round(sum(raw_psnrs) / len(raw_psnrs), 3) if raw_psnrs else None,
        "raw_ssim": round(sum(raw_ssims) / len(raw_ssims), 4) if raw_ssims else None,
    }


def get_selected_models_from_state() -> List[dict]:
    ckpt_variant = st.session_state.get("ckpt_variant", "best_psnr.pth")
    selected: List[dict] = []
    for spec in MODEL_CATALOG + ABLATION_CATALOG:
        ckpt_path = resolve_checkpoint(spec["checkpoint_dir"], preferred=ckpt_variant)
        key_name = f"chk_{spec['key']}"
        default_val = spec.get("default_on", False) and (ckpt_path is not None)
        if st.session_state.get(key_name, default_val) and ckpt_path is not None:
            selected.append({**spec, "checkpoint": str(ckpt_path)})
    return selected


def render_data_section(show_preview: bool = False) -> List[Tuple[str, Image.Image, Optional[Image.Image]]]:
    with st.container(key="band_yellow"):
        render_band_header("1. SUMBER DATA CITRA LOL", "INPUT DATA MONITOR")
        col_left, col_right = st.columns([1.25, 1.75])
        dataset_items: List[Tuple[str, Image.Image, Optional[Image.Image]]] = []

        with col_left:
            st.html(
                '<div style="background:#2B6BF3;color:#FFFFFF;border:2.5px solid #111827;border-radius:8px;padding:6px 12px;font-weight:800;font-size:0.86rem;box-shadow:3px 3px 0 #111827;display:flex;justify-content:space-between;align-items:center;margin-bottom:8px;">'
                '<span>🖥️ &nbsp; PANEL PEMILIHAN DATASET</span>'
                '<span style="background:#FF4D8D;border:2px solid #111827;border-radius:999px;padding:1px 9px;font-size:0.7rem;">GO</span></div>'
            )
            source_mode = st.radio(
                "Sumber Data",
                ["Folder Dataset LOL (eval15)", "Upload Citra Manual"],
                horizontal=True,
                key="source_mode_radio",
                label_visibility="collapsed",
            )
            if source_mode == "Folder Dataset LOL (eval15)":
                folder_str = st.text_input(
                    "Path Folder Low-Light",
                    value=st.session_state.get("lol_folder_path", "data/LOL/eval15/low"),
                    key="lol_folder_path",
                    label_visibility="collapsed",
                )
                dataset_items = load_default_lol_items(folder_str)
                if dataset_items:
                    gt_count = sum(1 for _, _, h in dataset_items if h is not None)
                    st.html(
                        f'<div style="background:#D1FAE5;color:#065F46;border:2px solid #111827;border-radius:8px;padding:6px 10px;font-size:0.8rem;font-weight:700;">'
                        f'✓ Dataset valid: {len(dataset_items)} citra RGB ({gt_count} memiliki Ground Truth)</div>'
                    )
                else:
                    st.html(
                        f'<div style="background:#FEE2E2;color:#991B1B;border:2px solid #111827;border-radius:8px;padding:6px 10px;font-size:0.8rem;font-weight:700;">'
                        f'✕ Folder "{folder_str}" tidak ditemukan / kosong.</div>'
                    )
            else:
                u1, u2 = st.columns(2)
                with u1:
                    up_low = st.file_uploader("Low-Light Input", type=["png", "jpg", "jpeg"], key="up_low")
                with u2:
                    up_gt = st.file_uploader("Ground Truth (Opsional)", type=["png", "jpg", "jpeg"], key="up_gt")
                if up_low is not None:
                    pil_l = Image.open(up_low).convert("RGB")
                    pil_h = Image.open(up_gt).convert("RGB") if up_gt is not None else None
                    dataset_items.append((up_low.name, pil_l, pil_h))
                    st.html(
                        f'<div style="background:#D1FAE5;color:#065F46;border:2px solid #111827;border-radius:8px;padding:6px 10px;font-size:0.8rem;font-weight:700;">'
                        f'✓ Citra siap diuji: {up_low.name}</div>'
                    )
                else:
                    st.html(
                        '<div style="background:#FFFDF5;color:#475569;border:2px solid #111827;border-radius:8px;padding:6px 10px;font-size:0.8rem;font-weight:700;">'
                        'Unggah file PNG/JPG pada kolom di atas untuk memulai uji coba manual.</div>'
                    )

        sample_res = f"{dataset_items[0][1].size[0]} × {dataset_items[0][1].size[1]}" if dataset_items else "-"
        has_gt = any(h is not None for _, _, h in dataset_items)

        with col_right:
            m1, m2, m3, m4 = st.columns(4)
            with m1:
                render_pop_metric("Total Gambar", str(len(dataset_items)))
            with m2:
                render_pop_metric("Resolusi", sample_res)
            with m3:
                render_pop_metric("Format", "RGB PNG")
            with m4:
                render_pop_metric("Ground Truth", "Tersedia" if has_gt else "Tidak Ada")

            # Compact thumbnail preview strip right below metrics to balance column height
            st.html('<div style="height:8px;"></div>')
            if dataset_items:
                preview_count = 3 if not show_preview else min(4, len(dataset_items))
                st.html(
                    '<div style="background:#FFFDF5;border:2.5px solid #111827;border-radius:10px;padding:6px 10px;font-size:0.76rem;font-weight:800;margin-bottom:6px;box-shadow:3px 3px 0 #111827;">'
                    '🖼️ PRATINJAU SAMPEL CITRA SIAP UJI</div>'
                )
                pcols = st.columns(preview_count)
                for pcol, (fname, pil_l, _) in zip(pcols, dataset_items[:preview_count]):
                    with pcol:
                        st.image(pil_l, caption=fname, width="stretch")
            else:
                st.html(
                    '<div style="background:#FFFDF5;border:2.5px solid #111827;border-radius:10px;padding:18px 14px;text-align:center;font-size:0.82rem;font-weight:700;color:#475569;box-shadow:3px 3px 0 #111827;">'
                    'Pratinjau citra akan muncul otomatis di sini setelah sumber data dipilih.</div>'
                )

    st.session_state["dataset_items"] = dataset_items
    return dataset_items


def render_model_section(show_details: bool = False) -> List[dict]:
    with st.container(key="band_pink"):
        render_band_header("2. PILIH ARSITEKTUR MODEL", "MODEL LINEUP")

        v_left, v_right = st.columns([2.2, 1.0])
        with v_left:
            st.html(
                '<div style="background:#FFFDF5;border:2px solid #111827;border-radius:8px;padding:7px 12px;font-size:0.8rem;font-weight:700;">'
                'Pilih arsitektur yang ingin dibandingkan, lalu pilih jenis bobot <i>checkpoint</i> (.pth) di sebelah kanan.</div>'
            )
        with v_right:
            ckpt_variant = st.selectbox(
                "Varian Checkpoint",
                ["best_psnr.pth", "best_ssim.pth", "last.pth"],
                index=0,
                key="ckpt_variant",
                label_visibility="collapsed",
            )

        c1, c2, c3 = st.columns(3)
        selected: List[dict] = []

        for col, spec in zip((c1, c2, c3), MODEL_CATALOG):
            with col:
                ckpt_path = resolve_checkpoint(spec["checkpoint_dir"], preferred=ckpt_variant)
                ckpt_exists = ckpt_path is not None
                status_badge = (
                    '<span style="background:#D1FAE5;color:#065F46;border:2px solid #111827;border-radius:999px;padding:1px 9px;font-size:0.68rem;font-weight:800;">● SIAP</span>'
                    if ckpt_exists
                    else '<span style="background:#FEF3C7;color:#92400E;border:2px solid #111827;border-radius:999px;padding:1px 9px;font-size:0.68rem;font-weight:800;">● BELUM DILATIH</span>'
                )
                extra_html = (
                    f'<div style="background:#F1F5F9;border:1.5px solid #111827;border-radius:6px;padding:5px 7px;font-size:0.71rem;color:#111827;margin-top:8px;">'
                    f'<b>Alur:</b> {spec["architecture_flow"]}</div>'
                    if show_details
                    else ""
                )
                body_height = "198px" if show_details else "140px"
                st.html(
                    f"""
                    <div style="background:#FFFDF5;border:3px solid #111827;border-radius:12px;overflow:hidden;box-shadow:5px 5px 0 #111827;margin-bottom:6px;">
                      <div style="background:{spec['accent']};padding:8px 12px;border-bottom:2.5px solid #111827;display:flex;justify-content:space-between;align-items:center;color:#FFFFFF;">
                        <span style="font-weight:800;font-size:0.8rem;">{spec['subtitle'].upper()}</span>
                        <span style="background:#FFD800;color:#111827;border:2px solid #111827;border-radius:999px;padding:1px 8px;font-size:0.68rem;font-weight:800;">{spec['badge']}</span>
                      </div>
                      <div style="padding:11px 12px;height:{body_height};display:flex;flex-direction:column;justify-content:space-between;">
                        <div>
                          <div style="font-family:'Space Grotesk',sans-serif;font-size:1.05rem;font-weight:800;color:#111827;margin-bottom:4px;">{spec['title']}</div>
                          <div style="font-size:0.79rem;color:#334155;line-height:1.38;">{spec['role']}</div>
                          {extra_html}
                        </div>
                        <div style="display:flex;justify-content:space-between;align-items:center;margin-top:8px;">
                          <span style="background:#FFD800;color:#111827;border:2px solid #111827;border-radius:999px;padding:1px 9px;font-size:0.68rem;font-weight:800;">{spec['params_tag']}</span>
                          {status_badge}
                        </div>
                      </div>
                    </div>
                    """
                )
                default_val = st.session_state.get(f"chk_{spec['key']}", spec["default_on"] and ckpt_exists)
                checked = st.checkbox(
                    f"Aktifkan {spec['title']} ({spec['subtitle']})",
                    value=default_val and ckpt_exists,
                    disabled=not ckpt_exists,
                    key=f"chk_{spec['key']}",
                )
                if checked and ckpt_exists:
                    selected.append({**spec, "checkpoint": str(ckpt_path)})

        with st.expander("🧪 Opsi Studi Ablasi Tambahan (Loss L2 / L1 / Tanpa Attention)"):
            ab_cols = st.columns(len(ABLATION_CATALOG))
            missing_ab: List[str] = []
            for ab_col, ab_spec in zip(ab_cols, ABLATION_CATALOG):
                with ab_col:
                    ab_ckpt = resolve_checkpoint(ab_spec["checkpoint_dir"], preferred=ckpt_variant)
                    ab_ok = ab_ckpt is not None
                    if not ab_ok:
                        missing_ab.append(ab_spec["key"])
                    ab_chk = st.checkbox(
                        ab_spec["title"],
                        value=st.session_state.get(f"chk_{ab_spec['key']}", False) and ab_ok,
                        disabled=not ab_ok,
                        key=f"chk_{ab_spec['key']}",
                    )
                    st.html(
                        f'<div style="font-size:0.7rem;font-weight:800;color:{"#065F46" if ab_ok else "#92400E"};">'
                        f'{"✓ " + ab_ckpt.name if ab_ok else "Belum dilatih"}</div>'
                    )
                    if ab_chk and ab_ok:
                        selected.append({**ab_spec, "checkpoint": str(ab_ckpt)})
            if missing_ab:
                st.caption(
                    "Catatan: Checkpoint ablasi yang bertanda 'Belum dilatih' perlu dilatih dulu lewat `python train.py --config configs/<nama>.yaml` agar dapat dipilih."
                )

    return selected


def render_run_section(
    dataset_items: List[Tuple[str, Image.Image, Optional[Image.Image]]],
    selected_models: List[dict],
) -> None:
    with st.container(key="band_green"):
        render_band_header("3. PROSES RESTORASI & TELEMETRI", "RACE PROGRESS")

        c_info, c_btn = st.columns([2.2, 1.0])
        with c_info:
            names_str = ", ".join(m["title"] for m in selected_models) if selected_models else "Belum ada model dipilih"
            st.html(
                f'<div style="background:#FFFDF5;border:2.5px solid #111827;border-radius:10px;padding:10px 14px;font-size:0.86rem;font-weight:700;box-shadow:3px 3px 0 #111827;">'
                f'Target Uji: <b>{len(dataset_items)}</b> citra &nbsp;|&nbsp; Model Aktif: <b>{names_str}</b></div>'
            )
        with c_btn:
            run_clicked = st.button(
                "▶ MULAI RESTORASI",
                type="primary",
                width="stretch",
                key="btn_run_restoration",
                disabled=(len(dataset_items) == 0 or len(selected_models) == 0),
            )

        if run_clicked:
            execute_restoration_batch(dataset_items, selected_models)

        eval_state = st.session_state.get("eval_state")
        if eval_state:
            df_agg = pd.DataFrame(eval_state["model_aggregates"])
            best_psnr_row = (
                df_agg.loc[df_agg["Mean PSNR (dB)"].idxmax()]
                if df_agg["Mean PSNR (dB)"].notna().any()
                else None
            )
            fastest_row = df_agg.loc[df_agg["Mean Latensi (ms)"].idxmin()]

            t1, t2, t3, t4 = st.columns(4)
            with t1:
                render_pop_metric("TOTAL CITRA", f"{len(eval_state['dataset_items'])} Gambar", pink_header=True)
            with t2:
                render_pop_metric(
                    "PSNR TERTINGGI",
                    f"{best_psnr_row['Model']} ({best_psnr_row['Mean PSNR (dB)']} dB)"
                    if best_psnr_row is not None
                    else "-",
                    pink_header=True,
                )
            with t3:
                render_pop_metric(
                    "MODEL TERCEPAT",
                    f"{fastest_row['Model']} ({fastest_row['Mean Latensi (ms)']} ms)",
                    pink_header=True,
                )
            with t4:
                render_pop_metric("WAKTU SESI", f"{eval_state['total_elapsed']:.2f} Detik", pink_header=True)


def render_comparison_section(
    dataset_items: List[Tuple[str, Image.Image, Optional[Image.Image]]],
    selected_models: List[dict],
) -> None:
    with st.container(key="band_cyan"):
        render_band_header("4. PERBANDINGAN VISUAL & ZOOM PATCH", "VISUAL COMPARISON")

        eval_state = st.session_state.get("eval_state")
        if not eval_state:
            st.info("Belum ada hasil inferensi di sesi ini. Klik tombol di bawah untuk langsung memproses perbandingan.")
            if st.button("▶ JALANKAN PERBANDINGAN SEKARANG", type="primary", key="btn_quick_eval_cmp"):
                execute_restoration_batch(dataset_items, selected_models)
                st.rerun()
            return

        filenames = [name for name, _, _ in eval_state["dataset_items"]]
        ctrl1, ctrl2, ctrl3 = st.columns([1.8, 1.6, 1.4])
        with ctrl1:
            active_file = st.selectbox("Pilih File Citra", filenames, index=0, key="cmp_file_select")
        with ctrl2:
            view_mode = st.radio(
                "Mode Tampilan",
                ["Side-by-Side", "Zoomed Patch (Detail)"],
                horizontal=True,
                key="cmp_view_mode",
            )
        with ctrl3:
            patch_size = st.slider("Ukuran Patch Zoom (px)", 48, 160, 96, step=16, key="cmp_patch_size")

        item_idx = filenames.index(active_file)
        _, pil_low, pil_gt = eval_state["dataset_items"][item_idx]
        img_res = eval_state["per_image_results"][active_file]
        sel_specs = eval_state["selected_models"]

        w, h = pil_low.size
        roi_x = (w - patch_size) // 2
        roi_y = (h - patch_size) // 2
        if view_mode == "Zoomed Patch (Detail)":
            r1, r2 = st.columns(2)
            with r1:
                roi_x = st.slider("Posisi X Kotak Zoom", 0, max(0, w - patch_size), roi_x, key="cmp_roi_x")
            with r2:
                roi_y = st.slider("Posisi Y Kotak Zoom", 0, max(0, h - patch_size), roi_y, key="cmp_roi_y")

        psnr_candidates = {
            k: v["psnr"] for k, v in img_res.items() if k != "__raw__" and v.get("psnr") is not None
        }
        best_img_psnr_key = max(psnr_candidates, key=psnr_candidates.get) if psnr_candidates else None
        fastest_img_key = min(
            (k for k in img_res if k != "__raw__"),
            key=lambda k: img_res[k]["latency_ms"],
        )

        cols = st.columns(1 + len(sel_specs) + (1 if pil_gt is not None else 0))

        with cols[0]:
            raw_meta = img_res.get("__raw__", {})
            raw_sub = (
                f"PSNR: {raw_meta['psnr']:.2f} dB | SSIM: {raw_meta['ssim']:.3f}"
                if "psnr" in raw_meta
                else "Citra Masukan"
            )
            st.html(
                '<div style="background:#FFFDF5;border:2.5px solid #111827;border-radius:8px;padding:6px 10px;display:flex;justify-content:space-between;align-items:center;font-size:0.8rem;font-weight:800;margin-bottom:4px;">'
                '<span>Low-Light Input</span><span style="background:#E2E8F0;border:1.5px solid #111827;border-radius:6px;padding:1px 6px;font-size:0.68rem;">INPUT</span></div>'
            )
            if view_mode == "Side-by-Side":
                st.image(pil_low, caption=raw_sub, width="stretch")
            else:
                boxed, crop = draw_roi_and_crop(pil_low, roi_x, roi_y, patch_size)
                st.image(boxed, caption=raw_sub, width="stretch")
                st.image(crop, caption="Zoomed Patch (Input)", width="stretch")

        for idx_m, spec in enumerate(sel_specs, start=1):
            m_data = img_res[spec["key"]]
            if spec["key"] == best_img_psnr_key:
                badge = '<span style="background:#74C686;border:1.5px solid #111827;border-radius:6px;padding:1px 6px;font-size:0.68rem;">TERBAIK</span>'
            elif spec["key"] == fastest_img_key:
                badge = '<span style="background:#FFD800;border:1.5px solid #111827;border-radius:6px;padding:1px 6px;font-size:0.68rem;">TERCEPAT</span>'
            else:
                badge = '<span style="background:#FF9EBB;border:1.5px solid #111827;border-radius:6px;padding:1px 6px;font-size:0.68rem;">MODEL</span>'

            sub_parts = [f"{m_data['latency_ms']:.1f} ms"]
            if m_data["psnr"] is not None:
                sub_parts.append(f"PSNR: {m_data['psnr']:.2f} dB")
            if m_data["ssim"] is not None:
                sub_parts.append(f"SSIM: {m_data['ssim']:.3f}")

            with cols[idx_m]:
                st.html(
                    f'<div style="background:#FFFDF5;border:2.5px solid #111827;border-radius:8px;padding:6px 10px;display:flex;justify-content:space-between;align-items:center;font-size:0.8rem;font-weight:800;margin-bottom:4px;">'
                    f'<span>{spec["title"]}</span>{badge}</div>'
                )
                if view_mode == "Side-by-Side":
                    st.image(m_data["image"], caption=" | ".join(sub_parts), width="stretch")
                else:
                    boxed, crop = draw_roi_and_crop(m_data["image"], roi_x, roi_y, patch_size)
                    st.image(boxed, caption=" | ".join(sub_parts), width="stretch")
                    st.image(crop, caption=f"Zoom ({spec['title']})", width="stretch")

        if pil_gt is not None:
            with cols[-1]:
                st.html(
                    '<div style="background:#FFFDF5;border:2.5px solid #111827;border-radius:8px;padding:6px 10px;display:flex;justify-content:space-between;align-items:center;font-size:0.8rem;font-weight:800;margin-bottom:4px;">'
                    '<span>Normal-Light GT</span><span style="background:#FFD800;border:1.5px solid #111827;border-radius:6px;padding:1px 6px;font-size:0.68rem;">ACUAN</span></div>'
                )
                if view_mode == "Side-by-Side":
                    st.image(pil_gt, caption="Ground Truth Reference", width="stretch")
                else:
                    boxed, crop = draw_roi_and_crop(pil_gt, roi_x, roi_y, patch_size)
                    st.image(boxed, caption="Ground Truth Reference", width="stretch")
                    st.image(crop, caption="Zoomed Patch (GT)", width="stretch")


def _fig_to_pil(fig: plt.Figure) -> Image.Image:
    """Render a Matplotlib figure cleanly to an in-memory PIL image."""
    buf = BytesIO()
    fig.savefig(buf, format="png", dpi=160, bbox_inches="tight", pad_inches=0.22)
    plt.close(fig)
    buf.seek(0)
    return Image.open(buf).convert("RGB")


def render_benchmark_charts(df_show: pd.DataFrame) -> Tuple[Image.Image, Image.Image]:
    """Create crisp non-zoomable PSNR and SSIM bar charts with clear bounds and value labels."""
    labels = (
        df_show["Eksperimen"].tolist()
        if "Eksperimen" in df_show.columns
        else df_show["Model"].tolist()
    )
    psnrs = df_show["Mean PSNR (dB)"].astype(float).tolist()
    ssims = df_show["Mean SSIM"].astype(float).tolist()
    palette = ["#2B6BF3", "#00A878", "#FF4D8D", "#F59E0B", "#8B5CF6", "#0EA5E9", "#EF4444", "#10B981"]
    bar_colors = [palette[i % len(palette)] for i in range(len(labels))]

    # Chart 1: PSNR (dB)
    fig1, ax1 = plt.subplots(figsize=(6.4, 4.2), facecolor="#FFFDF5")
    ax1.set_facecolor("#FFFDF5")
    bars1 = ax1.bar(labels, psnrs, color=bar_colors, edgecolor="#111827", linewidth=1.8, width=0.52, zorder=3)
    y_max_psnr = max(max(psnrs) * 1.20, 20.0)
    ax1.set_ylim(0, y_max_psnr)
    ax1.axhline(7.773, color="#64748B", linestyle="--", linewidth=1.3, label="Input Mentah (7.77 dB)", zorder=2)
    ax1.axhline(14.861, color="#DC2626", linestyle=":", linewidth=1.5, label="Zero-DCE (14.86 dB)", zorder=2)
    ax1.axhline(17.648, color="#D97706", linestyle="-.", linewidth=1.4, label="KinD (17.65 dB)", zorder=2)
    for bar, val in zip(bars1, psnrs):
        ax1.text(
            bar.get_x() + bar.get_width() / 2.0,
            val + y_max_psnr * 0.02,
            f"{val:.2f}",
            ha="center",
            va="bottom",
            fontsize=8.5,
            fontweight="bold",
            color="#111827",
        )
    ax1.set_title("Perbandingan Mean PSNR (dB) — Lebih Tinggi Lebih Baik", fontsize=10.5, fontweight="bold", pad=10, color="#111827")
    ax1.set_ylabel("PSNR (dB)", fontsize=9.5, fontweight="bold", color="#111827")
    ax1.tick_params(axis="x", labelsize=8, rotation=25 if len(labels) > 3 else 0)
    ax1.grid(axis="y", alpha=0.3, zorder=1)
    ax1.legend(loc="upper right", fontsize=7.5, framealpha=0.92)
    for spine in ("top", "right"):
        ax1.spines[spine].set_visible(False)

    # Chart 2: SSIM (0 - 1)
    fig2, ax2 = plt.subplots(figsize=(6.4, 4.2), facecolor="#FFFDF5")
    ax2.set_facecolor("#FFFDF5")
    bars2 = ax2.bar(labels, ssims, color=bar_colors, edgecolor="#111827", linewidth=1.8, width=0.52, zorder=3)
    ax2.set_ylim(0.0, 0.95)
    ax2.axhline(0.181, color="#64748B", linestyle="--", linewidth=1.3, label="Input Mentah (0.181)", zorder=2)
    ax2.axhline(0.589, color="#DC2626", linestyle=":", linewidth=1.5, label="Zero-DCE (0.589)", zorder=2)
    ax2.axhline(0.779, color="#D97706", linestyle="-.", linewidth=1.4, label="KinD (0.779)", zorder=2)
    for bar, val in zip(bars2, ssims):
        ax2.text(
            bar.get_x() + bar.get_width() / 2.0,
            val + 0.018,
            f"{val:.3f}",
            ha="center",
            va="bottom",
            fontsize=8.5,
            fontweight="bold",
            color="#111827",
        )
    ax2.set_title("Perbandingan Mean SSIM (0–1) — Mendekati 1 Lebih Baik", fontsize=10.5, fontweight="bold", pad=10, color="#111827")
    ax2.set_ylabel("SSIM", fontsize=9.5, fontweight="bold", color="#111827")
    ax2.tick_params(axis="x", labelsize=8, rotation=25 if len(labels) > 3 else 0)
    ax2.grid(axis="y", alpha=0.3, zorder=1)
    ax2.legend(loc="upper right", fontsize=7.5, framealpha=0.92)
    for spine in ("top", "right"):
        ax2.spines[spine].set_visible(False)

    return _fig_to_pil(fig1), _fig_to_pil(fig2)


def render_combined_loss_curve(specs: List[dict]) -> Optional[Image.Image]:
    """Plot combined epoch-by-epoch training loss across all selected models."""
    fig, ax = plt.subplots(figsize=(10.5, 3.8), facecolor="#FFFDF5")
    ax.set_facecolor("#FFFDF5")
    plotted = 0
    max_epoch = 1
    palette = ["#2B6BF3", "#00A878", "#FF4D8D", "#F59E0B", "#8B5CF6", "#0EA5E9"]

    for i, spec in enumerate(specs):
        hist_path = resolve_app_path("results") / spec["key"] / "history.csv"
        if not hist_path.is_file():
            continue
        df_h = pd.read_csv(hist_path)
        if df_h.empty:
            continue
        epochs = df_h["epoch"].astype(int).tolist()
        losses = df_h["train_loss"].astype(float).tolist()
        max_epoch = max(max_epoch, max(epochs))
        color = spec.get("accent") or palette[i % len(palette)]
        ax.plot(epochs, losses, marker="o", linewidth=2.2, markersize=6, color=color, label=f"{spec['title']} ({spec['key']})")
        for ep, ls in zip(epochs, losses):
            if len(epochs) <= 10 or ep in (epochs[0], epochs[-1]):
                ax.annotate(f"{ls:.3f}", (ep, ls), textcoords="offset points", xytext=(0, 6), ha="center", fontsize=7.5, fontweight="bold")
        plotted += 1

    if plotted == 0:
        plt.close(fig)
        return None

    ax.set_title("Perbandingan Penurunan Training Loss per Epoch Antar-Model", fontsize=11, fontweight="bold", pad=10, color="#111827")
    ax.set_xlabel("Epoch", fontsize=9.5, fontweight="bold")
    ax.set_ylabel("Training Loss", fontsize=9.5, fontweight="bold")
    if max_epoch <= 15:
        ax.set_xticks(list(range(1, max_epoch + 1)))
    ax.grid(True, alpha=0.35)
    ax.legend(loc="best", fontsize=8.5, framealpha=0.95)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    return _fig_to_pil(fig)


def render_detailed_model_curve(hist_df: pd.DataFrame, title: str) -> Image.Image:
    """Plot detailed 3-panel (Train Loss, Learning Rate, Val PSNR & SSIM) epoch curves."""
    epochs = hist_df["epoch"].astype(int).tolist()
    losses = hist_df["train_loss"].astype(float).tolist()
    lrs = hist_df["lr"].astype(float).tolist()

    fig, axes = plt.subplots(1, 3, figsize=(13.2, 3.8), facecolor="#FFFDF5")
    for ax in axes:
        ax.set_facecolor("#FFFDF5")
        ax.grid(True, alpha=0.32)
        for spine in ("top", "right"):
            ax.spines[spine].set_visible(False)
        if len(epochs) <= 15:
            ax.set_xticks(epochs)
        ax.set_xlabel("Epoch", fontsize=9, fontweight="bold")

    # 1. Train Loss
    axes[0].plot(epochs, losses, color="#2B6BF3", marker="o", linewidth=2.2, markersize=6)
    for ep, ls in zip(epochs, losses):
        if len(epochs) <= 10 or ep in (epochs[0], epochs[-1]):
            axes[0].annotate(f"{ls:.4f}", (ep, ls), textcoords="offset points", xytext=(0, 7), ha="center", fontsize=7.5, fontweight="bold")
    axes[0].set_title("1) Training Loss per Epoch", fontsize=10, fontweight="bold")
    axes[0].set_ylabel("Loss", fontsize=9, fontweight="bold")

    # 2. Learning Rate
    axes[1].plot(epochs, [v * 1e4 for v in lrs], color="#8B5CF6", marker="s", linewidth=2.2, markersize=5)
    for ep, lr_v in zip(epochs, lrs):
        if len(epochs) <= 10 or ep in (epochs[0], epochs[-1]):
            axes[1].annotate(f"{lr_v:.1e}", (ep, lr_v * 1e4), textcoords="offset points", xytext=(0, 7), ha="center", fontsize=7, fontweight="bold")
    axes[1].set_title("2) Learning Rate (×1e-4)", fontsize=10, fontweight="bold")
    axes[1].set_ylabel("LR (×10⁻⁴)", fontsize=9, fontweight="bold")

    # 3. Validation PSNR & SSIM
    df_val = hist_df.dropna(subset=["val_psnr"])
    if not df_val.empty:
        v_ep = df_val["epoch"].astype(int).tolist()
        v_psnr = df_val["val_psnr"].astype(float).tolist()
        v_ssim = df_val["val_ssim"].astype(float).tolist()

        ax_ssim = axes[2].twinx()
        l1 = axes[2].plot(v_ep, v_psnr, color="#00A878", marker="o", linewidth=2.2, markersize=7, label="Val PSNR (dB)")
        l2 = ax_ssim.plot(v_ep, v_ssim, color="#FF4D8D", marker="^", linestyle="--", linewidth=2.0, markersize=7, label="Val SSIM")
        for ep, p, s in zip(v_ep, v_psnr, v_ssim):
            axes[2].annotate(f"{p:.2f} dB / {s:.3f}", (ep, p), textcoords="offset points", xytext=(0, 8), ha="center", fontsize=7.5, fontweight="bold", color="#065F46")
        axes[2].set_ylim(max(0, min(v_psnr) - 2.0), max(v_psnr) + 2.5)
        ax_ssim.set_ylim(0.0, 1.0)
        axes[2].set_ylabel("PSNR (dB)", fontsize=9, fontweight="bold", color="#00A878")
        ax_ssim.set_ylabel("SSIM", fontsize=9, fontweight="bold", color="#FF4D8D")
        lines = l1 + l2
        axes[2].legend(lines, [ln.get_label() for ln in lines], loc="lower right", fontsize=7.5)
    axes[2].set_title("3) Validasi PSNR & SSIM", fontsize=10, fontweight="bold")

    fig.suptitle(f"Detail Progres Pelatihan — {title}", fontsize=11.5, fontweight="bold", y=1.02, color="#111827")
    return _fig_to_pil(fig)


def render_benchmark_section(selected_models: List[dict]) -> None:
    with st.container(key="band_yellow_bench"):
        render_band_header("5. TABEL BENCHMARK & KURVA PELATIHAN", "QUANTITATIVE ANALYSIS")

        eval_state = st.session_state.get("eval_state")
        csv_fallback = resolve_app_path("results/eval15_comparison/comparison_summary.csv")

        tab_summary, tab_per_image, tab_curves = st.tabs(
            ["📊 Tabel & Grafik Perbandingan", "🖼️ Detail Skor Per-Citra", "📈 Kurva Pelatihan (Per Epoch)"]
        )

        with tab_summary:
            c_tbl, c_ref = st.columns([1.6, 1.0])
            df_show = None
            with c_tbl:
                st.markdown("**Perbandingan Kuantitatif Model Internal**")
                if eval_state:
                    df_show = pd.DataFrame(eval_state["model_aggregates"])
                    if eval_state["raw_psnr"] is not None:
                        st.caption(
                            f"Input Mentah -> PSNR: {eval_state['raw_psnr']} dB | SSIM: {eval_state['raw_ssim']}"
                        )
                    st.dataframe(df_show, width="stretch", hide_index=True)
                elif csv_fallback.exists():
                    df_csv = pd.read_csv(csv_fallback)
                    df_show = df_csv.rename(
                        columns={
                            "experiment": "Eksperimen",
                            "model": "Model",
                            "loss": "Loss",
                            "params": "Parameter",
                            "mean_psnr": "Mean PSNR (dB)",
                            "mean_ssim": "Mean SSIM",
                            "mean_latency_ms": "Mean Latensi (ms)",
                        }
                    )
                    st.caption("Menampilkan hasil evaluasi tersimpan dari results/eval15_comparison/comparison_summary.csv")
                    st.dataframe(df_show, width="stretch", hide_index=True)
                else:
                    st.info("Jalankan proses restorasi terlebih dahulu untuk melihat tabel hasil.")

            with c_ref:
                st.markdown("**Tolok Ukur Literatur (LOL-test)**")
                st.dataframe(pd.DataFrame(LITERATURE_BENCHMARKS), width="stretch", hide_index=True)

            if df_show is not None and df_show["Mean PSNR (dB)"].notna().any():
                st.html("<div style='height:8px;'></div>")
                psnr_img, ssim_img = render_benchmark_charts(df_show)
                ch1, ch2 = st.columns(2)
                with ch1:
                    st.html(
                        '<div style="background:#FFFDF5;border:2.5px solid #111827;border-radius:10px;padding:10px 12px;margin-bottom:6px;box-shadow:3px 3px 0 #111827;">'
                        '<div style="font-weight:800;font-size:0.9rem;color:#2B6BF3;">📊 Grafik 1: Mean PSNR (dB)</div>'
                        '<div style="font-size:0.78rem;color:#334155;">Mengukur rasio sinyal terhadap noise &amp; ketepatan intensitas piksel terhadap Ground Truth. <b>Semakin tinggi nilai dB, semakin bersih hasilnya.</b></div>'
                        '</div>'
                    )
                    st.image(psnr_img, width="stretch")
                with ch2:
                    st.html(
                        '<div style="background:#FFFDF5;border:2.5px solid #111827;border-radius:10px;padding:10px 12px;margin-bottom:6px;box-shadow:3px 3px 0 #111827;">'
                        '<div style="font-weight:800;font-size:0.9rem;color:#00A878;">📊 Grafik 2: Mean SSIM (0–1)</div>'
                        '<div style="font-size:0.78rem;color:#334155;">Mengukur kemiripan struktur tepi, kontras lokal, dan warna perseptual. <b>Semakin mendekati 1,00, semakin utuh detail objeknya.</b></div>'
                        '</div>'
                    )
                    st.image(ssim_img, width="stretch")

        with tab_per_image:
            if eval_state:
                filenames = [name for name, _, _ in eval_state["dataset_items"]]
                sel_specs = eval_state["selected_models"]
                rows = []
                for fname in filenames:
                    row = {"File": fname}
                    raw_m = eval_state["per_image_results"][fname].get("__raw__", {})
                    if "psnr" in raw_m:
                        row["Input PSNR"] = round(raw_m["psnr"], 3)
                    for spec in sel_specs:
                        md = eval_state["per_image_results"][fname][spec["key"]]
                        if md["psnr"] is not None:
                            row[f"{spec['key']} PSNR"] = round(md["psnr"], 3)
                            row[f"{spec['key']} SSIM"] = round(md["ssim"], 4)
                        row[f"{spec['key']} (ms)"] = round(md["latency_ms"], 1)
                    rows.append(row)
                st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)
            else:
                st.info("Klik '▶ MULAI RESTORASI' untuk melihat skor detail tiap citra.")

        with tab_curves:
            specs_for_curves = selected_models if selected_models else MODEL_CATALOG
            st.html(
                '<div style="background:#FFFDF5;border:2.5px solid #111827;border-radius:10px;padding:10px 14px;margin-bottom:10px;box-shadow:3px 3px 0 #111827;">'
                '<b>📈 Penjelasan Kurva Pelatihan Per-Epoch:</b> Grafik ini membaca langsung log pelatihan <code>history.csv</code> untuk memperlihatkan '
                'penurunan <b>Training Loss</b>, jadwal penurunan <b>Learning Rate (Cosine Annealing)</b>, dan skor <b>Validation PSNR / SSIM</b> tiap epoch.'
                '</div>'
            )

            combined_img = render_combined_loss_curve(specs_for_curves)
            if combined_img is not None:
                st.image(combined_img, width="stretch")

            available_curve_specs = [
                s for s in specs_for_curves if (resolve_app_path("results") / s["key"] / "history.csv").is_file()
            ]
            if available_curve_specs:
                curve_choice = st.selectbox(
                    "Pilih Eksperimen untuk Detail Log & Grafik Per-Epoch",
                    [f"{s['title']} ({s['key']})" for s in available_curve_specs],
                    key="curve_detail_select",
                )
                chosen_spec = available_curve_specs[
                    [f"{s['title']} ({s['key']})" for s in available_curve_specs].index(curve_choice)
                ]
                df_hist = pd.read_csv(resolve_app_path("results") / chosen_spec["key"] / "history.csv")
                detail_img = render_detailed_model_curve(df_hist, f"{chosen_spec['title']} ({chosen_spec['key']})")
                st.image(detail_img, width="stretch")

                st.markdown("**Tabel Log Angka Detail Per-Epoch**")
                df_display = df_hist.rename(
                    columns={
                        "epoch": "Epoch",
                        "lr": "Learning Rate",
                        "train_loss": "Training Loss",
                        "val_psnr": "Val PSNR (dB)",
                        "val_ssim": "Val SSIM",
                    }
                )
                st.dataframe(df_display, width="stretch", hide_index=True)
                if len(df_hist) <= 3:
                    st.caption(
                        "Catatan: Sesi pelatihan lokal di CPU baru menjalankan 1–3 epoch sebagai verifikasi sistem. Untuk kurva 60–150 epoch penuh, gunakan GPU Colab via `LowLight_Restoration_LOL_Colab.ipynb`."
                    )
            else:
                st.info("Belum ada log `history.csv` untuk model yang dipilih.")


def main() -> None:
    inject_pop_art_css()
    render_hero()

    if "active_page" not in st.session_state:
        st.session_state["active_page"] = "beranda"

    with st.container(key="nav_bar"):
        nav_cols = st.columns(len(NAV_PAGES))
        for col, (page_id, page_label) in zip(nav_cols, NAV_PAGES):
            with col:
                btn_type = "primary" if st.session_state["active_page"] == page_id else "secondary"
                if st.button(page_label, key=f"nav_{page_id}", type=btn_type, width="stretch"):
                    st.session_state["active_page"] = page_id
                    st.rerun()

    active = st.session_state["active_page"]

    if "dataset_items" not in st.session_state:
        st.session_state["dataset_items"] = load_default_lol_items("data/LOL/eval15/low")

    if active == "beranda":
        dataset_items = render_data_section(show_preview=False)
        selected_models = render_model_section(show_details=False)
        render_run_section(dataset_items, selected_models)
        if st.session_state.get("eval_state"):
            render_comparison_section(dataset_items, selected_models)
            render_benchmark_section(selected_models)

    elif active == "data":
        render_data_section(show_preview=True)

    elif active == "model":
        render_model_section(show_details=True)

    elif active == "run":
        dataset_items = st.session_state.get("dataset_items", [])
        selected_models = get_selected_models_from_state()
        render_run_section(dataset_items, selected_models)

    elif active == "compare":
        dataset_items = st.session_state.get("dataset_items", [])
        selected_models = get_selected_models_from_state()
        render_comparison_section(dataset_items, selected_models)

    elif active == "benchmark":
        selected_models = get_selected_models_from_state()
        render_benchmark_section(selected_models)


if __name__ == "__main__":
    main()
