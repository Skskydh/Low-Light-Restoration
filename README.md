# Restorasi dan Reduksi Noise Citra Low-Light (Dataset LOL)

Implementasi proyek Deep Learning untuk arsitektur **Attention-Guided Residual U-Net** beserta pembanding **DnCNN** dan **U-Net Standar** pada domain RGB menggunakan dataset publik **LOw-Light (LOL)**.

## 1. Instalasi Lingkungan
```bash
pip install -r requirements.txt
```

## 2. Persiapan Dataset LOL
Letakkan pasangan citra LOL (`400 x 600` PNG RGB) ke dalam direktori berikut:
- `data/LOL/our485/low/` dan `data/LOL/our485/high/` (485 pasang latih)
- `data/LOL/eval15/low/` dan `data/LOL/eval15/high/` (15 pasang uji `LOL-test`)

Secara otomatis `datasets/lol_dataset.py` membagi `our485` secara deterministik (`seed=42`) menjadi 90% data latih dan 10% data validasi agar `eval15` tetap murni untuk pengujian akhir.

## 3. Menjalankan Pelatihan (Baseline -> Model Usulan -> Ablasi)
- **Baseline 1 (DnCNN):**
  ```bash
  python train.py --config configs/dncnn_l2.yaml
  python train.py --config configs/dncnn_l1.yaml
  ```
- **Baseline 2 (U-Net Standar):**
  ```bash
  python train.py --config configs/unet_l2.yaml
  python train.py --config configs/unet_l1_ssim.yaml
  ```
- **Model Usulan & Studi Ablasi Loss / Attention:**
  ```bash
  python train.py --config configs/att_res_unet_l2.yaml
  python train.py --config configs/att_res_unet_l1.yaml
  python train.py --config configs/att_res_unet_l1_ssim.yaml
  python train.py --config configs/res_unet_no_att_l1_ssim.yaml
  ```

## 4. Evaluasi Kuantitatif & Kualitatif di `LOL-test`
Evaluasi satu model:
```bash
python evaluate.py --config configs/att_res_unet_l1_ssim.yaml --checkpoint checkpoints/att_res_unet_l1_ssim/best_psnr.pth
```

Bandingkan beberapa model sekaligus (menghasilkan tabel `comparison_summary.csv` dan gambar *zoomed-in patch comparison*):
```bash
python evaluate.py --experiments \
  configs/dncnn_l1.yaml:checkpoints/dncnn_l1/best_psnr.pth \
  configs/unet_l1_ssim.yaml:checkpoints/unet_l1_ssim/best_psnr.pth \
  configs/att_res_unet_l1_ssim.yaml:checkpoints/att_res_unet_l1_ssim/best_psnr.pth
```

## 5. Menjalankan Purwarupa Demo Interaktif
- **Dashboard Perbandingan Streamlit (Disarankan — UI 4-Tahap + Zoomed Patch):**
  ```bash
  streamlit run streamlit_app.py
  ```
- **Alternatif Gradio:**
  ```bash
  python app.py
  ```
