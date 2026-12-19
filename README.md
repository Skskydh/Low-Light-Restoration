# Restorasi dan Reduksi Noise Citra *Low-Light* Dunia Nyata Menggunakan Arsitektur *Attention-Guided Residual U-Net* pada Dataset LOL

[![Live Streamlit App](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://low-light-restoration-wegicxdmvjymxj9hj3rdqp.streamlit.app/)

> 🌐 **Demo Interaktif Online (Dapat Langsung Dibuka):**  
> 👉 **[Buka Low-Light Restoration Factory di Streamlit Cloud](https://low-light-restoration-wegicxdmvjymxj9hj3rdqp.streamlit.app/)**  
> *(Link langsung: `https://low-light-restoration-wegicxdmvjymxj9hj3rdqp.streamlit.app/`)*

---

## Identitas Proyek UAS Deep Learning

- **Mata Kuliah:** Deep Learning (Proyek Akhir / UAS — Tema 2: *Image Denoising for Low-Quality Visual Data*)
- **Program Studi:** Teknik Informatika, Fakultas Sains dan Teknologi, Universitas Islam Negeri Sunan Gunung Djati Bandung (2026)
- **Dosen Pengampu:** Zalid Qomalita Hijriana, M.T.
- **Anggota Kelompok:**
  - Salma Nur Oktavia (`1237050028`)
  - Sarah Nurul Yakin (`1237050014`)
  - Nurul Fitriah Salsabilla (`1237050100`)
  - Nabila Nuril Zahra M Karim (`1237050120`)

---

## 1. Latar Belakang & Alasan Pemilihan Masalah

Ketika mengambil foto di dalam ruangan yang redup atau pada malam hari, sensor kamera hanya menerima jumlah foton yang sangat sedikit sehingga menghasilkan *Signal-to-Noise Ratio* (SNR) yang rendah. Untuk mencegah hasil foto menjadi buram akibat guncangan tangan (*motion blur*), kamera ponsel pintar biasanya menaikkan sensitivitas ISO secara agresif atau memakai waktu bukaan rana yang singkat (*short-exposure*). Kompensasi ini memang membuat objek masih terlihat, tetapi memunculkan *noise* sensor yang berat, penurunan rentang dinamis, hilangnya tekstur halus, serta pergeseran warna.

Dalam mengerjakan proyek UAS ini, kami menyadari dua kekeliruan umum yang sering terjadi pada pendekatan *denoising* maupun pencerahan citra tradisional:
1. **Menganggap *noise* dunia nyata sama seperti *Gaussian noise* sintetis (AWGN):** Pada kondisi gelap dunia nyata, *noise* bersifat bergantung pada sinyal (*signal-dependent*) dan melekat kuat di area bayangan. Akibatnya, jika citra gelap langsung diterangkan menggunakan metode klasik atau jaringan pencerahan sederhana, *noise* yang tadinya tersembunyi di area gelap justru ikut membesar secara drastis bersama naiknya kecerahan.
2. **Ketergantungan pada data mentah sensor (`RAW`):** Beberapa metode terkenal seperti *Learning to See in the Dark (SID)* bekerja langsung pada berkas RAW sensor kamera. Pendekatan tersebut memang bersih, tetapi ukuran berkas RAW sangat besar, terikat pada pola filter sensor spesifik (Bayer/X-Trans), dan memerlukan rasio amplifikasi manual. Dalam penggunaan sehari-hari, gambar yang tersedia di perangkat pengguna hampir selalu berbentuk **RGB**.

Berangkat dari persoalan nyata tersebut, proyek ini berfokus merancang sistem restorasi *end-to-end* langsung pada **domain RGB** yang mampu **menekan *noise* kamera sekaligus memulihkan pencahayaan dan struktur objek secara serempak** menggunakan dataset publik dunia nyata **LOw-Light Paired Dataset (LOL)**.

---

## 2. Alasan Perancangan Arsitektur & Fungsi Loss

Agar evaluasi proyek ini bersifat ilmiah, terukur, dan tidak sekadar mengklaim performa satu model tunggal, kami merancang eksperimen secara bertahap menjadi **tiga tingkatan arsitektur** ditambah **studi ablasi fungsi loss**:

### A. Mengapa Membandingkan Tiga Tingkatan Arsitektur?
1. **Baseline 1 — `DnCNN` (Adaptasi RGB):**  
   *DnCNN* menggunakan susunan konvolusi datar $3 \times 3$ tanpa lapisan *pooling*, dilengkapi `BatchNorm` dan koneksi residual aditif (`output = input + residual`). Model ini kami pilih sebagai tolok ukur paling dasar untuk menguji batas kemampuan arsitektur CNN datar (yang ber-*receptive field* sempit) saat harus memulihkan distribusi pencahayaan global pada citra gelap.
2. **Baseline 2 — `U-Net Standar` (Domain RGB):**  
   Berbeda dari *DnCNN*, *U-Net* memiliki jalur *encoder–decoder* multiskala dan *skip connection* yang memungkinkan jaringan menangkap konteks pencahayaan global di lapisan dalam sambil menjaga detail spasial di lapisan awal. Pada implementasinya, kami menggunakan *bilinear resize-convolution* (`Upsample + Conv 3×3`) alih-alih `ConvTranspose2d` untuk menghindari artefak kotak-kotak (*checkerboard artifacts*), serta tidak menggunakan `BatchNorm` agar statistik kecerahan antar-citra tidak terdistorsi.
3. **Model Usulan — `Attention-Guided Residual U-Net` (`Att-ResUNet`):**  
   Meskipun *U-Net Standar* mampu memulihkan cahaya global, *skip connection* konvensional dapat ikut meneruskan *noise* mentah dari lapisan awal *encoder* ke *decoder*. Oleh karena itu, model usulan kami memperkuat setiap blok konvolusi dengan **Residual Block** (agar aliran gradien lebih stabil) serta menambahkan **Channel Attention** dan **Spatial Attention** ringan di *bottleneck* dan tiap jalur *skip connection*. Mekanisme atensi ini membantu jaringan memberi bobot lebih besar pada fitur tepi/tekstur asli sekaligus meredam kanal yang didominasi *noise* sensor.

### B. Mengapa Memilih Fungsi Loss Gabungan `L1 + SSIM`?
Salah satu keputusan paling krusial dalam restorasi citra adalah pemilihan fungsi *loss*:
- **Kelemahan `L2 (MSE)`:** Fungsi kuadrat `L2` sangat sensitif terhadap *outlier* dan cenderung merata-ratakan intensitas piksel tetangga, sehingga hasil restorasi sering tampak kabur atau kehilangan tekstur halus (*over-smoothing*).
- **Keunggulan `L1 + SSIM`:** Kami menggabungkan galat rekonstruksi `L1` (MAE) yang lebih tegas menjaga ketajaman tepi dengan komponen ketidaksamaan struktural `1 - SSIM`:
  $$\mathcal{L}_{\text{total}} = \lambda_1 \|F(I;\theta) - R\|_1 + \lambda_2 \big(1 - \text{SSIM}(F(I;\theta), R)\big)$$
  Dengan $\lambda_1 = 1,0$ dan $\lambda_2 = 0,5$, jaringan dipaksa untuk tidak hanya mencocokkan intensitas piksel, tetapi juga mempertahankan kontras lokal, struktur objek, dan keakuratan rona warna di area gelap yang baru diterangkan.

---

## 3. Dataset LOL & Strategi Prapemrosesan

Proyek ini menggunakan **LOw-Light Paired Dataset (LOL)** (Wei et al., BMVC 2018) yang berisi **500 pasang citra dunia nyata** berformat **PNG RGB** dengan resolusi seragam **$400 \times 600$ piksel**:
- **Data Latih & Validasi (`our485`, 485 pasang):** Dipecah secara deterministik (`seed = 42`) menjadi **437 pasang untuk *training*** (90%) dan **48 pasang untuk *validation*** (10%) guna memilih bobot terbaik tanpa membocorkan data uji.
- **Data Uji Baku (`eval15` / `LOL-test`, 15 pasang):** Digunakan murni pada tahap pengujian akhir untuk mengukur PSNR, SSIM, dan inspeksi visual *zoomed-in patch*.
- **Strategi Prapemrosesan:**
  - Normalisasi rentang piksel dari `[0, 255]` ke `[0.0, 1.0]` (`float32`).
  - *Random patch cropping* berukuran $128 \times 128$ saat *training* untuk memperbanyak variasi lokal sekaligus menghemat memori GPU.
  - Augmentasi geometris sinkron (flip horizontal, flip vertikal, dan rotasi $90^\circ / 180^\circ / 270^\circ$) pada pasangan `low` dan `high`, tanpa augmentasi warna/kecerahan agar kalibrasi pencahayaan target tidak rusak.
  - *Reflect auto-padding* ke kelipatan 16 ($400 \times 600 \rightarrow 400 \times 608$) saat inferensi resolusi penuh agar *skip connection* U-Net 4-level berjalan mulus, lalu di-*crop* kembali ke $400 \times 600$.

---

## 4. Hasil Evaluasi Eksperimen pada `LOL-test` (`eval15`)

Seluruh model diuji secara seragam pada 15 citra uji baku `LOL-test` (resolusi penuh $400 \times 600$). Untuk demonstrasi lokal dan verifikasi cepat pada CPU tanpa GPU, pelatihan awal dilakukan selama 1–3 epoch dan langsung dibandingkan dengan tolok ukur literatur:

| Eksperimen / Pembanding | Epoch (CPU) | Parameter | Mean PSNR (`LOL-test`) | Mean SSIM (`LOL-test`) | Latensi Rata-rata (CPU) |
| :--- | :---: | ---: | :---: | :---: | :---: |
| **Input Mentah `LOL-test`** | - | - | `7,773 dB` | `0,1910` | - |
| `dncnn_l2` (Baseline 1, L2) | 1 | `558.403` | `14,504 dB` | `0,6395` | `1743,7 ms` |
| `dncnn_l1` (Baseline 1, L1) | 1 | `558.403` | `14,347 dB` | `0,6337` | `1617,3 ms` |
| `unet_l2` (Baseline 2, L2) | 1 | `8.630.563` | `13,838 dB` | `0,6209` | `819,3 ms` |
| `unet_l1_ssim` (Baseline 2, L1+SSIM) | 3 | `8.630.563` | **`17,344 dB`** | **`0,7133`** | **`824,9 ms`** |
| `res_unet_no_att_l1_ssim` (Ablasi Tanpa Attention) | 1 | `8.225.315` | `14,723 dB` | `0,6430` | `1008,0 ms` |
| `att_res_unet_l2` (Ablasi L2) | 1 | `8.313.101` | `13,796 dB` | `0,6217` | `1085,6 ms` |
| `att_res_unet_l1` (Ablasi L1) | 1 | `8.313.101` | `13,855 dB` | `0,6227` | `1070,4 ms` |
| `att_res_unet_l1_ssim` (Model Usulan, L1+SSIM) | 3 | `8.313.101` | `17,256 dB` | `0,7008` | `1063,9 ms` |

**Analisis Singkat Temuan:**
1. **Lompatan Kualitas dari Input Mentah:** Dari skor input mentah `7,773 dB / 0,1910`, bahkan hanya dengan 3 epoch di CPU, `unet_l1_ssim` dan `att_res_unet_l1_ssim` sudah menembus `> 17,2 dB` (melampaui acuan literatur *Zero-DCE* `14,861 dB / 0,589` dan *Retinex-Net* `16,774 dB / 0,462`).
2. **Dampak Fungsi Loss `L1 + SSIM`:** Pada arsitektur yang sama (U-Net maupun Att-ResUNet), optimasi gabungan `L1 + SSIM` memberikan peningkatan PSNR dan SSIM yang sangat signifikan dibandingkan `L2` atau `L1` tunggal.
3. **Konvergensi *Attention* vs *U-Net Standar*:** Pada 3 epoch awal, *U-Net Standar* sedikit lebih cepat hangat (`17,344 dB` vs `17,256 dB`) karena jalur *skip connection*-nya polos tanpa gerbang atensi yang harus dipelajari. Pelatihan jangka panjang (60–150 epoch pada GPU melalui Google Colab) dirancang untuk memaksimalkan konvergensi blok *Residual + Attention* pada `Att-ResUNet`.

---

## 5. Struktur Direktori Proyek

```text
lowlight_restoration/
├── .streamlit/config.toml           # Konfigurasi tema Neo-Brutalist Streamlit
├── configs/                         # File konfigurasi YAML untuk 8 eksperimen & ablasi
├── data/LOL/
│   ├── our485/                      # 485 pasang latih (diunduh via prepare_lol_data.py)
│   └── eval15/                      # 15 pasang uji baku LOL-test (siap pakai)
├── datasets/lol_dataset.py          # PyTorch Dataset, split deterministik, crop & augmentasi
├── models/
│   ├── dncnn.py                     # Baseline 1: DnCNN (adaptasi RGB)
│   ├── unet.py                      # Baseline 2: U-Net Standar (resize-conv)
│   └── att_res_unet.py              # Model Usulan: Attention-Guided Residual U-Net
├── losses/restoration_loss.py       # Loss L2, L1, SSIM, dan Combined (L1 + SSIM)
├── utils/                           # Metrik PSNR/SSIM, seed, dan visualisasi zoomed patch
├── checkpoints/                     # Bobot inferensi ringan siap demo (.pth)
├── results/                         # Log history.csv, kurva epoch, & perbandingan eval15
├── LowLight_Restoration_LOL_Colab.ipynb  # Notebook Google Colab self-contained (GPU T4)
├── prepare_lol_data.py              # Skrip otomatis pengunduh dataset LOL (tanpa zip)
├── train.py                         # Skrip pelatihan terpadu berbasis YAML
├── evaluate.py                      # Skrip evaluasi kuantitatif & kualitatif di LOL-test
├── streamlit_app.py                 # Dashboard interaktif Streamlit (demo & analisis)
└── app.py                           # Alternatif antarmuka demo Gradio
```

---

## 6. Cara Menjalankan Proyek

### A. Langsung Buka Demo Online (Tanpa Instalasi)
Kunjungi tautan Streamlit yang sudah aktif:  
🔗 **https://low-light-restoration-wegicxdmvjymxj9hj3rdqp.streamlit.app/**

### B. Menjalankan di Perangkat Lokal
1. **Instalasi dependensi:**
   ```bash
   pip install -r requirements.txt
   ```
2. **Unduh dataset latih LOL (`our485` + `eval15`) jika ingin melatih ulang:**
   ```bash
   python prepare_lol_data.py
   ```
3. **Jalankan dashboard Streamlit lokal:**
   ```bash
   streamlit run streamlit_app.py
   ```
4. **Jalankan pelatihan dan evaluasi dari terminal:**
   ```bash
   python train.py --config configs/att_res_unet_l1_ssim.yaml
   python evaluate.py --experiments \
     configs/dncnn_l1.yaml:checkpoints/dncnn_l1/best_psnr.pth \
     configs/unet_l1_ssim.yaml:checkpoints/unet_l1_ssim/best_psnr.pth \
     configs/att_res_unet_l1_ssim.yaml:checkpoints/att_res_unet_l1_ssim/best_psnr.pth
   ```

### C. Pelatihan Penuh dengan GPU Gratis di Google Colab
Buka file [`LowLight_Restoration_LOL_Colab.ipynb`](LowLight_Restoration_LOL_Colab.ipynb) di Google Colab, aktifkan **T4 GPU**, lalu jalankan sel secara berurutan untuk pelatihan penuh 60–150 epoch tanpa perlu konfigurasi manual.

---

## Referensi Utama
1. C. Wei, W. Wang, W. Yang, and J. Liu, *"Deep Retinex Decomposition for Low-Light Enhancement,"* BMVC, 2018 (Sumber resmi dataset LOL).
2. K. Zhang, W. Zuo, Y. Chen, D. Meng, and L. Zhang, *"Beyond a Gaussian Denoiser: Residual Learning of Deep CNN for Image Denoising,"* IEEE TIP, 2017 (DnCNN).
3. C. Chen, Q. Chen, J. Xu, and V. Koltun, *"Learning to See in the Dark,"* CVPR, 2018 (U-Net & Loss L1/SSIM).
4. C. Guo et al., *"Zero-Reference Deep Curve Estimation for Low-Light Image Enhancement,"* CVPR, 2020 (Zero-DCE).
5. S. W. Zamir et al., *"Restormer: Efficient Transformer for High-Resolution Image Restoration,"* CVPR, 2022 (Inspirasi atensi kanal ringan).
6. C. Li et al., *"Low-Light Image and Video Enhancement Using Deep Learning: A Survey,"* IEEE TPAMI, 2022 (Tolok ukur `LOL-test`).
7. Z. Tian et al., *"A Survey of Deep Learning-Based Low-Light Image Enhancement,"* Sensors, 2023.
8. Z. Wang, A. C. Bovik, H. R. Sheikh, and E. P. Simoncelli, *"Image Quality Assessment: From Error Visibility to Structural Similarity,"* IEEE TIP, 2004 (SSIM).
