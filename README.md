# Reimplementasi Compact Convolutional Transformer (CCT-7/3×1) pada CIFAR-10

Repositori ini merupakan reimplementasi PyTorch dari paper:

> **Escaping the Big Data Paradigm with Compact Transformers**  
> Ali Hassani, Steven Walton, Nikhil Shah, Abulikemu Abuduweili, Jiachen Li, Humphrey Shi (SHI Lab)  
> arXiv: [2104.05704](https://arxiv.org/abs/2104.05704) | Rujukan Resmi: [SHI-Labs/Compact-Transformers](https://github.com/SHI-Labs/Compact-Transformers)

---

## Ringkasan Target Reproduksi

| Item | Spesifikasi Paper | Implementasi Ini |
|---|---|---|
| Model | `CCT-7/3×1` (7 layer, 4 head, dim 256, MLP ratio 2, 1 conv 3×3) | `src/models/cct.py` (`cct_7_3x1_32`) |
| Dataset | CIFAR-10 (32×32, 10 kelas, 50.000 latih / 10.000 uji) | `torchvision.datasets.CIFAR10` |
| Parameter / MACs | **3.76 M** / **1.19 G** | **3.76 M** (3.760.139) / **~1.19 G** |
| Epoch & Optimizer | 300 epoch *from scratch*, AdamW + Cosine Annealing | `configs/cct_7_3x1_cifar10.yaml` |
| Target Paper (Top-1) | **96.53%** (Tabel 1 & Tabel 2, Learnable PE) | Ambang ≥ 95% target: **≥ 91.70%** |

---

## Struktur Repositori

```text
cct-cifar10/
├── README.md                          # Panduan instalasi, pelatihan, dan evaluasi
├── PAPER_TO_CODE.md                   # Pemetaan persamaan, gambar, dan tabel paper ke kode
├── CONTRIBUTIONS.md                   # Pembagian tugas dan kontribusi tiap anggota
├── requirements.txt                   # Dependensi Python
├── configs/
│   ├── cct_7_3x1_cifar10.yaml         # Konfigurasi utama reproduksi (300 epoch)
│   └── cct_7_3x1_smoke.yaml           # Konfigurasi smoke test cepat (CPU)
├── src/
│   ├── data/
│   │   ├── cifar10.py                 # Loader CIFAR-10 & augmentasi citra
│   │   └── mixup.py                   # Mixup, CutMix, SoftTargetCrossEntropy
│   ├── models/
│   │   ├── tokenizer.py               # Convolutional Tokenizer (Persamaan 2)
│   │   ├── transformer.py             # MHSA, EncoderLayer, DropPath, SeqPool (Persamaan 1)
│   │   └── cct.py                     # Model utuh CCT & factory varian
│   └── utils/
│       ├── seed.py                    # Seed untuk reproduksibilitas
│       ├── scheduler.py               # Warmup + Cosine Annealing & param groups AdamW
│       └── metrics.py                 # Top-1/Top-5, MACs, EMA, evaluasi ambang paper
├── train.py                           # Skrip pelatihan utama
├── evaluate.py                        # Skrip evaluasi checkpoint & confusion matrix
├── notebooks/
│   └── colab_train_cct.ipynb          # Notebook pelatihan GPU di Google Colab / Kaggle
└── tests/
    └── test_model.py                  # Verifikasi otomatis arsitektur, parameter, & MACs
```

---

## 1. Instalasi

Disarankan menggunakan Python 3.10+ dan PyTorch dengan dukungan CUDA (Google Colab, Kaggle, atau GPU lokal):

```bash
pip install -r requirements.txt
```

---

## 2. Verifikasi Arsitektur & Unit Test

Jalankan skrip verifikasi untuk memastikan jumlah parameter (`3.76M`), estimasi MACs (`~1.19G`), dimensi tensor, dan *gradient flow* sesuai spesifikasi paper:

```bash
python tests/test_model.py
```

---

## 3. Uji Coba Cepat (*Smoke Test*)

Untuk memverifikasi seluruh *pipeline* (unduh CIFAR-10, augmentasi, forward/backward, penyimpanan checkpoint, grafik kurva, dan evaluasi) dalam waktu singkat (termasuk di CPU):

```bash
python train.py --config configs/cct_7_3x1_smoke.yaml
python evaluate.py --checkpoint outputs/smoke_test/best.pth
```

---

## 4. Pelatihan Penuh Reproduksi (300 Epoch — GPU)

Jalankan pelatihan penuh di GPU (Colab / Kaggle / GPU lab). Gunakan `notebooks/colab_train_cct.ipynb` jika menjalankan di Google Colab atau Kaggle:

```bash
python train.py --config configs/cct_7_3x1_cifar10.yaml
```

Jika sesi GPU terputus, pelatihan dapat dilanjutkan dari checkpoint terakhir:

```bash
python train.py --config configs/cct_7_3x1_cifar10.yaml --resume outputs/cct_7_3x1_cifar10_repro/last.pth
```

Output yang dihasilkan di `outputs/cct_7_3x1_cifar10_repro/`:
- `best.pth` & `last.pth`: bobot model terbaik dan terakhir.
- `metrics.csv`: riwayat loss, akurasi Top-1/Top-5, dan learning rate per epoch.
- `training_curves.png`: grafik loss & Top-1 accuracy dibandingkan target paper.
- `summary.json`: ringkasan metrik dan status ambang kinerja.

---

## 5. Evaluasi Model Terlatih

```bash
python evaluate.py --checkpoint outputs/cct_7_3x1_cifar10_repro/best.pth
```

Menghasilkan `eval_report.json` (Top-1, Top-5, akurasi per kelas, rasio capaian terhadap target paper 96.53%) serta `confusion_matrix.png`.

---

## 6. Protokol Pembandingan dengan Paper

Agar hasil eksperimen sebanding secara adil dengan paper:
1. Model dilatih **dari awal (*from scratch*)** tanpa bobot *pretrained* dan tanpa data eksternal.
2. Resolusi masukan dipertahankan **32×32** pada **50.000 data latih** dan dievaluasi pada **10.000 data uji** standar CIFAR-10.
3. Metrik pembanding utama adalah **Top-1 Accuracy (%)** sesuai Tabel 1 & Tabel 2 paper.

---

## 7. Ringkasan Hasil Eksperimen

*(Diisi setelah pelatihan penuh 300 epoch dan eksperimen tambahan selesai)*

| Eksperimen | Konfigurasi | Top-1 Acc (%) | Capaian vs Paper (96.53%) | Status Ambang |
|---|---|---:|---:|---|
| Paper Baseline (`CCT-7/3×1`) | 300 epoch, Learnable PE | 96.53% | 100.00% | Referensi |
| Reproduksi Baseline | `configs/cct_7_3x1_cifar10.yaml` | *TBD* | *TBD* | *TBD* |
| Eksperimen Tambahan 1 | *TBD* | *TBD* | *TBD* | *TBD* |
| Eksperimen Tambahan 2 | *TBD* | *TBD* | *TBD* | *TBD* |
