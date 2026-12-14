# PAPER_TO_CODE: pemetaan paper ke kode

Paper: Hassani et al., arXiv:2104.05704 (CCT). Varian: **CCT-7/3×1**, CIFAR-10.
Semua kode ada di `notebooks/00_baseline.ipynb` (notebook E2–E5 memakai kode yang sama dengan satu nilai konfigurasi diubah; selisih lain dijelaskan di README). Rujukan baris adalah nomor baris di dalam sel kode yang memuat definisi itu; nama kelas/fungsi paling mudah dicari dengan Ctrl+F.

## Arsitektur

| Bagian paper | Kode | Catatan |
|---|---|---|
| §3.4 Convolutional Tokenizer, Pers. (2): `x₀ = MaxPool(ReLU(Conv2d(x)))` | `CCT.tokenizer` (sel model, baris 55–58) | Conv2d 3→256, kernel 3, stride 1, padding 1, tanpa bias; MaxPool 3/2/1. 32×32 menjadi 16×16 = 256 token (`TOKENS = 256`). Hasil di-`flatten` jadi urutan token (baris 80). |
| Positional embedding (dapat dipelajari) | `CCT.positional_embedding` (baris 59, inisialisasi `trunc_normal_` std 0,2 di baris 65, ditambahkan di baris 81) | Konfigurasi `positional_embedding='learnable'`. |
| Transformer encoder, 7 layer, 4 head, MLP ratio 2 | `EncoderBlock` (baris 16–35); konstanta `MODEL_DIM, HEADS, LAYERS = 256, 4, 7` | LayerNorm, `qkv` tanpa bias, `scaled_dot_product_attention` dengan dropout 0,1, MLP `256→512→256` dengan GELU. |
| Stochastic depth (naik linear sampai 0,1) | `StochasticDepth`; `EncoderBlock(0.1 * i / (LAYERS - 1))` (baris 60) | |
| §3.3 Sequence Pooling (SeqPool), Pers. (1): `z = softmax(g(x_L)ᵀ) · x_L` | `SeqPool` (baris 38–47) | `g` = `nn.Linear(256, 1)`. |
| LayerNorm akhir + classifier | `CCT.norm`, `CCT.classifier` (baris 61, 63, 82) | Classifier linear 256→10. |
| Jumlah parameter 3,76 juta | `EXPECTED_PARAMETERS = 3_760_139`; `verify_model` (sel model) | Terverifikasi di notebook sebelum training. |

## Resep pelatihan (dari YAML resmi, bukan dari paper)

| Komponen | Kode | Nilai baseline |
|---|---|---|
| Seluruh hyperparameter | `BASELINE` (sel konfigurasi, baris 62–71), salinan per run di `configs/` | lr 5,5e-4, weight decay 0,06, batch 128, 300 epoch, seed 42 |
| Optimizer AdamW | `make_optimizer` (sel pelatihan, baris 89–95) | Bias dan parameter LayerNorm dikecualikan dari weight decay. |
| Cosine scheduler + warmup | `CosineLRScheduler` (timm) di `run_training` | warmup 10 epoch dari 1e-5, `min_lr` 1e-5 |
| Augmentasi data (RandomResizedCrop, flip, RandAugment) | `make_transforms` (sel data, baris 15–26) | `scale=[0.8,1.0]`, `hflip=0.5`, `rand-m9-mstd0.5-inc1`. `posterize_compatible` menangani kasus Posterize 0-bit (menghasilkan citra hitam) tanpa memanggil fungsi Pillow yang menolaknya. |
| Mixup / CutMix | `Mixup` (timm) di `run_training`; `mixing_enabled` (baris 44–46) | mixup 0,8, cutmix 1,0, switch prob 0,5; dimatikan mulai indeks epoch 175. |
| Label smoothing | `Mixup(label_smoothing=...)` saat Mixup/CutMix aktif; `F.cross_entropy(label_smoothing=...)` saat tidak (`train_epoch`, baris 73) | 0,1 |
| Mixed precision (AMP) | `torch.autocast` + `GradScaler` | aktif |
| Evaluasi top-1/top-5, confusion matrix | `evaluate`, `export_evaluation`, `draw_confusion` | Akurasi diukur di 10.000 citra uji tiap epoch. |

## Hal yang berbeda atau tidak diketahui dari paper

- Paper tidak melaporkan learning rate, weight decay, dan batch size; nilai diambil dari YAML resmi (commit `cd11f09`).
- `best.pth` dipilih dari top-1 tertinggi pada 10.000 citra uji, sehingga tidak ada test set independen (`protocol: cifar10_standard_test_monitored`).
- Seluruh run memakai satu seed (42) dan dilatih di Tesla T4 lewat beberapa sesi Colab yang dilanjutkan dari `last.pth`.
- Angka baseline 96,01% belum didukung folder hasil di repositori ini.
