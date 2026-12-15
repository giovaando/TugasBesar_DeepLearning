# Reimplementasi Compact Convolutional Transformer (CCT-7/3×1) pada CIFAR-10

Tugas Besar Pembelajaran Mendalam (IF25-40401), Teknik Informatika, Institut Teknologi Sumatera.
Paper: Hassani et al., [*Escaping the Big Data Paradigm with Compact Transformers*](https://arxiv.org/abs/2104.05704).
Kode resmi penulis (hanya rujukan konfigurasi): [SHI-Labs/Compact-Transformers](https://github.com/SHI-Labs/Compact-Transformers), commit `cd11f09`.
Dataset: [CIFAR-10](https://www.cs.toronto.edu/~kriz/cifar.html) (diunduh otomatis oleh torchvision).

CCT-7/3×1 ditulis ulang di PyTorch (3.760.139 parameter), dilatih dari bobot acak selama 300 epoch, lalu diuji dengan studi sensitivitas satu faktor.

## Hasil (top-1 pada 10.000 citra uji, satu seed)

Angka paper: 96,53%. Ambang nilai penuh (95% dari paper): 91,70%.

| Run | Perubahan dari baseline | Best top-1 (epoch) | Δ vs baseline |
|---|---|---|---|
| Paper | | 96,53 | |
| Baseline | | 96,01 (catatan kelompok; folder hasil menyusul) | |
| E1 | `lr` 5,5e-4 → 1,1e-3 | 95,43 (297) | −0,58 |
| E2 | `randaugment` → None | 94,11 (300) | −1,90 |
| E3 | `scale` [0,8; 1,0] → [0,5; 1,0] | 95,75 (293) | −0,26 |
| E4 | `weight_decay` 0,06 → 0,12 | 95,68 (272) | −0,33 |
| E5 | `smoothing` 0,1 → 0,0 | 96,15 (291) | +0,14 |

Tabel lengkap: `results/hasil_eksperimen.csv`. Kurva: `figures/kurva_akurasi.png`. Laporan IEEE: `report/`. Pemetaan paper ke kode: [`PAPER_TO_CODE.md`](PAPER_TO_CODE.md).

Catatan: satu seed per run, dan `best.pth` dipilih dari top-1 pada test set yang sama (tidak ada test set independen), jadi selisih di bawah sekitar 0,3 poin tidak dapat ditafsirkan.

## Struktur

```
notebooks/   notebook Colab per run (00_baseline.ipynb berisi seluruh kode; E2-E5 memakai kode yang sama dengan satu nilai konfigurasi diubah)
configs/     YAML konfigurasi tiap run (baseline.yaml diturunkan, lihat komentar di dalamnya)
results/     metrics.csv, summary.json, eval_report.json, grafik per run
figures/     gambar untuk laporan
report/      laporan IEEE (docx dan pdf)
paper/       tautan paper
```

## Cara menjalankan ulang

1. Buka `notebooks/00_baseline.ipynb` di Google Colab dengan GPU (kami memakai Tesla T4).
2. Jalankan sel 1–2. Pada sel 2 pilih `MODE = 'smoke'` untuk uji cepat, atau `'baseline'` untuk 300 epoch (sekitar 5,3–5,9 jam di T4). Notebook menyimpan keluaran ke Google Drive dan dapat dilanjutkan dari `last.pth` bila sesi terputus.
3. Untuk eksperimen E2–E5, buka notebook yang sesuai. Nilai yang diubah ada di sel konfigurasi (E2: `'randaugment': None` pada `CONFIG`; E3: `scale` di `EXPERIMENT`; E4: `weight_decay`; E5: `smoothing`). Selisih lain terhadap baseline: E2 menambahkan `color_jitter=None` pada `create_transform` (timm menambah ColorJitter 0,4 bila `auto_augment=None`); notebook E3 tidak memiliki mode `smoke`, memakai nama `EXPERIMENT` sebagai ganti `BASELINE`, dan nama folder keluaran (`RUN_NAME`) tiap notebook berbeda.

Dependensi: `requirements.txt`.

## Bobot model

`best.pth` dan `last.pth` tidak disimpan di Git (`last.pth` sekitar 60 MB, `best.pth` sekitar 15 MB). Tautan unduhan: **https://drive.google.com/drive/folders/1OBsGgRBckd5eG341uohFGJne3H2ppM0V?usp=drive_link**.
