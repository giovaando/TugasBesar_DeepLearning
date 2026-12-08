# Kontribusi Anggota Kelompok (`CONTRIBUTIONS.md`)

> Sesuai spesifikasi Tugas Besar Deep Learning, dokumen ini mencatat pembagian tugas dan kontribusi aktual setiap anggota kelompok (3–5 mahasiswa). Setiap anggota tetap wajib memahami seluruh bagian kode untuk sesi tanya jawab presentasi.

## Daftar Anggota Kelompok

| No | Nama Lengkap | NIM | GitHub Handle | Peran Utama |
|---:|---|---|---|---|
| 1 | *(Isi Nama Anggota 1)* | *(NIM)* | `@username1` | Pipeline Data, Augmentasi (AutoAugment/Mixup/CutMix), & Pra-pemrosesan |
| 2 | *(Isi Nama Anggota 2)* | *(NIM)* | `@username2` | Arsitektur Model (`ConvTokenizer`, `Transformer`, `SeqPool`) & `PAPER_TO_CODE.md` |
| 3 | *(Isi Nama Anggota 3)* | *(NIM)* | `@username3` | Training Loop, Scheduler, Pelatihan GPU 300 Epoch, & Eksperimen Tambahan |
| 4 | *(Opsional — Anggota 4)* | *(NIM)* | `@username4` | Evaluasi, Analisis Confusion Matrix, Laporan IEEE & Video YouTube |
| 5 | *(Opsional — Anggota 5)* | *(NIM)* | `@username5` | Eksperimen Tambahan, Dokumentasi `README.md`, & Slide Presentasi |

---

## Matriks Kontribusi per Tahap

| Tahap / Luaran | Anggota 1 | Anggota 2 | Anggota 3 | Anggota 4 | Anggota 5 |
|---|---|---|---|---|---|
| Pemahaman Paper & Kurasi | [x] | [x] | [x] | [ ] | [ ] |
| Pipeline Data & Augmentasi (`src/data/`) | [ ] | [ ] | [ ] | [ ] | [ ] |
| Implementasi Model CCT (`src/models/`) | [ ] | [ ] | [ ] | [ ] | [ ] |
| Training & Evaluasi (`train.py`, `evaluate.py`) | [ ] | [ ] | [ ] | [ ] | [ ] |
| Eksperimen Tambahan (1–3 variasi) | [ ] | [ ] | [ ] | [ ] | [ ] |
| Dokumentasi (`PAPER_TO_CODE.md`, `README.md`) | [ ] | [ ] | [ ] | [ ] | [ ] |
| Laporan IEEE (4–6 halaman) | [ ] | [ ] | [ ] | [ ] | [ ] |
| Video Penjelasan YouTube (maks. 15 menit) | [ ] | [ ] | [ ] | [ ] | [ ] |
| Presentasi & Tanya Jawab | [ ] | [ ] | [ ] | [ ] | [ ] |

---

## Log Progres Mingguan

- **Coaching Clinic 1 (Rabu, 2 Des 2026)**: Pemilihan paper *Compact Transformers* (`CCT-7/3×1` pada CIFAR-10), verifikasi dataset & kode rujukan.
- **Persetujuan Paper (≤ Jumat, 4 Des 2026)**: Paper disetujui dosen.
- **Coaching Clinic 2 (Rabu, 9 Des 2026)**: Pipeline data, model `CCT-7/3×1` (3.76M parameter, 1.19G MACs), `PAPER_TO_CODE.md`, dan uji coba pelatihan awal selesai.
- **Pengumpulan Akhir (Senin, 14 Des 2026)**: *Target tag `v1.0`, laporan PDF IEEE, slide, dan link YouTube.*
