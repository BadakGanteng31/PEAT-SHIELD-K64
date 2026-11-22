# risk_scores.csv — catatan

Dibuat oleh `src/risk_scores.py` (D7) dari model beku (`models/selected_model.joblib`, `outputs/validation_run.json`).
Berkas CSV-nya (`outputs/risk_scores.csv`) tidak dilacak git (ada di `.gitignore`); catatan ini dilacak.

## Peringatan
- **`risk_score` adalah skor risiko, bukan probabilitas.** Nilainya `predict_proba[:, 1]` dari model terpilih
  dan belum dikalibrasi. Jangan membacanya sebagai "peluang X persen".
- Label hotspot VIIRS bukan kebakaran pasti: label 0 berarti **tidak terdeteksi**, bukan tidak ada api.
- SHAP dan skor menjelaskan perilaku model, bukan sebab-akibat. Tidak ada klaim rupiah, emisi, atau korban.

## Cakupan
- Semua baris tanggal 2024-01-01 .. 2025-12-31 pada `model_table.csv`, termasuk baris yang `target_7d`-nya
  NaN (7 hari terakhir tiap tahun, embargo, dan tanggal berlabel tidak lengkap), supaya tiap tanggal memuat
  seluruh 109 sel.
- val (2024): 39.894 baris, 366 tanggal (2024-01-01..2024-12-31).
- test (2025): 39.785 baris, 365 tanggal (2025-01-01..2025-12-31).
- Baris `target_7d` kosong: val 4.838, test 1.431.

## Kolom
| Kolom | Arti |
|---|---|
| `grid_id` | `riau_{iy:02d}_{ix:02d}` (`src.config.grid_id_for`) |
| `date` | tanggal observasi t, `YYYY-MM-DD` (WIB) |
| `lat_center`, `lon_center` | pusat sel grid 0,25° |
| `risk_score` | skor risiko (bukan probabilitas) untuk hotspot pada t+1..t+7 |
| `split` | `val` untuk tahun 2024, `test` untuk 2025 (menurut tahun kalender; baris embargo 25-31 Desember 2024 ikut `val` tetapi tidak dipakai dalam metrik) |
| `target_7d` | label 0/1; **kosong bila tidak diketahui** (bukan 0) |
| `peringkat` | 1 = skor tertinggi pada tanggal itu; seri diselesaikan deterministik dengan `grid_id` menaik |
| `kategori` | aturan di bawah |

## Aturan kategori (konstanta di `src/risk_scores.py`)
| Kategori | Peringkat |
|---|---|
| `tinggi` | 1 sampai 10 (`RANK_HIGH_MAX`) |
| `sedang` | 11 sampai 30 (`RANK_MEDIUM_MAX`) |
| `rendah` | selebihnya |

Kategori berdasarkan peringkat harian, bukan ambang skor: setiap tanggal selalu punya 10 sel `tinggi`
dan 20 sel `sedang`, berapa pun tinggi skornya. Jumlah baris tinggi / sedang / rendah:
val 3.660 / 7.320 / 28.914; test 3.650 / 7.300 / 28.835.

## Threshold dan peta
- Threshold 0,4221 (dipilih di validasi 2024, dibekukan) **hanya untuk metrik** (recall, precision,
  F2) di `open_test.py`. Jangan dipakai untuk mewarnai atau memotong peta.
- Threshold bergeser antar tahun: persentase baris dengan skor di atas threshold adalah
  30,3% pada val dan 38,1% pada test
  (diukur dari keluaran ini). Karena itu **peta memakai peringkat per tanggal**, bukan ambang skor.

## Konsistensi
Skor baris yang juga ada di `data/processed/val_predictions.csv` dan `test_predictions.csv` dicocokkan dengan hasil
skor ulang (toleransi 1e-9); bila berbeda, program berhenti dengan error dan tidak menulis berkas.
