# PEAT-SHIELD K64 — konteks proyek untuk Claude Code

## Tujuan
Memprediksi risiko terdeteksinya hotspot VIIRS pada grid 0,25° di lahan gambut Riau dalam 7 hari
ke depan (`target_7d` = 1 bila ada hotspot pada t+1…t+7). Keluaran: skor risiko per grid-hari, peta
prioritas patroli, penjelasan SHAP. Hotspot ≠ kebakaran pasti; label 0 = "tidak terdeteksi",
bukan "tidak ada api".

## Aturan proyek (tidak boleh dilanggar)
1. **Split waktu:** train 2019–2023, validasi 2024, test 2025, dengan **embargo 7 hari** di tiap
   batas split (label memakai t+1…t+7, jadi baris di 7 hari terakhir sebelum batas dibuang).
2. **Test 2025 dibuka sekali saja.** Model dan threshold dipilih hanya dari validasi 2024. Jangan
   menjalankan ulang test untuk memperbaiki skor.
3. **NaN bukan 0.** Jangan `fillna(0)` pada cuaca; hujan NaN bukan hari kering.
4. **Skor risiko bukan probabilitas.** Tulis "skor risiko", kecuali sudah dikalibrasi dan diukur.
5. **Tanpa klaim** rupiah, emisi (CO2/PM2.5), atau korban. Tidak ada angka yang belum diukur.
6. Fitur di hari t hanya memakai data ≤ t (tanpa kebocoran masa depan).
7. Hari tanpa hotspot tetap masuk dataset sebagai 0 (jangan hanya memakai baris hotspot).
8. Cuaca diambil per pusat grid, bukan satu titik untuk seluruh Riau.

## Peran dan kepemilikan file
| Orang | Peran | Memiliki |
|---|---|---|
| Nizham | Data mentah dan audit | `data/raw/`, `firms_grid_daily.csv`, `weather_grid_daily.csv`, `audit_data.md` |
| Yosafat | Geospasial, panel, dataset, peta | polygon/grid, `panel.csv`, `dataset/`, peta |
| Deftrian | Fitur, model, SHAP, notebook | `model_table.csv`, `risk_scores.csv`, `notebooks/`, kode fitur/model/SHAP |

`src/config.py` (definisi grid) dipakai bersama; ubah hanya lewat kesepakatan tim.
Jangan mengubah file milik orang lain tanpa diminta.

## Urutan kerja
Nizham → Yosafat → Deftrian. Tiap tahap baru mulai setelah file serah-terima tahap sebelumnya
memenuhi kontrak di bawah.

## Kontrak serah-terima file
Semua CSV: header baris pertama, `date` format `YYYY-MM-DD` (zona WIB), `grid_id` format
`riau_{iy:02d}_{ix:02d}` dari `src.config.grid_id_for`. Pasangan (`grid_id`, `date`) unik. Nilai kosong ditulis
sebagai kosong/NaN, bukan 0.

Daftar kolom di bawah adalah usulan awal yang diturunkan dari repo lama; ubah hanya bila disepakati
ketiganya.

### 1. `firms_grid_daily.csv` (Nizham → Yosafat) — `data/interim/`
Hotspot VIIRS terfilter confidence n/h, diagregasi harian per grid.
- Wajib: `grid_id`, `date`, `hotspot_count` (bilangan bulat ≥ 0).

### 2. `weather_grid_daily.csv` (Nizham → Yosafat) — `data/interim/`
Cuaca Open-Meteo, model bawaan (reanalisis ERA5/ERA5-Land), di pusat grid, harian.
- Wajib: `grid_id`, `date`, `lat_center`, `lon_center`, `tmax_c`, `rain_mm`, `humidity_pct`,
  `wind_kmh`, `soil_moisture_0_7`, `soil_moisture_7_28`.

### 3. `audit_data.md` (Nizham → semua) — `outputs/`
Laporan audit data mentah. Wajib memuat: sumber dan versi data, periode dan cakupan, jumlah baris
sebelum/sesudah filter confidence, rasio confidence, jumlah nilai kosong per kolom cuaca, tanggal
hilang, dan keterbatasan yang diketahui.

### 4. `panel.csv` (Yosafat → Deftrian) — `data/processed/`
Gabungan firms + cuaca pada grid yang sudah dipotong batas Riau/gambut. Tanpa fitur turunan.
- Wajib: `grid_id`, `date`, `lat_center`, `lon_center`, `hotspot_count`, `tmax_c`, `rain_mm`,
  `humidity_pct`, `wind_kmh`, `soil_moisture_0_7`, `soil_moisture_7_28`.
- Opsional (ikut terbawa): `kabupaten`, `peat_fraction`.
- Syarat: deret harian tanpa tanggal hilang per grid; hari tanpa hotspot bernilai `hotspot_count` = 0.

### 5. `model_table.csv` (Deftrian) — `data/processed/`
Panel + fitur masa lalu + label.
- Wajib: semua kolom panel, `rain_7d`, `rain_14d`, `soil_moisture_7d`, `cdd`,
  `hotspot_days_prev7`, `season_sin`, `season_cos`, `target_7d` (0/1, NaN bila 7 hari ke depan
  belum lengkap).

### 6. `risk_scores.csv` (Deftrian → Yosafat) — `outputs/`
Skor risiko untuk peta. Hanya baris validasi 2024 sampai test dibuka (lihat aturan 2).
- Wajib: `grid_id`, `date`, `lat_center`, `lon_center`, `risk_score`, `split` (`val`/`test`).
- Opsional: `target_7d` (untuk evaluasi).
- `risk_score` adalah skor risiko, bukan probabilitas.
- Opsional tambahan: `peringkat` (1 = paling prioritas per tanggal) dan `kategori`.

## Keputusan tim 22 November 2026
Disetujui Nizham, Yosafat, dan Deftrian.
1. **0 palsu menjadi NaN di `panel.csv`:** kelembapan tanah tepat 0 (titik pusat sel di laut) dan
   `hotspot_count` pada 37 tanggal WIB ketika arsip FIRMS kosong total (satelit tidak merekam).
   Rincian di `outputs/laporan_nan_panel.md`; bisa dimatikan di `src/build_dataset.py` untuk uji sensitivitas.
2. **Kolom `risk_scores.csv`** mengikuti kontrak nomor 6 di atas (`risk_score`, bukan `skor_risiko`).
3. **Lisensi dataset turunan:** CC BY 4.0, dengan atribusi sumber di `dataset/LISENSI.md`.
4. **S2 Go/No-Go: Go.** Cakupan penuh 109 sel gambut Riau (porsi gambut di dalam Riau ≥ 5%), bukan
   wilayah pilot.

## Kebiasaan kerja
- Jalankan test (`pytest`) sebelum commit; commit kecil dengan pesan jelas (bahasa Indonesia).
- `data/` ada di `.gitignore`; jangan di-commit.
- Tambah test untuk setiap fungsi baru yang menyentuh label, split, atau metrik.
- Bahasa: Indonesia, santai tapi jelas.
