# Audit Data Mentah & Panel Interim — PEAT-SHIELD (N4)

- **Tanggal audit:** 2026-11-22 08:38 WIB
- **Periode kontrak:** `2019-01-01` s.d. `2025-12-31` (2,557 hari, zona `Asia/Jakarta` / WIB)
- **Cakupan spasial:** Kotak (*bbox*) Riau `100.0°E–104.0°E`, `-1.25°N–3.0°N` (`17 × 16 = 272` sel grid $0,25^°$)

## 1. Audit NASA FIRMS VIIRS S-NPP (`data/interim/firms_grid_daily.csv`)

### Sumber & Versi Data
- **Sumber:** NASA FIRMS Archive Download — VIIRS S-NPP Collection 2 Standard Science Quality (`SV-C2`)
- **Sensor terdeteksi:** SNPP
### Berkas Mentah
- `fire_archive_SV-C2_844688.csv`: 1,107,992 baris (`2019-01-01` s.d. `2025-12-31`)

### Ringkasan Filter & Agregasi
- **Jumlah baris mentah sebelum filter:** 1,107,992 baris
- **Duplikat koordinat-waktu mentah:** 0 baris
- **Rasio confidence mentah:** nominal (`n`) = 90.19% (999,272), low (`l`) = 6.63% (73,505), high (`h`) = 3.18% (35,215)
- **Jumlah baris setelah filter confidence (`n`, `h`):** 1,034,487 baris
- **Jumlah deteksi valid di dalam kotak Riau (`2019–2025` WIB):** 58,834 deteksi
- **Ukuran tabel `firms_grid_daily.csv`:** 695,504 baris (`272` sel × `2,557` hari)
- **Total hotspot teragregasi:** 58,834 hotspot pada 14,729 pasangan grid-hari aktif
- **Cek integritas:** duplikat `(grid_id, date)` = **0**, tanggal hilang = **0**, nilai NaN = **0** (hari tanpa hotspot diisi `0`)

## 2. Audit Cuaca Harian Open-Meteo (`data/interim/weather_grid_daily.csv`)

### Sumber & Model
- **Sumber:** Open-Meteo Historical Weather Archive API (`/v1/archive`)
- **Model yang dipakai:** Model bawaan (*best match* reanalisis seamless ERA5/ERA5-Land) untuk koordinat titik tengah sel (`lat_center`, `lon_center`)
- **Ukuran tabel `weather_grid_daily.csv`:** 695,504 baris (`272` sel × `2,557` hari)
- **Cek integritas:** duplikat `(grid_id, date)` = **0**, tanggal hilang = **0**

### A. Audit Nilai Kosong (NaN) per Kolom & Keputusan Penggunaan
| Kolom | Jumlah NaN | Persen NaN | Min | Median | Max | Keputusan |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| `tmax_c` | 0 | 0.00% | 16.400 | 29.900 | 38.900 | Dipakai (0% NaN) |
| `rain_mm` | 0 | 0.00% | 0.000 | 5.400 | 351.600 | Dipakai (0% NaN) |
| `humidity_pct` | 0 | 0.00% | 49.000 | 87.000 | 100.000 | Dipakai (0% NaN) |
| `wind_kmh` | 0 | 0.00% | 1.300 | 5.900 | 45.000 | Dipakai (0% NaN) |
| `soil_moisture_0_7` | 0 | 0.00% | 0.000 | 0.393 | 0.610 | Dipakai (0% NaN) |
| `soil_moisture_7_28` | 0 | 0.00% | 0.000 | 0.385 | 0.612 | Dipakai (0% NaN) |

### B. Audit Persentase NaN per Tahun (2019–2025)
| Tahun | Jumlah Baris | `tmax_c` | `rain_mm` | `humidity_pct` | `wind_kmh` | `soil_moisture_0_7` | `soil_moisture_7_28` |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 2019 | 99,280 | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% |
| 2020 | 99,552 | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% |
| 2021 | 99,280 | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% |
| 2022 | 99,280 | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% |
| 2023 | 99,280 | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% |
| 2024 | 99,552 | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% |
| 2025 | 99,280 | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% |

### C. Audit NaN per Sel Grid
- **Sel terisi penuh (0% NaN):** 272 dari 272 sel
- **Sel dengan sebagian NaN (>0% dan <100%):** 0 sel
- **Sel dengan 100% NaN pada variabel daratan:** 0 sel

Tidak ada sel dengan nilai NaN (seluruh 272 sel terisi 100%).

## 3. Keputusan Kolom & Keterbatasan yang Diketahui
1. **Seluruh 6 variabel cuaca dipertahankan (`Dipakai`):** Variabel atmosfer (`tmax_c`, `rain_mm`, `humidity_pct`, `wind_kmh`) terisi lengkap, sedangkan pada sel kotak *bbox* yang titik tengahnya jatuh di perairan Selat Malaka/laut, keluaran reanalisis Open-Meteo untuk kelembapan tanah (`soil_moisture_0_7`, `soil_moisture_7_28`) bernilai **`0` (bukan `NaN`)** dan dikonversi menjadi `NaN` pada tahap penyusunan panel (`Y3`) agar tidak disalahartikan sebagai tanah kering ekstrem.
2. **Aturan `NaN` bukan `0`:** Nilai kosong cuaca dibiarkan sebagai `NaN` (tidak pernah di-`fillna(0)` agar hujan kosong tidak disalahartikan sebagai hari kering); imputasi median dilakukan di dalam pipeline pelatihan (`D4`).
3. **Keterbatasan data:** (a) Data Open-Meteo merupakan keluaran reanalisis grid $0,25^°$, bukan pengukuran stasiun cuaca maupun tinggi muka air tanah (*groundwater level*) insitu di lahan gambut; (b) deteksi titik panas satelit VIIRS S-NPP dipengaruhi tutupan awan tebal dan asap pekat, serta NASA telah menghentikan layanan data FIRMS dari satelit S-NPP sejak 2 November 2026 (arsip 2019–2025 tetap utuh, namun pemakaian operasional ke depan memerlukan sensor aktif seperti NOAA-20/NOAA-21); (c) resolusi derajat ($0,25^°$) memiliki luas sel yang sedikit bervariasi terhadap lintang.
