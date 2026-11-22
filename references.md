# Referensi Sumber Data & Kepatuhan Aturan — PEAT-SHIELD (N5)

## 1. Sumber Data Utama

### A. Data Titik Panas (Hotspot) — NASA FIRMS VIIRS S-NPP
- **Nama dataset:** Fire Information for Resource Management System (FIRMS) — VIIRS 375 m Suomi NPP (`SV-C2`, Standard Science Quality Archive).
- **Penyedia:** NASA Earth Science Data and Information System (ESDIS) / LANCE FIRMS.
- **Catatan keterbatasan operasional:** NASA menghentikan distribusi data FIRMS dari satelit VIIRS S-NPP sejak 2 November 2026; arsip historis 2019–2025 tetap valid dan lengkap untuk pelatihan/evaluasi, namun pemakaian operasional ke depan perlu beralih ke sensor aktif (VIIRS NOAA-20 / NOAA-21).
- **URL akses:** https://firms.modaps.eosdis.nasa.gov/download/
- **Tanggal akses & unduh:** 19 November 2026 (`fire_archive_SV-C2_844688.csv`, rentang `2019-01-01` s.d. `2025-12-31`).
- **Lisensi & atribusi:** Data publik NASA EOSDIS terbuka untuk penelitian dan non-komersial dengan kewajiban mencantumkan atribusi *NASA FIRMS*.
- **Pemrosesan:** Hanya deteksi dengan tingkat kepercayaan `nominal` (`n`) dan `high` (`h`) serta tipe vegetasi (`type == 0`) yang dipertahankan; waktu akuisisi UTC dikonversi ke WIB (`Asia/Jakarta`) dan diagregasi per sel grid $0,25^\circ$ per hari dengan hari tanpa deteksi diisi `0`.

### B. Data Cuaca & Kelembapan Tanah — Open-Meteo Historical Weather API
- **Nama dataset:** Open-Meteo Historical Weather Archive API (`/v1/archive`).
- **Penyedia:** Open-Meteo.com (berbasis data reanalisis Copernicus Climate Change Service / ECMWF ERA5 & ERA5-Land).
- **URL akses:** https://archive-api.open-meteo.com/v1/archive
- **Tanggal akses & unduh:** 20–21 November 2026 (rentang `2019-01-01` s.d. `2025-12-31`, zona waktu `Asia/Jakarta`).
- **Lisensi & atribusi:** Attribution 4.0 International (CC BY 4.0) — Open-Meteo.com & Copernicus Climate Change Service (C3S) / ECMWF.
- **Alasan pemilihan model bawaan Open-Meteo (bukan penguncian `era5_land`):**
  - Pada pengujian awal terhadap endpoint harian Open-Meteo untuk kotak wilayah Riau, penguncian parameter model tunggal `era5_land` menghasilkan kekosongan **100% (`NaN`)** pada variabel curah hujan harian (`precipitation_sum`) dan kecepatan angin (`wind_speed_10m_mean`).
  - Dengan menggunakan **model bawaan (*best match*)** Open-Meteo yang memadukan reanalisis ERA5 dan ERA5-Land secara otomatis, seluruh 6 variabel harian (`tmax_c`, `rain_mm`, `humidity_pct`, `wind_kmh`, `soil_moisture_0_7`, dan `soil_moisture_7_28`) tersedia lengkap untuk titik pusat sel daratan.

### C. Data Geospasial Batas Wilayah & Lahan Gambut (Tahap Y1–Y2)
- **Batas administrasi Riau & Kabupaten/Kota:** Badan Informasi Geospasial (BIG) / GADM v4.1 (lisensi terbuka untuk riset akademik).
- **Sebaran lahan gambut Indonesia:** Global Forest Watch (GFW) — Indonesia Peat Lands (CC BY 4.0).

---

## 2. Daftar Periksa Kepatuhan Aturan Pengumpulan (Guidebook & Kontrak Tim)

| No | Aturan Wajib Proyek / Guidebook | Status Kepatuhan Bagian Data (N1–N5) |
| :-: | :--- | :--- |
| 1 | **Format pengumpulan akhir:** Satu notebook `.ipynb` yang dapat dijalankan (*Run All*) di VS Code/Colab + folder `dataset/` lengkap dengan README, kamus kolom, dan lisensi. | Terpenuhi pada skema serahan (`firms_grid_daily.csv`, `weather_grid_daily.csv`, dan `references.md` siap dirujuk di `dataset/`). |
| 2 | **Pemisahan waktu & anti-kebocoran data:** Train `2019–2023`, Validasi `2024`, Test `2025` dengan embargo 7 hari; fitur hanya memakai hari $t$ dan sebelumnya. | Terpenuhi: seluruh variabel cuaca dan hotspot mentah diagregasi harian per tanggal WIB $t$ tanpa jendela maju. |
| 3 | **Aturan `NaN` bukan `0`:** Hujan kosong tidak diisi `0`; hari tanpa hotspot wajib diisi `0`. | Terpenuhi: `firms_grid_daily.csv` mengisi `0` untuk hari tanpa hotspot; `weather_grid_daily.csv` mempertahankan `NaN` murni tanpa `fillna(0)`. |
| 4 | **Konsistensi identitas grid & kontrak kolom:** ID sel memakai `riau_{iy:02d}_{ix:02d}` dari `src.config.grid_id_for`, tanpa duplikat `(grid_id, date)` dan tanpa celah tanggal. | Terpenuhi dan tervalidasi melalui `outputs/audit_data.md` serta unit test `tests/test_nizham_data.py`. |
| 5 | **Tanpa klaim dampak terukur tanpa dasar:** Tidak ada klaim luas terbakar (ha), emisi $\text{CO}_2$, kerugian rupiah, maupun korban ISPA. | Terpenuhi: data titik panas dicatat murni sebagai jumlah deteksi satelit (`hotspot_count`), bukan luas kebakaran. |
