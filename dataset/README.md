# Dataset PEAT-SHIELD K64

Panel harian hotspot VIIRS dan cuaca untuk **109 sel grid 0,25° di lahan gambut Provinsi Riau**,
1 Januari 2019 sampai 31 Desember 2025 (WIB). Dataset ini dipakai untuk memprediksi skor risiko
terdeteksinya hotspot dalam 7 hari ke depan per sel. Hotspot adalah deteksi panas satelit, bukan
kebakaran yang pasti; nilai 0 berarti "tidak terdeteksi", bukan "tidak ada api".

## Isi folder

| File | Isi | Baris | Dibuat oleh |
|---|---|---:|---|
| `panel.csv` | Panel utama: 109 sel × 2.557 hari, hotspot + 6 variabel cuaca | 278.713 | `src/build_dataset.py` (Y3) |
| `grid_riau_gambut.geojson` | Poligon 109 sel terpilih beserta atribut gambut dan kabupaten | 109 | `src/build_grid.py` (Y2) |
| `grid_cells_attr.csv` | Atribut ke-272 sel kotak Riau, termasuk yang tidak terpilih (untuk audit) | 272 | `src/build_grid.py` (Y2) |
| `viirs_outage_days.csv` | Tanggal WIB ketika lintasan satelit S-NPP tidak terekam | 62 | `src/build_dataset.py` (Y3) |
| `firms_grid_daily.csv` | Hotspot harian ke-272 sel kotak Riau, sebelum penyaringan gambut | 695.504 | `src/fetch_firms.py` (N3) |
| `weather_grid_daily.csv` | Cuaca harian ke-272 sel kotak Riau, sebelum penyaringan gambut dan sebelum 0 → NaN | 695.504 | `src/fetch_weather.py` (N2) |
| `model_table.csv` | Panel + fitur masa lalu + label `target_7d` | **tidak disertakan** | `src/features.py` (D1) |
| `risk_scores.csv` | Skor risiko (bukan probabilitas) tiap sel tiap hari, 2024-01-01 s.d. 2025-12-31 (109 sel × 731 tanggal; val 2024 + test 2025), dengan peringkat harian dan kategori | 79.679 | `src/open_test_p10.py` (revisi P@10: model LightGBM; versi awal `src/risk_scores.py`, D7) |
| `batas_kabupaten_riau.geojson` | Batas 12 kabupaten/kota Riau versi ringan (disederhanakan, 0,05 MB) untuk garis batas di peta notebook | 12 fitur | `src/batas_ringan.py` (D10) |
| `MANIFEST.csv` | Ukuran, jumlah baris, dan SHA-256 tiap file data di atas (8 file; tanpa `model_table.csv`) | – | `src/pack_dataset.py` (`_describe`) |
| `README.md` | Dokumen ini: isi folder, cakupan, aturan pemakaian, keterbatasan | – | – |
| `kamus_kolom.md` | Arti, satuan, dan sumber setiap kolom | – | – |
| `LISENSI.md` | Lisensi dataset ini, lisensi sumber, dan sitasi | – | – |
| `sumber_geospasial.md` | Rincian sumber batas wilayah dan peta gambut | – | – |

Isi `MANIFEST.csv` adalah acuan terakhir untuk ukuran dan checksum.

**`model_table.csv` sengaja tidak disertakan** di folder ini: `notebooks/hasil_akhir.ipynb` membangunnya sendiri dari
`panel.csv` (fungsi fitur dan label ada di notebook), jadi file 51 MB itu tidak perlu dibagikan. Bagian peta prioritas (8b)
dan paparan SDG (9) di notebook hanya membaca empat file di folder ini: `panel.csv`, `grid_cells_attr.csv`,
`risk_scores.csv`, dan `batas_kabupaten_riau.geojson`.

## Cakupan

- **Waktu:** 2019-01-01 s.d. 2025-12-31, harian, tanggal WIB (Asia/Jakarta).
- **Ruang:** grid 0,25° (±27,8 km di khatulistiwa) di kotak 100°–104°BT, 1,25°LS–3°LU. Sel dipilih bila
  minimal 5% luasnya berupa gambut di dalam Provinsi Riau (109 dari 272 sel). `grid_id` = `riau_{iy:02d}_{ix:02d}`
  dari `src.config.grid_id_for`.
- **Hotspot:** NASA FIRMS VIIRS S-NPP 375 m (arsip Collection 2), confidence nominal dan high, `type = 0`.
- **Cuaca:** Open-Meteo Historical Weather API (model bawaan, reanalisis ERA5/ERA5-Land) di titik pusat sel.
- **Gambut dan batas wilayah:** GFW Global peatland extent dan geoBoundaries ADM2 (BPS); lihat `sumber_geospasial.md`.

## Alur pembuatan

Dari folder repo, dengan `.venv` aktif:

```powershell
python -m src.fetch_firms       # N3: firms_grid_daily.csv dari arsip FIRMS mentah
python -m src.fetch_weather     # N2: weather_grid_daily.csv dari Open-Meteo
python -m src.fetch_geo         # Y1: batas kabupaten; cek tile gambut (diunduh manual, lihat sumber_geospasial.md)
python -m src.build_grid        # Y2: porsi gambut dan kabupaten per sel, pilih 109 sel
python -m src.build_dataset     # Y3: panel.csv + outputs/laporan_nan_panel.md
python -m src.batas_ringan      # D10: batas_kabupaten_riau.geojson dari ADM2 (setelah src.fetch_geo)
python -m src.pack_dataset --with-interim   # Y4: salin file final ke dataset/ + MANIFEST.csv
```

> **Peringatan:** jangan menjalankan `src.pack_dataset` pada `dataset/` yang sudah final. Skrip itu menimpa `MANIFEST.csv`
> tanpa `batas_kabupaten_riau.geojson` (berkas itu dibuat `src.batas_ringan`, bukan `pack_dataset`) dan menyalin ulang berkas
> dari `data/processed/` (termasuk `model_table.csv` bila ada, padahal berkas itu sengaja tidak disertakan). Pakai hanya pada
> folder `dataset/` kosong atau salinan, lalu periksa hasilnya.

`build_dataset` gagal bila panel tidak lolos `validate_panel` (kolom wajib hilang, duplikat
`(grid_id, date)`, celah tanggal, atau `hotspot_count` negatif/pecahan).

## Aturan yang wajib diikuti pemakai data

1. **NaN bukan 0.** Sel kosong di CSV berarti nilai tidak diketahui. Jangan diisi 0: hujan kosong bukan hari
   kering, dan hotspot kosong (hari satelit tidak merekam) bukan hari tanpa hotspot. Imputasi, bila perlu,
   dilakukan di dalam pipeline model.
2. **Hari tanpa hotspot tetap ada** sebagai `hotspot_count = 0`.
3. **Split waktu:** train 2019–2023, validasi 2024, test 2025, dengan embargo 7 hari di tiap batas.
   Model dipilih dari P@10 validasi saja; test 2025 dibuka dua kali (model awal 23 November, revisi P@10 28 November) dengan protokol tercatat di notebook bagian 6.
4. **`risk_score` adalah skor risiko untuk mengurutkan sel, bukan probabilitas**, karena belum dikalibrasi. Peta memakai
   `peringkat` dan `kategori` harian, bukan ambang skor, karena ambang bergeser antar tahun.
5. Dataset ini tidak memuat dan tidak mendukung klaim luas terbakar, emisi, kerugian rupiah, atau korban.

## Cara membaca

```python
import pandas as pd
panel = pd.read_csv("dataset/panel.csv", dtype={"grid_id": str, "date": str})
panel["hotspot_count"] = panel["hotspot_count"].astype("Int64")  # bilangan bulat, NaN tetap NaN
```

## NaN di `panel.csv`

| Kolom | NaN | Sebab |
|---|---:|---|
| `hotspot_count` | 4.033 (1,45%) | 37 tanggal ketika arsip FIRMS kosong total di seluruh area unduhan (`viirs_outage_days.csv`, status "kosong total") |
| `soil_moisture_0_7`, `soil_moisture_7_28` | 7.671 (2,75%) | 3 sel pesisir (`riau_05_15`, `riau_11_09`, `riau_13_05`) yang titik pusatnya di laut; Open-Meteo memberi 0 di laut, diubah menjadi NaN |
| kolom cuaca lain | 0 | – |

Rincian per tahun ada di `outputs/laporan_nan_panel.md` di repo. Kedua perbaikan "0 menjadi NaN" bisa dimatikan
dengan `python -m src.build_dataset --no-soil-zero-nan --no-outage-nan`.

## Keterbatasan

1. Cuaca adalah keluaran reanalisis pada satu titik per sel, bukan pengukuran stasiun atau tinggi muka air gambut.
2. VIIRS tidak mendeteksi api di bawah awan tebal atau asap pekat; hari seperti itu tercatat 0, bukan NaN.
3. Hanya tanggal tanpa deteksi sama sekali yang dijadikan NaN. Pada 25 tanggal lain hanya lintasan siang atau
   malam yang hilang, sehingga hotspot hari itu bisa kurang terhitung.
4. Peta gambut statis (sekitar 2015–2017) dan diasumsikan tetap selama 2019–2025; di pesisir, mangrove ikut
   terhitung sebagai gambut.
5. Sel 0,25° tidak sama luas (luas berubah dengan lintang), dan sel di tepi Riau sebagian berada di provinsi lain
   atau di laut; hotspot dihitung untuk sel penuh.
6. NASA menghentikan produksi data FIRMS baru dari satelit S-NPP pada 2 November 2026. Data historis dalam dataset
   ini tidak terpengaruh, tetapi pemakaian operasional ke depan membutuhkan sensor pengganti (misalnya NOAA-20/21).

## Tim

Proyek PEAT-SHIELD K64: Nizham (data mentah dan audit), Yosafat (geospasial, panel, dataset, peta),
Deftrian (fitur, model, SHAP, notebook). Lisensi dan sitasi: `LISENSI.md`.
