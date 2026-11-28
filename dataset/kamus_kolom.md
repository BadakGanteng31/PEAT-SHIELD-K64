# Kamus kolom

Semua CSV memakai header di baris pertama, pemisah koma, titik sebagai desimal, dan UTF-8. Sel kosong
berarti NaN (tidak diketahui), bukan 0. `date` berformat `YYYY-MM-DD` dalam WIB. Pasangan `(grid_id, date)`
unik di setiap tabel harian.

## `panel.csv`

Satu baris per sel per hari.

| Kolom | Tipe | Satuan | Arti | Sumber | NaN berarti |
|---|---|---|---|---|---|
| `grid_id` | teks | – | ID sel 0,25°, `riau_{iy:02d}_{ix:02d}`; `iy` dari selatan (1,25°LS), `ix` dari barat (100°BT) | `src.config.grid_id_for` | tidak pernah NaN |
| `date` | teks | tanggal | Tanggal WIB | – | tidak pernah NaN |
| `lat_center` | desimal | derajat | Lintang titik pusat sel | `src.config.grid_cells` | tidak pernah NaN |
| `lon_center` | desimal | derajat | Bujur titik pusat sel | `src.config.grid_cells` | tidak pernah NaN |
| `hotspot_count` | bilangan bulat ≥ 0 | deteksi | Jumlah deteksi VIIRS S-NPP 375 m (confidence n/h, `type = 0`) di sel pada tanggal WIB itu; 0 = tidak terdeteksi | NASA FIRMS | satelit tidak merekam pada tanggal itu (lihat `viirs_outage_days.csv`) |
| `tmax_c` | desimal | °C | Suhu udara maksimum harian, 2 m | Open-Meteo `temperature_2m_max` | tidak diketahui |
| `rain_mm` | desimal | mm/hari | Curah hujan total harian | Open-Meteo `precipitation_sum` | tidak diketahui (bukan hari kering) |
| `humidity_pct` | desimal | % | Kelembapan relatif rata-rata harian, 2 m | Open-Meteo `relative_humidity_2m_mean` | tidak diketahui |
| `wind_kmh` | desimal | km/jam | Kecepatan angin rata-rata harian, 10 m | Open-Meteo `wind_speed_10m_mean` | tidak diketahui |
| `soil_moisture_0_7` | desimal | m³/m³ | Kelembapan tanah volumetrik rata-rata harian, kedalaman 0–7 cm | Open-Meteo `soil_moisture_0_to_7cm_mean` | titik pusat sel di laut (3 sel) |
| `soil_moisture_7_28` | desimal | m³/m³ | Kelembapan tanah volumetrik rata-rata harian, kedalaman 7–28 cm | Open-Meteo `soil_moisture_7_to_28cm_mean` | titik pusat sel di laut (3 sel) |
| `kabupaten` | teks | – | Kabupaten/kota Riau dengan irisan terluas di sel | geoBoundaries ADM2 (BPS) | – |
| `peat_fraction` | desimal 0–1 | porsi luas | Porsi luas sel penuh yang bergambut (di dalam maupun di luar Riau) | GFW Global peatland extent | – |

## `firms_grid_daily.csv` dan `weather_grid_daily.csv`

Data serahan N2/N3 untuk ke-272 sel kotak Riau (100°–104°BT, 1,25°LS–3°LU), sebelum penyaringan gambut.
Kolomnya sama artinya dengan kolom bernama sama di `panel.csv`:
`firms_grid_daily.csv` = `grid_id`, `date`, `hotspot_count`; `weather_grid_daily.csv` = `grid_id`, `date`,
`lat_center`, `lon_center`, dan 6 kolom cuaca. Bedanya dengan `panel.csv`: hari outage satelit masih bernilai 0,
dan kelembapan tanah di sel yang titik pusatnya di laut masih bernilai 0 (41 sel selalu 0; 3 sel di luar Riau
bernilai 0 sejak 2023-06-28). Gunakan `panel.csv` untuk pemodelan.

## `grid_cells_attr.csv` dan `grid_riau_gambut.geojson`

Satu baris per sel. `grid_cells_attr.csv` memuat ke-272 sel kotak Riau; `grid_riau_gambut.geojson` memuat
109 sel terpilih beserta poligon selnya (EPSG:4326) dan tanpa kolom `is_selected`.

| Kolom | Tipe | Satuan | Arti |
|---|---|---|---|
| `grid_id`, `lat_center`, `lon_center` | – | – | Sama seperti di `panel.csv` |
| `riau_fraction` | desimal 0–1 | porsi luas | Porsi luas sel yang berada di dalam Provinsi Riau (gabungan 12 kabupaten/kota) |
| `kabupaten` | teks | – | Kabupaten/kota Riau dengan irisan terluas; kosong bila sel di luar Riau |
| `kabupaten_fraction` | desimal 0–1 | porsi luas | Porsi luas sel yang masuk kabupaten tersebut |
| `peat_fraction` | desimal 0–1 | porsi luas | Porsi luas sel penuh yang bergambut |
| `peat_fraction_riau` | desimal 0–1 | porsi luas | Porsi luas sel yang bergambut dan berada di dalam Riau |
| `is_selected` | boolean | – | `True` bila `peat_fraction_riau` ≥ 0,05 (hanya di `grid_cells_attr.csv`) |

Luas dihitung dengan proyeksi sama-luas EPSG:6933; porsi gambut dari raster 0,00025°.

## `viirs_outage_days.csv`

Satu baris per tanggal WIB yang lintasan S-NPP-nya tidak lengkap, dihitung dari seluruh deteksi arsip FIRMS
mentah (semua confidence dan type, termasuk suar gas) di seluruh area unduhan (95°–141°BT, 11°LS–6°LU).

| Kolom | Tipe | Arti |
|---|---|---|
| `date` | teks | Tanggal WIB |
| `n_day` | bilangan bulat | Jumlah deteksi lintasan siang yang jatuh ke tanggal WIB itu |
| `n_night` | bilangan bulat | Jumlah deteksi lintasan malam yang jatuh ke tanggal WIB itu (lintasan malam ±17–19 UTC masuk ke tanggal WIB berikutnya) |
| `status` | teks | `kosong total` (keduanya 0; `hotspot_count` dijadikan NaN di panel), `siang hilang`, atau `malam hilang` (tetap dipakai) |

## `model_table.csv` (dibuat `src/features.py`; tidak disertakan di folder ini)

File ini tidak ikut di paket dataset: `notebooks/hasil_akhir.ipynb` membangunnya dari `panel.csv`. Kolomnya dicatat
di sini sebagai acuan.

Semua kolom `panel.csv`, ditambah fitur di bawah. Fitur di hari t hanya memakai data hari t dan sebelumnya.
Jendela yang belum lengkap atau memuat NaN menghasilkan NaN.

| Kolom | Satuan | Arti |
|---|---|---|
| `rain_7d` | mm | Jumlah `rain_mm` hari t−6 s.d. t |
| `rain_14d` | mm | Jumlah `rain_mm` hari t−13 s.d. t |
| `soil_moisture_7d` | m³/m³ | Rata-rata `soil_moisture_0_7` hari t−6 s.d. t |
| `cdd` | hari | Hari kering berturut-turut (hujan < 1 mm) yang berakhir di hari t; NaN bila streak tidak diketahui karena hujan NaN |
| `hotspot_days_prev7` | hari | Banyak hari dengan `hotspot_count` > 0 pada t−6 s.d. t |
| `season_sin`, `season_cos` | – | sin dan cos dari 2π × (hari ke-n dalam tahun) / 365,25 |
| `target_7d` | 0/1 | 1 bila ada hotspot pada t+1 s.d. t+7 di sel yang sama; 0 bila ketujuh hari diketahui dan tanpa hotspot; NaN bila jendela belum lengkap atau ada hari NaN tanpa hotspot terdeteksi |

## `risk_scores.csv` (revisi P@10, 28 Nov 2026: model LightGBM, `src/open_test_p10.py`)

Mengikuti kontrak `CLAUDE.md` (disepakati tim 22 November 2026). Satu baris per sel per hari untuk **semua** tanggal
2024-01-01 s.d. 2025-12-31 (109 sel × 731 tanggal = 79.679 baris), termasuk baris yang `target_7d`-nya kosong
(7 hari terakhir tiap tahun, embargo, dan tanggal berlabel tidak lengkap), supaya tiap tanggal memuat seluruh sel.
Pasangan `(grid_id, date)` unik. `src/peta.py` juga tetap menerima nama lama `skor_risiko`.

**`risk_score` adalah skor risiko untuk mengurutkan sel, bukan probabilitas**: nilainya `predict_proba[:, 1]` dari
model terpilih dan belum dikalibrasi. Jangan dibaca sebagai "peluang X persen". Hotspot bukan kebakaran pasti.

| Kolom | Tipe | Arti | NaN berarti |
|---|---|---|---|
| `grid_id`, `date`, `lat_center`, `lon_center` | – | Sama seperti di `panel.csv` | tidak pernah NaN |
| `risk_score` | desimal 0–1 | Skor risiko untuk hotspot VIIRS pada t+1…t+7; bukan probabilitas | tidak pernah NaN di file ini |
| `split` | teks | `val` untuk tahun 2024, `test` untuk 2025 (menurut tahun kalender; baris embargo 25–31 Desember 2024 ikut `val` tetapi tidak dipakai di metrik) | tidak pernah NaN |
| `target_7d` | 0/1 | Label evaluasi: 1 bila ada hotspot pada t+1…t+7 di sel itu, 0 bila ketujuh hari diketahui dan tanpa hotspot | label tidak diketahui (jendela belum lengkap atau hari tanpa rekaman satelit); **bukan 0** |
| `peringkat` | bilangan bulat 1–109 | Peringkat sel pada tanggal itu: 1 = skor tertinggi; seri diselesaikan dengan `grid_id` menaik | tidak pernah NaN |
| `kategori` | teks | `tinggi` bila `peringkat` ≤ 10, `sedang` bila 11–30, `rendah` selebihnya | tidak pernah NaN |

Kategori mengikuti peringkat harian, bukan ambang skor: threshold yang dipilih di validasi bergeser antar tahun
(porsi baris berlabel yang melewatinya 28,3% pada val dan 38,1% pada test), sedangkan peringkat selalu menandai
tepat 10 sel `tinggi` dan 20 sel `sedang` per tanggal.

## `batas_kabupaten_riau.geojson` (dibuat `src/batas_ringan.py`, D10)

GeoJSON (EPSG:4326) berisi 12 fitur, satu per kabupaten/kota Riau. Hanya untuk menggambar garis batas di peta; tidak
untuk menghitung luas.

| Properti | Tipe | Arti |
|---|---|---|
| `kabupaten` | teks | Nama kabupaten/kota (kolom `shapeName` geoBoundaries ADM2), sama dengan kolom `kabupaten` di `panel.csv` |

Geometri `Polygon`/`MultiPolygon`, disederhanakan dengan `simplify(0,003°, preserve_topology=True)`, koordinat 5 desimal.
Sumber dan lisensi: `sumber_geospasial.md` bagian 3 dan `LISENSI.md`.
