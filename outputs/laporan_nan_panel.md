# Laporan NaN panel (Y3)

Dibuat oleh `src/build_dataset.py`. Angka di bawah dihitung dari `data/processed/panel.csv`.

## Ringkasan
- Periode: `2019-01-01` s.d. `2025-12-31`, 2,557 hari
- Sel grid: 109 (sel gambut Riau terpilih di Y2)
- Baris: 278,713
- Pengaturan: soil_zero_to_nan = `True`, outage_to_nan = `True` (mode `total`)
- Pasangan (grid_id, date) tanpa data hotspot di file sumber: 0; tanpa data cuaca: 0
- Tidak ada `fillna(0)`. NaN di bawah berarti nilai tidak diketahui.

## NaN per kolom
| Kolom | NaN | Persen |
| :--- | ---: | ---: |
| `hotspot_count` | 4,033 | 1.45% |
| `tmax_c` | 0 | 0.00% |
| `rain_mm` | 0 | 0.00% |
| `humidity_pct` | 0 | 0.00% |
| `wind_kmh` | 0 | 0.00% |
| `soil_moisture_0_7` | 7,671 | 2.75% |
| `soil_moisture_7_28` | 7,671 | 2.75% |

## NaN per tahun (persen baris)
| Tahun | Baris | `hotspot_count` | `tmax_c` | `rain_mm` | `humidity_pct` | `wind_kmh` | `soil_moisture_0_7` | `soil_moisture_7_28` |
| :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 2019 | 39,785 | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 2.75% | 2.75% |
| 2020 | 39,894 | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 2.75% | 2.75% |
| 2021 | 39,785 | 0.27% | 0.00% | 0.00% | 0.00% | 0.00% | 2.75% | 2.75% |
| 2022 | 39,785 | 4.11% | 0.00% | 0.00% | 0.00% | 0.00% | 2.75% | 2.75% |
| 2023 | 39,785 | 0.27% | 0.00% | 0.00% | 0.00% | 0.00% | 2.75% | 2.75% |
| 2024 | 39,894 | 5.19% | 0.00% | 0.00% | 0.00% | 0.00% | 2.75% | 2.75% |
| 2025 | 39,785 | 0.27% | 0.00% | 0.00% | 0.00% | 0.00% | 2.75% | 2.75% |

## Kelembapan tanah bernilai 0
Di data sumber (sebelum diubah), baris bernilai tepat 0: `soil_moisture_0_7` 7,671, `soil_moisture_7_28` 7,671, pada 3 sel: `riau_05_15`, `riau_11_09`, `riau_13_05`.
Nilai 0 berasal dari titik pusat sel yang jatuh di laut (Open-Meteo), bukan tanah kering. Semuanya diubah menjadi NaN.

## Hari outage satelit VIIRS S-NPP
Tanggal WIB tanpa deteksi apa pun di seluruh area arsip FIRMS mentah (termasuk suar gas): 37 hari. Tanggal yang hanya kehilangan lintasan siang atau malam: 25 hari.
`hotspot_count` dijadikan NaN pada 37 tanggal (4,033 baris; hotspot yang tertimpa: 0). `features.add_target` membuat `target_7d` NaN bila jendela t+1..t+7 memuat NaN dan tidak ada hotspot yang terdeteksi.

| Tanggal (WIB) | Deteksi siang | Deteksi malam | Status | Dijadikan NaN |
| :---: | ---: | ---: | :--- | :---: |
| 2019-01-30 | 18 | 0 | malam hilang | tidak |
| 2019-10-31 | 0 | 541 | siang hilang | tidak |
| 2020-01-11 | 24 | 0 | malam hilang | tidak |
| 2021-01-08 | 8 | 0 | malam hilang | tidak |
| 2021-01-25 | 15 | 0 | malam hilang | tidak |
| 2021-02-01 | 0 | 24 | siang hilang | tidak |
| 2021-08-04 | 0 | 0 | kosong total | ya |
| 2022-06-28 | 0 | 44 | siang hilang | tidak |
| 2022-07-27 | 0 | 0 | kosong total | ya |
| 2022-07-28 | 0 | 0 | kosong total | ya |
| 2022-07-29 | 0 | 0 | kosong total | ya |
| 2022-07-30 | 0 | 0 | kosong total | ya |
| 2022-07-31 | 0 | 0 | kosong total | ya |
| 2022-08-01 | 0 | 0 | kosong total | ya |
| 2022-08-02 | 0 | 0 | kosong total | ya |
| 2022-08-03 | 0 | 0 | kosong total | ya |
| 2022-08-04 | 0 | 0 | kosong total | ya |
| 2022-08-05 | 0 | 0 | kosong total | ya |
| 2022-08-06 | 0 | 0 | kosong total | ya |
| 2022-08-07 | 0 | 0 | kosong total | ya |
| 2022-08-08 | 0 | 0 | kosong total | ya |
| 2022-08-09 | 0 | 0 | kosong total | ya |
| 2022-08-10 | 0 | 0 | kosong total | ya |
| 2022-12-29 | 20 | 0 | malam hilang | tidak |
| 2023-02-13 | 0 | 39 | siang hilang | tidak |
| 2023-07-26 | 0 | 142 | siang hilang | tidak |
| 2023-07-27 | 0 | 0 | kosong total | ya |
| 2023-07-28 | 904 | 0 | malam hilang | tidak |
| 2023-11-02 | 0 | 91 | siang hilang | tidak |
| 2024-01-31 | 0 | 104 | siang hilang | tidak |
| 2024-03-07 | 4 | 0 | malam hilang | tidak |
| 2024-05-30 | 0 | 34 | siang hilang | tidak |
| 2024-05-31 | 0 | 0 | kosong total | ya |
| 2024-06-01 | 0 | 0 | kosong total | ya |
| 2024-06-02 | 0 | 0 | kosong total | ya |
| 2024-06-03 | 0 | 0 | kosong total | ya |
| 2024-07-10 | 0 | 24 | siang hilang | tidak |
| 2024-07-11 | 0 | 0 | kosong total | ya |
| 2024-07-12 | 0 | 0 | kosong total | ya |
| 2024-07-13 | 0 | 0 | kosong total | ya |
| 2024-07-14 | 0 | 0 | kosong total | ya |
| 2024-07-15 | 0 | 0 | kosong total | ya |
| 2024-07-16 | 0 | 0 | kosong total | ya |
| 2024-07-24 | 0 | 134 | siang hilang | tidak |
| 2024-07-25 | 0 | 0 | kosong total | ya |
| 2024-07-26 | 0 | 0 | kosong total | ya |
| 2024-07-27 | 0 | 0 | kosong total | ya |
| 2024-07-28 | 0 | 0 | kosong total | ya |
| 2024-07-29 | 0 | 0 | kosong total | ya |
| 2024-09-26 | 0 | 51 | siang hilang | tidak |
| 2024-09-27 | 0 | 0 | kosong total | ya |
| 2024-11-03 | 0 | 38 | siang hilang | tidak |
| 2024-11-04 | 0 | 0 | kosong total | ya |
| 2024-11-05 | 0 | 0 | kosong total | ya |
| 2024-11-06 | 0 | 0 | kosong total | ya |
| 2025-02-03 | 44 | 0 | malam hilang | tidak |
| 2025-03-22 | 0 | 23 | siang hilang | tidak |
| 2025-07-05 | 130 | 0 | malam hilang | tidak |
| 2025-07-06 | 218 | 0 | malam hilang | tidak |
| 2025-07-07 | 132 | 0 | malam hilang | tidak |
| 2025-11-12 | 0 | 0 | kosong total | ya |
| 2025-11-20 | 44 | 0 | malam hilang | tidak |

## Keterbatasan
1. Hari yang hanya kehilangan satu lintasan tetap dipakai (kecuali mode `any`); hotspot hari itu bisa kurang terhitung.
2. Outage dideteksi dari seluruh area unduhan, bukan khusus Riau; lintasan yang hilang hanya di atas Riau tidak terdeteksi.
3. Tanggal 2019-01-01 WIB kehilangan lintasan malam 2018-12-31 UTC karena tidak ikut terunduh.
4. Tutupan awan tebal dan asap juga membuat hotspot tidak terdeteksi; itu tidak dijadikan NaN.
