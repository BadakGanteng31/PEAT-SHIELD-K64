# Lisensi dan sitasi

## Lisensi dataset ini

Disepakati tim (22 November 2026): file turunan di folder ini (`panel.csv`, `grid_*`, `firms_grid_daily.csv`,
`weather_grid_daily.csv`, `viirs_outage_days.csv`, `risk_scores.csv`) dirilis dengan
**Creative Commons Attribution 4.0 International (CC BY 4.0)**, dengan
tetap mencantumkan atribusi semua sumber di bawah. Pemakai bebas menyalin, mengubah, dan membagikan ulang
selama menyebut PEAT-SHIELD K64 dan sumber-sumber ini. (`model_table.csv` tidak disertakan di folder ini; notebook
membangunnya dari `panel.csv`.)

**Pengecualian:** `batas_kabupaten_riau.geojson` adalah berkas turunan geoBoundaries ADM2 dan mengikuti lisensi
sumbernya, **CC BY 3.0 IGO** (bukan CC BY 4.0), dengan atribusi geoBoundaries di bawah tetap dicantumkan; keputusannya:
lisensi sumber tidak diubah karena berkas ini hanya memuat 12 kabupaten Riau dengan geometri yang disederhanakan
(perubahan dicatat di `sumber_geospasial.md` bagian 3).

## Lisensi sumber

| Sumber | Dipakai untuk | Lisensi | Tanggal akses |
|---|---|---|---|
| NASA FIRMS, VIIRS S-NPP 375 m (arsip `SV-C2`) | `hotspot_count`, daftar outage | Data misi NASA: CC0, tanpa batasan pemakaian; NASA sangat meminta sitasi ([kebijakan](https://www.earthdata.nasa.gov/engage/open-data-services-software-policies/data-use-guidance)) | 19 Nov 2026 |
| Open-Meteo Historical Weather API (ERA5 / ERA5-Land, Copernicus) | 6 kolom cuaca | CC BY 4.0 ([halaman lisensi Open-Meteo](https://open-meteo.com/en/licence)) + atribusi Copernicus | 20–21 Nov 2026 |
| geoBoundaries gbOpen IDN ADM2 (BPS, WFP, OCHA ROAP) | Batas Riau, `kabupaten`, dan `batas_kabupaten_riau.geojson` (hanya 12 kabupaten Riau, geometri disederhanakan; perubahan dicatat di `sumber_geospasial.md` bagian 3) | CC BY 3.0 IGO | 22 Nov 2026 |
| Global Forest Watch, Global peatland extent `gfw_peatlands` v20230315 | `peat_fraction`, pemilihan sel | CC BY 4.0 | 22 Nov 2026 |

## Atribusi yang wajib dicantumkan

- *We acknowledge the use of data and/or imagery from NASA's Fire Information for Resource Management System
  (FIRMS) (https://earthdata.nasa.gov/firms), part of NASA's Earth Science Data and Information System (ESDIS).*
- *Weather data by Open-Meteo.com. Generated using Copernicus Climate Change Service information 2022.*
- *Administrative boundaries: geoBoundaries (www.geoboundaries.org), source: BPS, WFP, OCHA ROAP, CC BY 3.0 IGO.*
- *"Global peatland extent." Accessed on 22 November 2026 from Global Forest Watch.*

## Sitasi

- Schroeder, W., Oliva, P., Giglio, L., & Csiszar, I. A. (2014). The New VIIRS 375 m active fire detection data
  product: algorithm description and initial assessment. *Remote Sensing of Environment*, 143, 85–96.
  https://doi.org/10.1016/j.rse.2013.12.008
- Zippenfenig, P. (2023). Open-Meteo.com Weather API [Computer software]. Zenodo.
  https://doi.org/10.5281/ZENODO.7970649
- Hersbach, H., et al. (2023). ERA5 hourly data on single levels from 1940 to present [Data set]. ECMWF.
  https://doi.org/10.24381/cds.adbb2d47
- Muñoz Sabater, J. (2019). ERA5-Land hourly data from 2001 to present [Data set]. ECMWF.
  https://doi.org/10.24381/CDS.E2161BAC
- Runfola, D., et al. (2020). geoBoundaries: A global database of political administrative boundaries.
  *PLoS ONE*, 15(4), e0231866. https://doi.org/10.1371/journal.pone.0231866
- Miettinen, J., Shi, C., & Liew, S. C. (2016). Land cover distribution in the peatlands of Peninsular Malaysia,
  Sumatra and Borneo in 2015 with changes since 1990. *Global Ecology and Conservation*, 6, 67–78.
- Gumbricht, T., et al. (2017). An expert system model for mapping tropical wetlands and peatlands reveals South
  America as the largest contributor. *Global Change Biology*, 23(9), 3581–3599.

Sumber sitasi NASA FIRMS dan Open-Meteo: halaman resmi masing-masing, dibuka 22 Nov 2026
([FIRMS](https://www.earthdata.nasa.gov/data/tools/firms),
[Open-Meteo Historical API](https://open-meteo.com/en/docs/historical-weather-api)).
