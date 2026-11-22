# Sumber data geospasial (Y1)

Diambil 22 November 2026 (WIB) oleh Yosafat. Skrip pengambil dan pemeriksa: `src/fetch_geo.py`.
File mentah ada di `data/raw/admin/` dan `data/raw/peat/` (tidak ikut git; salinannya di Google Drive tim).

## 1. Batas kabupaten/kota dan Provinsi Riau

| Hal | Isi |
|---|---|
| Dataset | geoBoundaries gbOpen, Indonesia ADM2 (kabupaten/kota), versi *simplified* |
| Sumber asli | Badan Pusat Statistik (BPS), World Food Programme, OCHA ROAP, lewat [HDX](https://data.humdata.org/dataset/indonesia-administrative-boundary-polygons-lines-and-places-levels-0-4b) |
| Tahun batas | 2020 |
| Versi | rilis geoBoundaries commit `9469f09` (build 12 Des 2023), boundaryID `IDN-ADM2-22746128` |
| URL | https://github.com/wmgeolab/geoBoundaries/raw/9469f09/releaseData/gbOpen/IDN/ADM2/geoBoundaries-IDN-ADM2_simplified.geojson |
| Metadata | https://www.geoboundaries.org/api/current/gbOpen/IDN/ADM2/ |
| Lisensi | Creative Commons Attribution 3.0 IGO (CC BY 3.0 IGO) |
| Tanggal unduh | 22 November 2026, 00:25 WIB |
| SHA-256 | `146653d488331086ddc43d159a261b01ea6dd08c7ed422e34a9886c3c690430c` |

Batas Provinsi Riau dibentuk dari gabungan 12 kabupaten/kota berikut (kolom `shapeName`, tiap nama
unik se-Indonesia): Bengkalis, Indragiri Hilir, Indragiri Hulu, Kampar, Kepulauan Meranti, Kota Dumai,
Kota Pekanbaru, Kuantan Singingi, Pelalawan, Rokan Hilir, Rokan Hulu, Siak.

Pembanding (tidak dipakai di data akhir): geoBoundaries IDN ADM1 (OpenStreetMap, ODbL 1.0, SHA-256
`9a2c93ed5c956d7b9afeab4882e9aab9c3fceb8be4cafaae6e198223c2cbb3af`). Luas Riau ADM1 89.574 km²,
gabungan 12 kabupaten ADM2 89.801 km², kecocokan IoU 0,971 (EPSG:6933). ADM1 tidak dipakai supaya batas
provinsi dan kabupaten berasal dari satu sumber dan satu lisensi.

## 2. Sebaran gambut

| Hal | Isi |
|---|---|
| Dataset | Global Forest Watch, *Global peatland extent* (`gfw_peatlands`) |
| Versi | `v20230315` |
| Sumber untuk Indonesia | Miettinen dkk. 2016 (Semenanjung Malaysia, Sumatra, Kalimantan) digabung Gumbricht dkk. 2017 |
| Format | GeoTIFF, EPSG:4326, resolusi 0,00025° (±28 m), `uint8`: 1 = gambut, 0 = bukan gambut / tanpa data |
| Tile | `10N_100E` (0°–10°LU, 100°–110°BT) dan `00N_100E` (0°–10°LS, 100°–110°BT) |
| Portal | https://data.globalforestwatch.org/datasets/aed14a0e0a8d40c69a73321275caf3e8 (unduh lewat `download_url` tiap tile) |
| Metadata | https://data-api.globalforestwatch.org/dataset/gfw_peatlands |
| Lisensi | Creative Commons Attribution 4.0 (CC BY 4.0) |
| Tanggal unduh | 22 November 2026, 00:56–00:57 WIB |
| SHA-256 `10N_100E.tif` | `24000d68ce2c258282b62cd522f6d29f37b7f7b981bbc212adb7af9d2255dfde` |
| SHA-256 `00N_100E.tif` | `d7bf4c60edbaa872aa01112c1b46629b481883ff08aeb536a2f0bfa9fd617187` |

Atribusi yang diminta penyedia: *"Global peatland extent." Accessed on 22 November 2026 from Global Forest
Watch.* Sitasi sumber asli: Miettinen, J., Shi, C., Liew, S.C. (2016), *Land cover distribution in the
peatlands of Peninsular Malaysia, Sumatra and Borneo in 2015 with changes since 1990*, Global Ecology and
Conservation 6: 67–78; Gumbricht, T. dkk. (2017), *An expert system model for mapping tropical wetlands and
peatlands reveals South America as the largest contributor*, Global Change Biology 23: 3581–3599.

Cek awal: di dalam batas Riau (ADM1) terdapat ±45.900 km² piksel gambut (±51% wilayah).

## 3. Batas kabupaten versi ringan (`batas_kabupaten_riau.geojson`)

Dibuat 23 November 2026 oleh Deftrian (D10, atas persetujuan Yosafat) dengan `src/batas_ringan.py` dari berkas ADM2
yang sama dengan bagian 1 (SHA-256 tercatat di atas dan dicocokkan sebelum dipakai).

| Hal | Isi |
|---|---|
| Turunan dari | geoBoundaries gbOpen IDN ADM2 *simplified*, bagian 1 di atas |
| Isi | 12 kabupaten/kota Riau (nama pada kolom `kabupaten`, dipertahankan) |
| Perubahan | Hanya 12 kabupaten Riau; geometri disederhanakan dengan `simplify(0,003°, preserve_topology=True)` (±330 m, jauh di bawah ukuran sel 0,25°); koordinat dibulatkan ke 5 desimal |
| Ukuran | 54.667 byte (± 53 KB), jauh di bawah batas 2 MB; 2.174 titik dari 4.798 titik semula |
| Tujuan | Garis batas pada peta prioritas dan overlay SDG di `notebooks/hasil_akhir.ipynb`, supaya notebook hanya membaca folder `dataset/` |
| Lisensi | Sumber CC BY 3.0 IGO; berkas turunan ini tetap mencantumkan atribusi geoBoundaries (lihat `LISENSI.md`) dan perubahannya |

## 4. Keterbatasan

1. Peta gambut statis (kondisi sekitar 2015–2017) dan diasumsikan tetap selama 2019–2025. Gambut yang
   terdegradasi atau terbakar tetap tercatat sebagai gambut.
2. Peta gabungan memakai metode berbeda per sumber; Gumbricht dkk. memasukkan mangrove sebagai gambut,
   jadi di pesisir luas gambut bisa lebih besar dari peta resmi Kementerian Pertanian (BBSDLP).
3. Peta gambut resmi Indonesia (BBSDLP/KLHK) tidak dipakai karena tim tidak menemukan versi yang bisa
   diunduh bebas dengan lisensi yang jelas.
4. Batas ADM2 versi *simplified*; cukup untuk sel 0,25°, tidak untuk analisis tingkat desa.
5. `batas_kabupaten_riau.geojson` disederhanakan lagi dari batas itu (bagian 3): hanya untuk gambar, bukan untuk
   menghitung luas atau porsi irisan sel (itu memakai ADM2 asli di `src/build_grid.py`).
