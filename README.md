# PEAT-SHIELD K64

Sistem peringatan dini berbasis machine learning untuk **risiko terdeteksinya hotspot VIIRS** pada grid 0,25° di
lahan gambut Riau dalam 7 hari ke depan. Keluarannya adalah **skor risiko** per sel-hari, peta prioritas patroli, dan
penjelasan SHAP. Proyek ini tidak memprediksi luas terbakar, emisi, kerugian, atau korban.

Proyek tim tiga orang (Nizham, Yosafat, Deftrian). Aturan kerja ada di [CLAUDE.md](CLAUDE.md).

## 1. Apa yang diprediksi

- **Satuan:** satu sel grid 0,25° (109 sel gambut Riau) pada satu hari *t*, 2019-01-01 sampai 2025-12-31.
- **Target `target_7d`:** 1 bila satelit VIIRS mendeteksi minimal satu hotspot di sel itu pada *t+1 … t+7*; 0 bila
  ketujuh hari itu diketahui dan tanpa hotspot; **kosong (NaN)** bila tidak bisa dipastikan (jendela belum lengkap atau
  ada hari satelit tidak merekam). Kosong tidak pernah dianggap 0.
- **Hotspot bukan kebakaran pasti.** Hotspot adalah deteksi panas satelit. Label **0 berarti "tidak terdeteksi"**, bukan
  "tidak ada api": awan tebal dan asap bisa menutupi api, dan satelit kadang tidak merekam.
- **Keluaran:** `risk_score` = **skor risiko** untuk mengurutkan sel (bukan probabilitas, belum dikalibrasi). Dari skor itu
  dibuat peringkat harian dan kategori (peringkat 1-10 `tinggi`, 11-30 `sedang`, selebihnya `rendah`) untuk peta prioritas patroli.

## 2. Struktur repo

```
CLAUDE.md             aturan proyek, peran tim, kontrak berkas serah-terima
README.md             dokumen ini
requirements.txt      kebutuhan pustaka (bagian A untuk notebook, bagian B untuk pipeline repo)
references.md         sumber data dan kepatuhan aturan
dataset/              paket data untuk juri (panel.csv, risk_scores.csv, dll.) + README, kamus kolom, lisensi
notebooks/
  hasil_akhir.ipynb   notebook akhir mandiri (bagian 0-10); hanya butuh folder dataset/
  peta_sdg_mandiri.py sumber tunggal kode peta (8b) dan SDG (9) yang disalin ke notebook
  bagian_y6_sdg.ipynb notebook SDG awal (Yosafat)
src/                  kode: pengambilan data (fetch_*), audit, grid/panel (build_*), fitur, split, evaluasi,
                      model (train, baselines, explain), pembukaan test (open_test), skor peta (risk_scores),
                      peta (peta, sdg, batas_ringan), eksperimen stabilitas (stabilitas_seed)
tests/                tes pytest (data buatan kecil; sebagian tes dilewati bila berkas dataset/ tidak ada)
outputs/              laporan dan hasil: validation_run.json, test_run.json, baseline_benchmark.csv,
                      stabilitas_seed.csv, SHAP, peta/, tinjauan kebocoran (d8_tinjauan_kebocoran.md), dll.
data/  models/        tidak ikut git (data mentah dan olahan, model terlatih)
```

## 3. Menjalankan notebook (untuk juri)

Yang dikumpulkan: **`hasil_akhir.ipynb` + folder `dataset/`**. Tidak ada yang lain.

1. Letakkan `hasil_akhir.ipynb` **berdampingan dengan folder `dataset/`** (atau di dalam subfolder, mis. `notebooks/`,
   dengan `dataset/` di folder induknya). Sel 0.2 mencari folder `dataset/` di folder kerja lalu di folder induknya,
   dan berhenti dengan pesan jelas bila `panel.csv` tidak ada.
2. **Google Colab** (Colab tidak menerima unggah folder, jadi `dataset/` dikirim sebagai zip): kompres isi folder `dataset/`
   menjadi `dataset.zip` (pilih semua file di dalamnya lalu kompres, supaya `panel.csv` ada di akar zip), unggah `dataset.zip`
   dan notebook ini ke `/content`, jalankan sel `!unzip -qo dataset.zip -d dataset`, lalu *Runtime > Run all*. Sel 0.2 mencari
   `/content/dataset/panel.csv` (folder kerja Colab adalah `/content`), sesuai hasil unzip itu. **Tidak perlu instalasi
   tambahan**: semua pustaka yang dipakai sudah ada di Colab (`shap` bersifat opsional; bila belum ada, notebook mencoba
   memasangnya dan, bila gagal, memakai cadangan xgboost).
3. **Lokal:** pasang pustaka bagian A di `requirements.txt` (`pandas`, `numpy`, `scikit-learn`, `xgboost`, `matplotlib`),
   lalu *Run All*.

**Perkiraan waktu jalan:** sekitar **46 detik** di mesin lokal dan sekitar **197 detik** di Colab (eksekusi gladi 23 November
2026). **Lingkungan yang diuji:** Python 3.14 (lokal, pandas 3.1.1) dan Python 3.13 (Colab, pandas 2.x).

Notebook membangun fitur, label, split, model, baseline, SHAP, skor risiko, peta prioritas, dan paparan SDG langsung
dari `dataset/panel.csv` (dan, untuk bagian peta dan SDG, `risk_scores.csv`, `grid_cells_attr.csv`, dan
`batas_kabupaten_riau.geojson`). Keluaran kecil (tabel, JSON, gambar) disimpan otomatis di folder `hasil/`.
Penjelasan isi `dataset/` ada di [dataset/README.md](dataset/README.md).

## 4. Menjalankan pipeline repo dan tes dari awal

**Menyiapkan lingkungan (Windows PowerShell):**

```powershell
git clone https://github.com/BadakGanteng31/PEAT-SHIELD-K64.git "PEAT-SHIELD K64"
cd "PEAT-SHIELD K64"
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python -m ipykernel install --user --name peat-shield-k64
```

**Tes:**

```powershell
pytest -q
```

Tes memakai data buatan kecil. Tes yang membutuhkan berkas di `dataset/` (MANIFEST, hasil SDG pada data asli, dan
sejenisnya) dilewati dengan alasan jelas bila berkas itu tidak ada, karena `dataset/*.csv` dan `*.geojson` tidak ikut git.

**Pipeline** (urutan kerja Nizham → Yosafat → Deftrian; kontrak berkas di [CLAUDE.md](CLAUDE.md)). Tahap awal membutuhkan
data mentah yang tidak ikut git (arsip FIRMS di `data/raw/firms/`, tile gambut) dari Drive tim:

```powershell
# Nizham: data mentah dan audit
python -m src.fetch_firms        # data/interim/firms_grid_daily.csv
python -m src.fetch_weather      # data/interim/weather_grid_daily.csv
python -m src.audit_data         # outputs/audit_data.md
# Yosafat: geospasial, panel, dataset, peta
python -m src.fetch_geo          # batas kabupaten dan peta gambut
python -m src.build_grid         # data/processed/grid_cells_attr.csv, grid_riau_gambut.geojson
python -m src.build_dataset      # data/processed/panel.csv
python -m src.batas_ringan       # dataset/batas_kabupaten_riau.geojson
python -m src.pack_dataset --with-interim
python -m src.peta               # outputs/peta/
# Deftrian: fitur, model, SHAP
python -c "from src.features import build_model_table; build_model_table('data/processed/panel.csv', 'data/processed/model_table.csv')"
python -m src.train              # validasi 2024: kandidat, model terpilih, threshold
python -m src.baselines          # baseline dan uji label diacak
python -m src.explain            # SHAP pada validasi
python -m src.stabilitas_seed    # stabilitas antar seed (hanya validasi)
python -m src.open_test --dry-run   # latihan memakai validasi sebagai pengganti test
python -m src.risk_scores        # skor semua sel-hari; hanya jalan sesudah test dibuka
# Revisi P@10 (28 Nov 2026): fitur riwayat + 6 model, dipilih lewat P@10 validasi
python -m src.train_p10          # validasi 2024; model beku di models/p10/, hasil di outputs/validation_run_p10.json
python -m src.open_test_p10      # test 2025 revisi (sudah dibuka; menolak berjalan lagi) + outputs/risk_scores.csv
```

> **Peringatan:** jangan menjalankan `python -m src.pack_dataset` pada `dataset/` yang sudah final. Skrip itu menimpa
> `dataset/MANIFEST.csv` tanpa `batas_kabupaten_riau.geojson` dan menyalin ulang berkas dari `data/processed/` (termasuk
> `model_table.csv` bila ada, padahal berkas itu sengaja tidak disertakan di paket juri). Jalankan hanya pada folder `dataset/`
> kosong atau salinan, lalu periksa hasilnya.

**Lompat langsung dari `panel.csv`:** tanpa data mentah, salin `dataset/panel.csv` ke `data/processed/panel.csv` lalu jalankan
tahap Deftrian di atas.

**Test 2025 sudah dibuka satu kali** (`outputs/TEST_OPENED.json` ada; hasilnya di `outputs/test_run.json`). `python -m src.open_test`
tanpa `--dry-run` menolak berjalan lagi dan tidak punya opsi paksa. Jangan menghapus berkas itu untuk "mencoba lagi".
Untuk revisi P@10, test dibuka **sekali lagi** (keputusan tim 28 November 2026, setelah evaluasi internal) dengan penjaga
`outputs/TEST_OPENED_P10.json`; `python -m src.open_test_p10` juga menolak berjalan lagi.

## 5. Aturan proyek (ringkas)

- **Split waktu dengan embargo 7 hari:** train 2019-2023, validasi 2024, test 2025. Label memakai *t+1 … t+7*, jadi baris
  di 7 hari terakhir sebelum tiap batas dibuang.
- **Test 2025 dibuka sekali saja** (pengecualian tercatat: dibuka sekali lagi untuk revisi P@10 pada 28 November 2026,
  lihat `outputs/TEST_OPENED_P10.json`). Model dipilih hanya dari validasi 2024; tidak ada penyetelan memakai test.
- **NaN bukan 0.** Tidak ada `fillna(0)`; hujan kosong bukan hari kering, dan hotspot kosong (satelit tidak merekam) bukan
  "tidak ada hotspot".
- **Skor risiko, bukan probabilitas.** Skor belum dikalibrasi; yang dipakai untuk peta adalah peringkat harian.
- Fitur di hari *t* hanya memakai data sampai *t*; hari tanpa hotspot tetap masuk sebagai 0; cuaca diambil per pusat sel.
- Tanpa klaim rupiah, emisi (CO2/PM2,5), luas terbakar, atau korban.

## 6. Hasil ringkas

### Revisi P@10 (28 November 2026) — hasil resmi

Setelah evaluasi internal tim, metrik utama diganti menjadi **P@10 pada tanggal berlabel lengkap** (dari 10 sel dengan skor tertinggi
per tanggal, berapa yang benar-benar ber-hotspot pada *t+1 … t+7*), model diperluas menjadi enam kandidat, dan ditambahkan
11 fitur riwayat hotspot (`src/features_riwayat.py`, hanya data sampai *t*). Model dipilih hanya dari P@10 validasi 2024.
Angka dibaca dari `outputs/validation_run_p10.json`, `outputs/validation_benchmark_p10.csv`, `outputs/test_run_p10.json`,
dan `outputs/test_benchmark_p10.csv`.

| Model | P@10 validasi 2024 | P@10 test 2025 | P@10 test, semua tanggal | AP test |
|---|---:|---:|---:|---:|
| **LightGBM (terpilih)** | **0,299** | **0,324** (IK 95% 0,299-0,351) | 0,337 | 0,403 |
| XGBRanker | 0,285 | 0,319 | 0,332 | 0,366 |
| Logistic Regression | 0,274 | 0,315 | 0,328 | 0,411 |
| Random Forest | 0,284 | 0,311 | 0,325 | 0,402 |
| XGBoost | 0,288 | 0,305 | 0,319 | 0,395 |
| LGBMRanker | 0,288 | 0,297 | 0,311 | 0,359 |
| baseline gabungan (laju sel + persistensi) | 0,243 | 0,285 | 0,299 | 0,300 |
| model awal `xgb_d5` (23 Nov) | 0,250* | 0,270 | 0,285 | 0,349** |
| batas atas (skor = label) | 0,630 | 0,616 | 0,623 | - |

\*P@10 validasi XGBoost kedalaman 5 dengan 15 fitur awal, dihitung ulang dalam eksperimen revisi (konfigurasi setara, bukan berkas model 23 Nov). \*\*AP tanggal lengkap.

Keenam model di atas baseline; kenaikan terbesar datang dari fitur riwayat hotspot. Target 0,35 belum tercapai sebagai angka
utama, tetapi batas atas selang kepercayaannya menyentuh 0,351. Batas atas P@10 hanya 0,616 karena pada tanggal musim hujan
sel ber-hotspot sering kurang dari 10. Rincian, alasan metode, referensi, dan temuan per bagian ada di
`notebooks/hasil_akhir.ipynb`.

### Versi awal (23 November 2026, metrik AP)

Semua angka di bawah dibaca dari `outputs/validation_run.json`, `outputs/baseline_benchmark.csv`, `outputs/test_run.json`,
dan `outputs/stabilitas_seed.csv`. Metrik utama adalah **Average Precision (AP)**; dasar pembandingnya adalah
prevalensi (AP sebuah penebak acak): 0,098 di validasi dan 0,088 di test (tanggal berlabel lengkap).

#### Validasi 2024 (pemilihan model dan threshold)

| Model | AP validasi |
|---|---|
| **xgb_d5 (terpilih)** | **0,348** |
| xgb_d3 | 0,347 |
| rf_d6 | 0,318 |
| rf_d12 | 0,315 |
| baseline gabungan (laju historis sel + riwayat hotspot 7 hari) | 0,239 |
| baseline `cell_frequency` | 0,191 |
| baseline `persistence` | 0,177 |
| label diacak (uji kewarasan) | 0,108 (prevalensi 0,098) |

Threshold dipilih dari validasi (memaksimalkan F2): **0,4221**; di validasi recall 0,686,
precision 0,238, F2 0,498. Selisih xgb_d5 dan xgb_d3 (0,0012) jauh lebih kecil
daripada variasi antar seed (lihat di bawah), jadi keduanya praktis seri.

#### Test 2025 (dibuka sekali; model dan threshold beku dari validasi)

Metrik utama: **AP pada tanggal berlabel lengkap = 0,349**, selang kepercayaan 95% (bootstrap antar-tanggal)
**[0,306; 0,389]**, dibanding prevalensi 0,088. AP semua baris
(0,359) hanya pendukung dan sedikit optimis (lihat keterbatasan). Pada threshold validasi:
recall 0,790, precision 0,187, F2 0,480
(TP 2.728, FP 11.893, FN 726).

| Model | AP tanggal lengkap | AP semua baris | P@5 | P@10 | R@10 | P@20 | R@20 | P@30 | R@30 |
|---|---|---|---|---|---|---|---|---|---|
| **xgb_d5** | 0,349 | 0,359 | 0,324 | 0,270 | 0,325 | 0,225 | 0,501 | 0,196 | 0,647 |
| baseline gabungan | 0,290 | 0,300 | 0,338 | 0,285 | 0,343 | 0,223 | 0,501 | 0,192 | 0,613 |
| baseline `persistence` | 0,233 | 0,242 | 0,296 | 0,244 | 0,253 | 0,184 | 0,357 | 0,149 | 0,435 |
| baseline `cell_frequency` | 0,190 | 0,195 | 0,251 | 0,230 | 0,270 | 0,182 | 0,416 | 0,164 | 0,535 |
| dummy (prevalensi) | 0,088 | 0,090 | 0,088 | 0,088 | 0,092 | 0,088 | 0,183 | 0,088 | 0,275 |

P@k dan R@k: ketepatan dan cakupan k sel teratas per tanggal (pada tanggal berlabel lengkap).

**Pembacaan jujur:** AP model (0,349) di atas prevalensi (0,088); selang kepercayaan 95%-nya tidak
mencakup prevalensi. Terhadap baseline tidak ada uji berpasangan, jadi selisih dengan baseline gabungan (AP tanggal lengkap
0,349 lawan 0,290) dilaporkan apa adanya, tanpa klaim signifikansi.
Di peringkat teratas per tanggal, baseline gabungan yang sangat sederhana **setara atau sedikit lebih tinggi** pada top-5 dan
top-10 (P@10 0,285 lawan 0,270; R@10 0,343 lawan 0,325). Pada top-20 kedua model praktis
sama (P@20 0,225 lawan 0,223; R@20 0,501 lawan 0,501), dan pada top-30 model sedikit lebih tinggi
(P@30 0,196 lawan 0,192; R@30 0,647 lawan 0,613). Selisih-selisih kecil itu tidak diuji, jadi kami tidak
mengklaim satu pun lebih baik pada top-k. Pada test, recall di threshold validasi naik
(0,686 → 0,790) dan precision turun (0,238 → 0,187): threshold bergeser antar tahun, sehingga
**peta memakai peringkat harian, bukan ambang skor**.

#### Stabilitas antar seed (validasi 2024 saja)

Model xgb_d5 dilatih ulang dengan 5 seed (42, 7, 123, 2024, 31337):

- AP validasi semua baris berkisar **0,3482-0,3530**
  (rentang sekitar 0,005); AP tanggal lengkap 0,2779-0,2826.
- Antar pasangan seed: rata-rata tumpang tindih top-10 harian **0,87** (sekitar
  **8,7 dari 10** sel teratas sama), peringkat sel-hari identik hanya
  10,8%, dan kategori sama 92,4%.

Artinya model yang setara pada metrik agregat tidak memberi skor yang identik per sel-hari; jangan membaca peringkat satu
sel pada satu hari sebagai nilai pasti, terutama di sekitar batas peringkat 10 dan 30.

#### Keterbatasan

- **Label dibuang tidak simetris:** di sekitar hari satelit tidak merekam, label negatif dibuang (NaN) tetapi label positif tetap
  ada. Di test, 7 dari 358 tanggal tidak berlabel lengkap dan seluruh barisnya positif
  (95 positif, 2,8% dari semua positif). AP semua baris karena itu
  sedikit optimis, sehingga metrik utamanya AP tanggal lengkap.
- **Hotspot bukan api:** awan dan asap bisa menyembunyikan api; 37 tanggal satelit tidak merekam dijadikan NaN.
- **Sel yang sama di semua split, dan lokasi dominan di SHAP:** koordinat sel termasuk fitur terpenting, jadi sebagian skor mencerminkan
  identitas lokasi, bukan cuaca; evaluasi mengukur prediksi ke waktu depan pada sel yang sudah dikenal, bukan ke wilayah baru.
- **Skor belum dikalibrasi** dan threshold bergeser antar tahun (lihat di atas); alarm palsu banyak (precision test 0,19).
- **Cuaca adalah reanalisis** pada satu titik per sel, bukan stasiun; peta gambut statis (sekitar 2015-2017).
- **Produksi data S-NPP dihentikan NASA pada 2 November 2026.** Data historis tidak terpengaruh, tetapi pemakaian operasional ke
  depan membutuhkan sensor pengganti (misalnya NOAA-20/21) dan pengujian ulang model pada data sensor itu.
- Rincian lengkap: bagian 10 notebook dan [outputs/d8_tinjauan_kebocoran.md](outputs/d8_tinjauan_kebocoran.md).

## 7. Catatan reproduksibilitas

Notebook melatih ulang model di mesin Anda. Di versi Python atau pustaka lain (atau seed lain) hasilnya model yang **setara,
bukan identik**: angka agregat seperti AP hanya bergeser sedikit, tetapi **skor dan peringkat per sel-hari dapat bergeser**
(lihat stabilitas antar seed di atas). **Angka resmi adalah eksekusi referensi**: `outputs/test_run.json` dan
`outputs/validation_run.json`, yang juga dibekukan di `dataset/risk_scores.csv`. Peta dan paparan SDG di notebook selalu memakai
`dataset/risk_scores.csv`, bukan skor hasil latih ulang. Bila hasil latih ulang berbeda dari angka referensi, notebook mencetak
`PERINGATAN` beserta selisihnya lalu melanjutkan; pemeriksaan integritas data dan aturan proyek (embargo, kebocoran, NaN) tetap
menghentikan notebook bila gagal.

## 8. Tim

| Orang | Peran |
|---|---|
| Nizham | Data mentah dan audit (`data/raw/`, `firms_grid_daily.csv`, `weather_grid_daily.csv`, `audit_data.md`) |
| Yosafat | Geospasial, panel, dataset, peta (grid, `panel.csv`, `dataset/`, peta) |
| Deftrian | Fitur, model, SHAP, notebook (`model_table.csv`, `risk_scores.csv`, `notebooks/`, kode fitur/model/SHAP) |

## 9. Lisensi dan sumber data

Lisensi dataset turunan, lisensi tiap sumber (NASA FIRMS, Open-Meteo/Copernicus, geoBoundaries, Global Forest Watch),
atribusi yang wajib dicantumkan, dan sitasi ada di [dataset/LISENSI.md](dataset/LISENSI.md). Rincian sumber geospasial:
[dataset/sumber_geospasial.md](dataset/sumber_geospasial.md); kamus kolom: [dataset/kamus_kolom.md](dataset/kamus_kolom.md).
