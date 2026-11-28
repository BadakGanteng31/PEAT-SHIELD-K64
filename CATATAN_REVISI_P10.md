# Catatan serah-terima: revisi P@10 (28 November 2026)

Ditulis oleh Yosafat untuk anggota tim yang melanjutkan. Semua perubahan ada di branch **`revisi-p10`**
(belum di-merge ke `main`). Data tidak ada di git; salinannya di Google Drive (lihat bagian 6).

## 1. Ringkas

Evaluasi internal tim menghasilkan tiga poin revisi. Ketiganya sudah dikerjakan di `notebooks/hasil_akhir.ipynb`:

| Poin revisi | Yang dikerjakan |
|---|---|
| Setiap bagian teknis menjelaskan **kenapa** metodenya dipakai, dengan referensi, dan menjelaskan temuan dari output | Tiap bagian 2-7 punya blok **Mengapa metode ini**, **Referensi**, dan **Temuan**; 29 sel output punya **Penjelasan output**; daftar pustaka dari 9 menjadi 25 |
| Evaluasi pakai **P@10**, bukan AP | Metrik utama = **P@10 tanggal lengkap**; AP jadi pendukung; ditambah batas atas P@10 dan P@10 per bulan |
| Minimal **3 model** | **6 model** dibandingkan: Logistic Regression, Random Forest, XGBoost, LightGBM, XGBRanker, LGBMRanker |

Hasil utama (test 2025, P@10 tanggal lengkap): **LightGBM 0,324** (selang 95% 0,299-0,351). Model awal `xgb_d5`
0,270, baseline terbaik 0,285, batas atas 0,616. **Target mentor 0,35 belum tercapai** sebagai angka utama.

## 2. Apa itu P@10 dan kenapa tidak bisa mendekati 1

P@10 = untuk tiap tanggal, dari 10 sel dengan skor tertinggi, berapa yang benar-benar ber-hotspot dalam 7 hari ke depan;
lalu dirata-ratakan antar tanggal. "Tanggal lengkap" = hanya tanggal yang ke-109 selnya punya label.

Di musim hujan, sel yang ber-hotspot sering kurang dari 10, jadi model sempurna pun tidak bisa dapat 10/10. Karena itu
kami menghitung **batas atas** (skor = label sebenarnya): 0,616 di test. Per bulan di test 2025: Juli P@10 0,755 (batas
atas 0,997), Juni 0,573, tetapi Maret 0,090 (batas atas 0,184). Model sudah dekat batas atas di musim kebakaran;
rata-rata tahunan ditarik turun oleh bulan basah.

## 3. Hasil lengkap

| Model | P@10 validasi 2024 | P@10 test 2025 | AP validasi | AP test | Dipakai untuk |
|---|---:|---:|---:|---:|---|
| **LightGBM** | **0,299** | **0,324** | 0,394 | 0,403 | skor risiko, peta, SHAP |
| XGBoost | 0,288 | 0,305 | 0,376 | 0,395 | pembanding |
| LGBMRanker | 0,288 | 0,297 | 0,323 | 0,359 | pembanding |
| XGBRanker | 0,285 | 0,319 | 0,317 | 0,366 | pembanding |
| Random Forest | 0,284 | 0,311 | 0,364 | 0,402 | pembanding |
| Logistic Regression | 0,274 | 0,315 | 0,377 | 0,411 | pembanding |
| baseline gabungan | 0,243 | 0,285 | 0,239 | 0,300 | patokan |
| model awal `xgb_d5` (23 Nov) | - | 0,270 | 0,348 | 0,359 | diganti |

- Keenam model di atas baseline. Selisih antarmodel kecil (0,01-0,03); **kenaikan terbesar datang dari 11 fitur riwayat
  hotspot**, bukan dari jenis model.
- Dicoba tapi **tidak dipakai**: fitur kekeringan 30/60/90 hari (menurunkan P@10 validasi 0,301 → 0,292), tuning
  hyperparameter lebih jauh (selisih < 0,01), ensembel (tidak lebih baik), CatBoost (tidak bisa dipasang di Python 3.15).

## 4. File baru dan yang diubah

| File | Isi |
|---|---|
| `src/features_riwayat.py` | 11 fitur riwayat hotspot (hari sejak hotspot terakhir, laju 30/90/365 hari, bulan yang sama tahun lalu, tetangga, regional). Hanya data <= hari *t*; NaN tidak dianggap 0 |
| `src/train_p10.py` | Latih 6 model di train, pilih lewat P@10 validasi, simpan semua ke `models/p10/` (tidak ikut git) |
| `src/open_test_p10.py` | Pembuka test 2025 untuk revisi; menolak berjalan lagi; juga menulis `outputs/risk_scores.csv` |
| `tests/test_features_riwayat.py`, `tests/test_train_p10.py` | 12 tes baru (anti-bocor, aturan pilih model, penjaga test) |
| `outputs/validation_run_p10.json`, `validation_benchmark_p10.csv` | Hasil validasi resmi revisi |
| `outputs/test_run_p10.json`, `test_benchmark_p10.csv` | Hasil test resmi revisi |
| `outputs/TEST_OPENED_P10.json` | Penjaga pembukaan test revisi. **Jangan dihapus** |
| `notebooks/hasil_akhir.ipynb` | Notebook hasil akhir yang dikumpulkan (lihat bagian 5) |
| `README.md`, `requirements.txt` (+`lightgbm`), `dataset/README.md`, `dataset/kamus_kolom.md` | Disesuaikan dengan revisi |
| `tests/test_peta_sdg_mandiri.py` | Daftar isi notebook kini memuat Bagian 6b |

## 5. Isi notebook setelah revisi

| Bagian | Perubahan |
|---|---|
| 0 | Ringkasan, daftar isi (+6b), versi pustaka referensi (Python 3.15.2, lightgbm 4.7.0) |
| 2 | Alasan sel 0,25° (±28 km): resolusi ERA5, kelangkaan label (0,44% sel-hari ber-hotspot di 0,1° vs 2,12% di 0,25° vs 6,72% di 0,5°), skala patroli |
| 3 | Sel 3.2 baru: fitur riwayat + uji kebocoran |
| 5 | Ditulis ulang: 6 model, alasan membandingkan semuanya, pilih lewat P@10, baseline, batas atas, uji label diacak |
| 6 | Ditulis ulang: test revisi P@10, riwayat pembukaan test yang jujur, P@10 per bulan |
| **6b (baru)** | Tabel komparasi P@10 + AP semua model, grafik, dan **keputusan: dari 6 model, LightGBM yang dipakai** beserta alasannya |
| 7 | SHAP untuk LightGBM; TP/FP/FN = masuk/tidak masuk 10 besar per tanggal |
| 8a, 8b | Skor dari LightGBM; alasan peta memakai **kotak** (unit data asli, tidak mengarang detail, cocok dengan grid sumber, menutup wilayah tanpa celah) |
| 10-12 | Keterbatasan, kesimpulan, dan pustaka diperbarui |

Notebook sudah dijalankan dari kernel baru (sekitar 1,5 menit): **tanpa error dan tanpa PERINGATAN**, dan skornya
identik dengan `dataset/risk_scores.csv`. Seluruh `pytest`: 245 lolos.

## 6. Di mana file-nya

- **Kode dan notebook:** GitHub, branch `revisi-p10`.
- **Paket pengumpulan (notebook + dataset):** Google Drive `PEAT-SHIELD K64 > Yosafat > revisi_p10\`:
  `hasil_akhir.ipynb`, folder `dataset/` (93 MB, 13 file), dan `dataset.zip` (untuk Colab, `panel.csv` di akar zip).
- `dataset/risk_scores.csv` sekarang dari **LightGBM**, bukan `xgb_d5`; `MANIFEST.csv` memuat `batas_kabupaten_riau.geojson`.

## 7. Hal penting yang harus diketahui

1. **Test 2025 sudah dibuka dua kali**: 23 Nov (model awal) dan 28 Nov (revisi, keputusan tim setelah evaluasi internal).
   Model revisi dipilih dari validasi dan di-commit dulu (`8606204`) sebelum test dibuka. Percobaan pembukaan pertama
   berhenti karena galat teknis **sebelum** metrik dihitung; tercatat di `outputs/TEST_OPENED_P10.json`. Semua ini ditulis
   terbuka di notebook bagian 6 dan 10. **Jangan membuka test lagi** dan jangan menyetel apa pun dengan melihat test.
2. Bila ingin memperbaiki model lagi: **hanya di validasi 2024**, dan hasilnya tidak boleh dilaporkan sebagai angka test baru.
3. `python -m src.pack_dataset` menimpa `MANIFEST.csv` tanpa `batas_kabupaten_riau.geojson`; bila dijalankan ulang, tambahkan
   baris itu kembali (lihat peringatan di README).
4. Notebook butuh `lightgbm` (sudah ada di Google Colab).

## 8. Yang masih perlu dikerjakan

- [ ] Buat Pull Request `revisi-p10` → `main`: https://github.com/BadakGanteng31/PEAT-SHIELD-K64/compare/main...revisi-p10?expand=1
- [ ] Review dan merge (Deftrian, karena notebook dan model aslinya bagiannya).
- [ ] Gladi: buka `hasil_akhir.ipynb` di Google Colab dengan `dataset.zip`, lalu *Run All* (tracker S3).
- [ ] Kumpulkan notebook + folder dataset ke panitia dan simpan bukti (tracker S4).
- [ ] Perbarui tracker: catat revisi P@10 dan lokasi file di Drive.
