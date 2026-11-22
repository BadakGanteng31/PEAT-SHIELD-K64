# D8 — Tinjauan kebocoran data (sebelum test 2025 dibuka)

Disetujui Nizham, Yosafat, dan Deftrian pada 23 November 2026.

Tinjauan ini memeriksa tujuh butir kebocoran sebelum `python -m src.open_test` dijalankan. Setiap butir
punya bukti yang bisa diulang (tes atau pemeriksaan kode). Angka di bawah dibaca dari berkas keluaran
yang sudah ada (`outputs/validation_run.json`, `outputs/baseline_benchmark.csv`), bukan dari test 2025.

## Tabel butir dan bukti

| # | Butir | Hasil | Bukti |
|---|---|---|---|
| 1 | Fitur hari t tidak memakai data setelah t | Lolos | `tests/test_features.py::test_no_future_leak_in_features`: data setelah t pada satu grid diubah ekstrem (hujan 99, tanah 0,9, hotspot 7). Fitur turunan di hari ≤ t tidak berubah; hanya `target_7d` yang boleh berubah. Rolling di `src/features.py` memakai `min_periods` penuh, sehingga jendela yang belum lengkap menjadi NaN, bukan 0. |
| 2 | Label dan embargo benar | Lolos | `tests/test_split.py` (batas tiap periode, baris embargo masuk ke tidak satu pun bagian, tidak ada tanggal di dua bagian) dan `assert_no_leakage` di `src/split.py`, yang dipanggil di setiap `split_by_time`. Gagal keras bila embargo kurang dari 7 hari atau periode tumpang tindih. Train berakhir 2023-12-24, val 2024-01-01..2024-12-24, test mulai 2025-01-01. |
| 3 | Imputasi hanya dari train | Lolos | `SimpleImputer(strategy="median")` berada di dalam `Pipeline` (`src/train.py`, fungsi `_pipeline`) sehingga median dipelajari saat `fit` pada train saja. `tests/test_train.py::test_no_2025_rows_in_fit_or_predict` memeriksa tanggal baris yang masuk `fit`. `scale_pos_weight` juga dari train (`test_scale_pos_weight_from_train_not_val`). Baseline `persistence` memakai median TRAIN untuk NaN (`tests/test_baselines.py`). |
| 4 | Threshold hanya dari validasi | Lolos | `evaluate.choose_threshold` dipanggil hanya dengan skor dan label val (`tests/test_train.py::test_threshold_computed_from_validation_only`). Nilai 0,4221174418926239 (xgb_d5) tersimpan di `outputs/validation_run.json` dan dipakai apa adanya oleh `src/open_test.py`, yang tidak memanggil `choose_threshold` pada data test (`tests/test_open_test.py::test_frozen_model_and_threshold_are_used_without_refit_or_rethreshold`). |
| 5 | Label validasi tidak bocor | Lolos | Uji label diacak (`src/baselines.py::shuffled_label_scores`): konfigurasi xgb_d5 yang sama dilatih dengan `target_7d` train diacak. AP val = 0,108 (`outputs/baseline_benchmark.csv`), mendekati prevalensi val 0,098. Tanpa sinyal asli, AP kembali ke tingkat acak; artinya tidak ada jalur label val yang masuk ke fitur. |
| 6 | Tidak ada baris ganda atau tanggal bolong | Lolos | `validate_panel` (`src/build_dataset.py`) menolak kolom wajib hilang, duplikat (`grid_id`, `date`), celah tanggal, dan hotspot negatif; dipanggil di `build_dataset` sebelum `panel.csv` ditulis. Diuji di `tests/test_build_dataset.py`. |
| 7 | Test 2025 belum terbuka | Lolos | `src/train.py::load_train_val_table` membuang baris ≥ 2025-01-01 per chunk sebelum digabung; `src/explain.py` dan `src/baselines.py` memakai fungsi yang sama (`tests/test_train.py::test_csv_loader_drops_2025_before_split`, `test_no_2025_rows_in_fit_or_predict`, `tests/test_explain.py`). `outputs/TEST_OPENED.json` belum ada dan tidak ada berkas `test_run.json`, `test_benchmark.csv`, atau `test_predictions.csv`. Latihan `--dry-run` hanya memakai val dan menulis berkas berawalan `dryrun_`. |

## Metrik yang ditetapkan sebelum test dibuka

Ditetapkan pada 23 November 2026, sebelum test dibuka. Daftar ini dikunci sebelum `python -m src.open_test`
dijalankan. Tidak ada metrik atau nilai k yang boleh ditambah, dihapus, atau diubah sesudah test dibuka (aturan
proyek nomor 2). Nilai k dan nama kolom tertulis di `src/open_test.py` (`MAIN_METRIC = "ap_tanggal_lengkap"`,
`TOP_K = 10`, `K_VALUES = (5, 10, 20, 30)`).

**Metrik utama = `ap_tanggal_lengkap`**: Average Precision pada tanggal dengan seluruh 109 sel berlabel, dengan
interval kepercayaan 95% (bootstrap antar-tanggal, 1000 kali, seed 42) untuk model. Alasannya: label negatif
dibuang di sekitar hari satelit tidak merekam sedangkan positif tetap dipertahankan, sehingga AP pada seluruh
baris optimis. Subset tanggal lengkap tidak memuat pembuangan yang tidak simetris itu.

| Peran | Metrik | Dihitung pada | Kolom / kunci |
|---|---|---|---|
| **Utama** | AP tanggal lengkap, dengan CI 95% untuk model | tanggal berlabel lengkap (109 sel) | `ap_tanggal_lengkap`, `ap_tanggal_lengkap_ci_low/high`, `metrik_utama` di `test_run.json` |
| Pendukung | AP semua baris (optimis karena label negatif dibuang di sekitar hari satelit tidak merekam), dengan CI 95% untuk model | seluruh baris test berlabel | `ap`, `ap_ci_low/high` |
| Pendukung | precision@10 dan recall@10 per tanggal, dirata-ratakan | tanggal berlabel lengkap | `precision_at_10`, `recall_at_10` |
| Pendukung | kurva precision@k dan recall@k, k = 5, 10, 20, 30 | tanggal berlabel lengkap | `precision_at_{k}`, `recall_at_{k}` |
| Pendukung | recall, precision, F2 (juga TP/FP/FN/TN) | seluruh baris test, pada threshold dari validasi | `recall`, `precision`, `f2`, `tn`, `fp`, `fn`, `tp` |
| Pembanding | precision@k dan recall@k pada semua tanggal | semua tanggal | `*_all_dates` |
| Konteks | jumlah tanggal tidak berlabel lengkap; jumlah dan persen baris positif di dalamnya | test | `label_coverage` di `test_run.json` |

Ketentuan:
- Model: xgb_d5 beku dari `validation_run.json`. Pembanding: dummy, persistence, cell_frequency, dan
  cell_frequency_plus_persistence (parameter dari train saja).
- Threshold model = threshold validasi apa adanya; threshold baseline dipilih dari skor validasi baseline itu.
- precision@k/recall@k: k sel teratas per tanggal dari 109 sel; seri di batas dihitung sebagai nilai harapan.
  recall@k hanya di tanggal yang punya positif. Tanggal berlabel lengkap = semua sel punya label.
- Interval kepercayaan 95% untuk `ap_tanggal_lengkap` dan untuk AP semua baris model: bootstrap antar-tanggal
  (resample tanggal, 1000 kali, seed 42). Untuk `ap_tanggal_lengkap`, resample dilakukan di dalam subset tanggal
  lengkap. Baseline tidak diberi interval.
- Tidak ada akurasi dan tidak ada klaim probabilitas; skor adalah skor risiko.

## Pengaman pembukaan test

- `src/open_test.py` menulis `outputs/TEST_OPENED.json` (waktu, commit git, kebersihan working tree, SHA-256
  `selected_model.joblib` dan `validation_run.json`, threshold) **sebelum** label test dibaca.
- Bila berkas itu ada, program berhenti. Tidak ada opsi `--force`.
- Model, fitur, dan threshold dibaca dari `validation_run.json` dan `selected_model.joblib`; tidak ada pelatihan
  ulang. Sebelum guard ditulis, model dicocokkan ulang dengan catatan validasi (AP dan confusion matrix val harus
  sama); bila beda, program gagal tanpa membuka test.

## Keterbatasan yang dicatat

1. **Sel yang sama ada di semua split.** Train, val, dan test memakai 109 sel gambut yang sama; yang berbeda
   hanya waktunya. Hasil test menunjukkan kemampuan memprediksi waktu depan pada sel yang sudah dikenal, bukan
   pada sel baru atau wilayah lain. Baseline `cell_frequency` (laju per sel dari train) memperlihatkan seberapa
   jauh identitas sel saja menjelaskan.
2. **Lokasi dominan di SHAP.** `lon_center` peringkat 2 (mean |SHAP| 0,4072) dan `lat_center` peringkat 4
   (0,2153) pada validasi (`outputs/shap_penting.csv`). Tanpa koordinat, model terpilih turun dari xgb_d5
   (AP val 0,3482) ke xgb_d3 (0,3187) (`outputs/validation_benchmark_no_coords.csv`). Sebagian skor berasal dari
   identitas lokasi, bukan dari cuaca. SHAP menjelaskan perilaku model, bukan sebab-akibat.
3. **37 hari outage jadi NaN.** Hari ketika arsip FIRMS kosong total (37 tanggal WIB) dibuat NaN di
   `panel.csv`, sesuai keputusan tim 22 November 2026 (`outputs/laporan_nan_panel.md`: 4.033 baris
   `hotspot_count` NaN). Akibatnya baris yang jendela t+1..t+7-nya menyentuh hari itu tidak punya label negatif
   (label negatif memerlukan jendela lengkap), sedangkan label positif tetap ada bila hotspot teramati. Pada
   validasi, 45 dari 355 tanggal hanya memuat 1–30 sel berlabel dan semuanya positif. Ini condong menaikkan
   proporsi positif dan membuat metrik per tanggal terlalu mudah di tanggal tersebut, sehingga
   `precision@10` dan `recall@10` di `open_test.py` memakai tanggal dengan sel lengkap sebagai nilai utama.
   **Pembuangan label tidak simetris.** Di sekitar hari satelit tidak merekam, label negatif dibuang (NaN) tetapi
   label positif tetap dipertahankan bila hotspot teramati di bagian jendela yang ada (`features.add_target`).
   Akibatnya AP dan precision sedikit optimis di sekitar tanggal itu: baris yang tersisa lebih banyak positif
   daripada kenyataannya. Karena itu metrik utama dipindah ke `ap_tanggal_lengkap`, AP semua baris dilaporkan sebagai pendukung, nilai precision@k/recall@k
   utama hanya memakai tanggal berlabel lengkap, dan jumlah serta persen positif di tanggal tidak lengkap
   dilaporkan (`label_coverage`). Metrik utama adalah `ap_tanggal_lengkap`; AP semua baris hanya pendukung.
   Pembanding semua tanggal tetap dicatat. Ukuran bias ini pada test tidak diketahui sebelum test dibuka.
4. **Hotspot bukan kebakaran.** Label 0 berarti tidak terdeteksi VIIRS, bukan tidak ada api. Skor adalah skor
   risiko, belum dikalibrasi, bukan probabilitas.
5. **Interval kepercayaan AP** (bootstrap antar-tanggal) tidak menangkap korelasi antar tanggal berdekatan
   (label t+1..t+7 saling tumpang tindih), sehingga kemungkinan terlalu sempit.
