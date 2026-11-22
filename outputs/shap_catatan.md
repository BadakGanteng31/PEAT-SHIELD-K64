# Catatan SHAP — validasi 2024

**SHAP menjelaskan perilaku model, bukan sebab-akibat.** Nilai SHAP menunjukkan bagaimana model yang sudah dilatih menghitung skornya,
tidak menunjukkan apa yang menyebabkan hotspot. Skor adalah *skor risiko* (`predict_proba[:, 1]`),
bukan probabilitas terkalibrasi.

## Ringkasan
- Model: `xgb_d5`; fitur: 15; metode SHAP: shap.TreeExplainer.
- Data: validasi 2024 saja, 34293 baris; sampel acak 5000 baris (seed 42) untuk
  `shap_ringkasan.png`, `shap_penting.png`, dan `shap_penting.csv`.
- Ambang (dari `validation_run.json`): 0.4221. Pada ambang ini di val:
  TP 2309, FP 7384, FN 1059, TN 23541
  (cocok dengan `validation_run.json`: ya).
- Selisih maksimum |jumlah SHAP + nilai dasar - margin model|: 3.11e-06.
- 10 fitur teratas (rata-rata |SHAP|, log-odds): hotspot_days_prev7 (0.422), lon_center (0.407), rain_14d (0.252), lat_center (0.215), season_cos (0.179), season_sin (0.166), rain_mm (0.164), rain_7d (0.139), soil_moisture_7_28 (0.096), soil_moisture_7d (0.084).

## Cara membaca
- Satuan: log-odds (margin XGBoost). Untuk satu baris, nilai dasar + jumlah SHAP semua fitur = margin;
  skor risiko = sigmoid(margin). Nilai SHAP positif menaikkan skor baris itu relatif terhadap nilai dasar,
  negatif menurunkannya.
- `shap_ringkasan.png` (beeswarm): satu titik = satu baris; posisi horizontal = nilai SHAP; warna = nilai fitur
  asli (abu-abu = nilai kosong asli sebelum imputasi).
- `shap_penting.png` / `shap_penting.csv`: rata-rata |SHAP| per fitur (urutan pentingnya fitur bagi model, bukan arah).
- `shap_waterfall_tp/fp/fn.png`: satu kasus per jenis, dipilih deterministik: TP skor tertinggi, FP skor
  tertinggi, FN skor terendah (seri: grid_id lalu tanggal).
- TP (terdeteksi benar): `riau_01_13`, 2024-08-07, skor risiko 0.992
- FP (alarm palsu): `riau_04_12`, 2024-08-07, skor risiko 0.990
- FN (terlewat): `riau_07_10`, 2024-10-20, skor risiko 0.044
- `kasus_fp_fn.csv`: semua FP dan FN di val dengan tiga fitur ber-|SHAP| terbesar (nama, nilai asli, SHAP).

## Keterbatasan
1. **Bukan sebab-akibat.** SHAP hanya menguraikan perilaku model pada data 2024; fitur yang menaikkan skor
   tidak berarti fitur itu penyebab hotspot, dan tidak boleh dipakai untuk klaim intervensi.
2. **Fitur berkorelasi.** `rain_7d`/`rain_14d`/`rain_mm` dan `soil_moisture_0_7`/`soil_moisture_7d`/
   `soil_moisture_7_28` membawa informasi yang mirip; SHAP membagi kredit di antara mereka sehingga nilai satu
   fitur tidak bisa dibaca terpisah.
3. **lat_center / lon_center** bisa mewakili lokasi sel yang sering terdeteksi hotspot pada 2019-2023
   (identitas sel), bukan sifat fisik tempat itu.
4. **Imputasi median.** NaN diganti median train sebelum masuk model (terutama `hotspot_days_prev7` dan
   kelembapan tanah). SHAP baris-baris itu mencerminkan nilai median, bukan fakta bahwa datanya kosong.
5. **Skor risiko bukan probabilitas.** Model dilatih dengan `scale_pos_weight` dan belum dikalibrasi.
6. **Hanya validasi 2024.** Pola ini tidak otomatis berlaku untuk 2025 atau wilayah lain. Hotspot terdeteksi
   bukan kebakaran pasti; label 0 berarti tidak terdeteksi.
