"""Metrik evaluasi dan pemilihan threshold.

Kelas positif langka, jadi metrik utama: Average Precision (AP), recall, precision, F2,
confusion matrix, dan Brier. Rasio prediksi benar terhadap semua baris tidak dipakai karena
menyesatkan pada kelas yang timpang.

Prediksi positif bila score >= threshold.
"""
import numpy as np
from sklearn.metrics import average_precision_score

BETA = 2.0


def _check_inputs(y_true, score):
    y = np.asarray(y_true)
    s = np.asarray(score, dtype=float)
    if y.ndim != 1 or s.ndim != 1 or len(y) != len(s):
        raise ValueError(f"y_true dan score harus 1 dimensi dan sama panjang ({y.shape} vs {s.shape}).")
    if len(y) == 0:
        raise ValueError("Data kosong.")
    if np.isnan(s).any():
        raise ValueError("score berisi NaN; NaN tidak boleh dianggap 0.")
    y = y.astype(float)
    if np.isnan(y).any() or not np.isin(y, (0.0, 1.0)).all():
        raise ValueError("y_true harus 0/1 tanpa NaN.")
    return y.astype(int), s


def _ratio(numerator, denominator):
    """numerator / denominator; 0.0 bila penyebut 0 (tanpa warning)."""
    return float(numerator / denominator) if denominator > 0 else 0.0


def compute_metrics(y_true, score, threshold):
    """Metrik pada `threshold` (wajib diberikan). Prediksi positif bila score >= threshold.

    - average_precision tidak bergantung threshold; NaN bila y_true tanpa kelas positif.
    - precision / recall / f2 bernilai 0.0 bila penyebutnya 0 (mis. tidak ada prediksi positif).
    - brier dihitung dari skor mentah. Skor model belum dikalibrasi, jadi Brier hanya indikatif
      (bukan ukuran kualitas probabilitas). NaN bila ada skor di luar [0, 1].
    """
    y, s = _check_inputs(y_true, score)
    pred = s >= threshold

    tp = int(np.sum(pred & (y == 1)))
    fp = int(np.sum(pred & (y == 0)))
    fn = int(np.sum(~pred & (y == 1)))
    tn = int(np.sum(~pred & (y == 0)))
    n_positive = int(y.sum())

    if n_positive > 0:
        average_precision = float(average_precision_score(y, s))
    else:
        average_precision = float("nan")
    brier = float(np.mean((s - y) ** 2)) if ((s >= 0) & (s <= 1)).all() else float("nan")

    return {
        "average_precision": average_precision,
        "recall": _ratio(tp, tp + fn),
        "precision": _ratio(tp, tp + fp),
        "f2": _ratio((1 + BETA ** 2) * tp, (1 + BETA ** 2) * tp + BETA ** 2 * fn + fp),
        "tn": tn, "fp": fp, "fn": fn, "tp": tp,
        "brier": brier,
        "threshold": float(threshold),
        "n": int(len(y)),
        "n_positive": n_positive,
    }


def choose_threshold(y_val, score_val):
    """Ambang yang memaksimalkan F2, dipilih dari nilai skor unik. Seri -> ambang terbesar.

    HANYA BOLEH dipanggil dengan data VALIDASI (2024). Ambang yang terpilih dipakai apa adanya
    di test; jangan pernah memilih ambang dari data test.

    Raise ValueError bila y_val tidak punya kelas positif.
    """
    y, s = _check_inputs(y_val, score_val)
    n_positive = int(y.sum())
    if n_positive == 0:
        raise ValueError("y_val tidak punya kelas positif; ambang tidak bisa dipilih.")

    order = np.argsort(-s, kind="stable")
    s_sorted, y_sorted = s[order], y[order]
    last_of_value = np.flatnonzero(np.r_[s_sorted[1:] != s_sorted[:-1], True])
    tp = np.cumsum(y_sorted)[last_of_value]
    fp = np.cumsum(1 - y_sorted)[last_of_value]
    fn = n_positive - tp
    f2 = (1 + BETA ** 2) * tp / ((1 + BETA ** 2) * tp + BETA ** 2 * fn + fp)  # penyebut > 0

    # Kandidat menurun dari skor terbesar; argmax mengambil kemunculan pertama = ambang terbesar.
    return float(s_sorted[last_of_value][int(np.argmax(f2))])
