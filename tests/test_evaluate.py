"""Uji src/evaluate.py. Larik kecil buatan; jawaban dihitung tangan."""
import warnings
from pathlib import Path

import numpy as np
import pytest

from src import evaluate
from src.evaluate import choose_threshold, compute_metrics

# 8 baris: 3 positif, 5 negatif.
Y = np.array([1, 1, 1, 0, 0, 0, 0, 0])
S = np.array([0.9, 0.8, 0.3, 0.7, 0.2, 0.1, 0.1, 0.05])


def test_metrics_threshold_050():
    m = compute_metrics(Y, S, 0.5)
    # prediksi positif: 0.9, 0.8, 0.7 -> tp=2 (0.9, 0.8), fp=1 (0.7), fn=1 (0.3), tn=4
    assert (m["tp"], m["fp"], m["fn"], m["tn"]) == (2, 1, 1, 4)
    assert m["recall"] == pytest.approx(2 / 3)
    assert m["precision"] == pytest.approx(2 / 3)
    assert m["f2"] == pytest.approx(10 / 15)            # 5*2 / (5*2 + 4*1 + 1)
    assert (m["n"], m["n_positive"]) == (8, 3)


def test_metrics_threshold_025():
    m = compute_metrics(Y, S, 0.25)
    # prediksi positif: 0.9, 0.8, 0.7, 0.3 -> tp=3, fp=1, fn=0, tn=4
    assert (m["tp"], m["fp"], m["fn"], m["tn"]) == (3, 1, 0, 4)
    assert m["recall"] == 1.0
    assert m["precision"] == pytest.approx(0.75)
    assert m["f2"] == pytest.approx(15 / 16)            # 5*3 / (5*3 + 0 + 1)


def test_threshold_is_inclusive():
    m = compute_metrics(Y, S, 0.3)                      # skor 0.3 persis di ambang -> positif
    assert m["tp"] == 3


def test_average_precision_and_brier_by_hand():
    m = compute_metrics(Y, S, 0.5)
    # urut skor: 0.9(1) 0.8(1) 0.7(0) 0.3(1) ... -> presisi di tiap positif 1/1, 2/2, 3/4
    assert m["average_precision"] == pytest.approx((1 + 1 + 0.75) / 3)
    # kuadrat selisih: .01 .04 .49 | .49 .04 .01 .01 .0025 -> jumlah 1.0925 / 8
    assert m["brier"] == pytest.approx(1.0925 / 8)
    # AP tidak bergantung threshold
    assert compute_metrics(Y, S, 0.95)["average_precision"] == m["average_precision"]


def test_no_positive_predictions_no_warning():
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        m = compute_metrics(Y, S, 0.95)
    assert (m["tp"], m["fp"], m["fn"], m["tn"]) == (0, 0, 3, 5)
    assert m["precision"] == 0.0 and m["recall"] == 0.0 and m["f2"] == 0.0


def test_no_positive_labels_no_warning():
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        m = compute_metrics([0, 0, 0], [0.1, 0.2, 0.3], 0.15)
    assert m["n_positive"] == 0
    assert np.isnan(m["average_precision"])            # tidak bisa dihitung, bukan 0
    assert m["recall"] == 0.0 and m["f2"] == 0.0
    assert (m["fp"], m["tn"]) == (2, 1)


def test_threshold_is_required():
    with pytest.raises(TypeError):
        compute_metrics(Y, S)


def test_brier_nan_for_scores_outside_unit_interval():
    m = compute_metrics([1, 0], [2.5, -1.0], 0.0)
    assert np.isnan(m["brier"])


def test_invalid_inputs_raise():
    with pytest.raises(ValueError):
        compute_metrics([1, 0], [0.5, np.nan], 0.5)    # skor NaN bukan 0
    with pytest.raises(ValueError):
        compute_metrics([1, np.nan], [0.5, 0.4], 0.5)
    with pytest.raises(ValueError):
        compute_metrics([1, 0, 1], [0.5, 0.4], 0.5)
    with pytest.raises(ValueError):
        compute_metrics([2, 0], [0.5, 0.4], 0.5)


def test_choose_threshold_small_example():
    y = [1, 1, 0, 1, 0, 0]
    score = [0.9, 0.8, 0.7, 0.4, 0.3, 0.1]
    # F2 per ambang (P=3): 0.9 -> 5/13 ; 0.8 -> 10/14 ; 0.7 -> 10/15 ; 0.4 -> 15/16 ;
    # 0.3 -> 15/17 ; 0.1 -> 15/18. Terbaik: 0.4
    assert choose_threshold(y, score) == 0.4


def test_choose_threshold_ties_pick_largest():
    # 5 positif, 5 negatif. Ambang 0.6: tp=4, fp=0 -> F2 = 20/24.
    # Ambang 0.2: tp=5, fp=5 -> F2 = 25/30 = 20/24. Seri -> ambang terbesar (0.6).
    y = [1, 1, 1, 1, 0, 0, 0, 0, 0, 1]
    score = [0.9, 0.8, 0.7, 0.6, 0.5, 0.45, 0.4, 0.35, 0.3, 0.2]
    assert choose_threshold(y, score) == 0.6


def test_choose_threshold_handles_tied_scores():
    # Dua skor sama (0.5) dengan label berbeda tidak boleh dipisah.
    y = [1, 0, 1, 0]
    score = [0.9, 0.5, 0.5, 0.1]
    # 0.9: tp1 fp0 fn1 -> 5/9 ; 0.5: tp2 fp1 fn0 -> 10/11 ; 0.1: tp2 fp2 -> 10/12
    assert choose_threshold(y, score) == 0.5


def test_choose_threshold_requires_positive_class():
    with pytest.raises(ValueError, match="positif"):
        choose_threshold([0, 0, 0], [0.1, 0.2, 0.3])


def test_choose_threshold_rejects_nan_scores():
    with pytest.raises(ValueError):
        choose_threshold([1, 0], [0.5, np.nan])


def test_chosen_threshold_feeds_compute_metrics():
    y = [1, 1, 0, 1, 0, 0]
    score = [0.9, 0.8, 0.7, 0.4, 0.3, 0.1]
    m = compute_metrics(y, score, choose_threshold(y, score))
    assert m["f2"] == pytest.approx(15 / 16)


def test_no_accuracy_metric():
    keys = compute_metrics(Y, S, 0.5).keys()
    assert not any("accuracy" in k.lower() for k in keys)
    assert "accuracy" not in Path(evaluate.__file__).read_text(encoding="utf-8").lower()
