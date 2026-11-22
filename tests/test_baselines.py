"""Uji src/baselines.py. Data buatan kecil; tidak memakai data asli."""
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src import baselines, train
from src.baselines import (cell_frequency_scores, ecdf_rank, persistence_scores, rank_average_scores,
                           shuffled_label_scores)
from src.split import TEST_START, TRAIN_END


def tiny(grids, targets, hotspot):
    return pd.DataFrame({"grid_id": grids, "target_7d": targets, "hotspot_days_prev7": hotspot})


# train kecil: grid A (target 1,0; hotspot 2,4), grid B (target 0,0; hotspot 0,NaN)
TRAIN = tiny(["A", "A", "B", "B"], [1.0, 0.0, 0.0, 0.0], [2.0, 4.0, 0.0, np.nan])
# val kecil: A dikenal, B dikenal (hotspot NaN), C tidak ada di train
VAL = tiny(["A", "B", "C"], [1.0, 0.0, 1.0], [3.0, np.nan, 10.0])


def test_cell_frequency_from_train_only_by_hand():
    train_scores, val_scores = cell_frequency_scores(TRAIN, VAL)
    np.testing.assert_allclose(train_scores, [0.5, 0.5, 0.0, 0.0])      # A: (1+0)/2 ; B: 0
    np.testing.assert_allclose(val_scores[:2], [0.5, 0.0])


def test_cell_frequency_ignores_val_labels_but_follows_train_labels():
    base = cell_frequency_scores(TRAIN, VAL)[1]
    val_flipped = VAL.assign(target_7d=1.0 - VAL["target_7d"])
    np.testing.assert_allclose(cell_frequency_scores(TRAIN, val_flipped)[1], base)
    train_changed = TRAIN.assign(target_7d=[1.0, 1.0, 0.0, 0.0])
    assert cell_frequency_scores(train_changed, VAL)[1][0] == 1.0       # sel A berubah mengikuti train


def test_unseen_cell_gets_train_base_rate():
    # Pilihan: sel yang tidak ada di train mendapat laju positif train keseluruhan (1 dari 4 = 0,25).
    # Netral: tidak mengklaim sel itu aman (0) atau berisiko, tidak NaN, dan tidak memakai label val.
    _, val_scores = cell_frequency_scores(TRAIN, VAL)
    assert val_scores[2] == pytest.approx(0.25)
    assert not np.isnan(val_scores).any()


def test_persistence_nan_imputed_with_train_median():
    train_frame = tiny(list("AAAA"), [0.0] * 4, [0.0, 1.0, 5.0, np.nan])      # median train = 1
    val_frame = tiny(list("AAA"), [0.0] * 3, [np.nan, 6.0, 7.0])              # median val = 6,5 (tidak boleh dipakai)
    train_scores, val_scores = persistence_scores(train_frame, val_frame)
    np.testing.assert_allclose(train_scores, [0, 1, 5, 1])
    np.testing.assert_allclose(val_scores, [1, 6, 7])
    with pytest.raises(ValueError):
        persistence_scores(tiny(list("AA"), [0.0, 1.0], [np.nan, np.nan]), val_frame)


def test_ecdf_rank_by_hand():
    # referensi [0,0,1,2]: 0 -> (0+2)/2/4 ; 1 -> (2+3)/2/4 ; 2 -> (3+4)/2/4 ; di atas semua -> 1 ; di bawah -> 0
    np.testing.assert_allclose(ecdf_rank([0, 0, 1, 2], [0, 1, 2, 5, -1]), [0.25, 0.625, 0.875, 1.0, 0.0])


def test_rank_average_by_hand_uses_train_ranks():
    # Train: skor cell [.5,.5,0,0], persistence (imputasi median 2) [2,4,0,2].
    # Val: A (cell .5 -> .75 ; pers 3 -> .75) = .75 ; B (0 -> .25 ; NaN->2 -> .5) = .375 ;
    # C (tidak dikenal -> .25 -> .5 ; 10 -> 1.0) = .75
    _, val_scores = rank_average_scores(TRAIN, VAL)
    np.testing.assert_allclose(val_scores, [0.75, 0.375, 0.75])
    # peringkat dari train saja: label val tidak berpengaruh
    val_flipped = VAL.assign(target_7d=1.0 - VAL["target_7d"])
    np.testing.assert_allclose(rank_average_scores(TRAIN, val_flipped)[1], val_scores)


# ---------------------------------------------------------------- tabel buatan untuk shuffled-label dan alur penuh

def make_table(seed=3, n_grids=3):
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2019-01-01", "2025-12-31", freq="D")
    frames = []
    for g in range(n_grids):
        n = len(dates)
        soil7d = rng.uniform(0.2, 0.5, n)
        rain7d = rng.gamma(2.0, 8.0, n)
        hot7 = rng.integers(0, 5, n).astype(float)
        logit = -2.3 - 9.0 * (soil7d - 0.35) - 0.04 * (rain7d - 16) + 0.9 * hot7 + 0.4 * g
        frame = pd.DataFrame({
            "grid_id": f"riau_{7 + g:02d}_05", "date": dates,
            "tmax_c": rng.normal(31, 1.5, n), "rain_mm": rng.gamma(1.0, 5.0, n),
            "humidity_pct": rng.normal(80, 6, n), "wind_kmh": np.abs(rng.normal(8, 3, n)),
            "soil_moisture_0_7": soil7d, "soil_moisture_7_28": soil7d + 0.05,
            "rain_7d": rain7d, "rain_14d": rain7d * 1.8, "soil_moisture_7d": soil7d,
            "cdd": rng.integers(0, 15, n).astype(float), "hotspot_days_prev7": hot7,
            "season_sin": np.sin(2 * np.pi * dates.day_of_year / 365.25),
            "season_cos": np.cos(2 * np.pi * dates.day_of_year / 365.25),
            "lat_center": 0.6 + 0.25 * g, "lon_center": 101.4 + 0.25 * g,
            "target_7d": (rng.random(n) < 1 / (1 + np.exp(-logit))).astype(float),
        })
        frame.loc[frame.index[-7:], "target_7d"] = np.nan
        frame.loc[rng.random(n) < 0.03, "hotspot_days_prev7"] = np.nan
        frames.append(frame)
    return pd.concat(frames, ignore_index=True)


@pytest.fixture(scope="module")
def table():
    return make_table()


@pytest.fixture(scope="module")
def parts(table):
    from src.split import split_by_time
    p = split_by_time(table)
    return p["train"], p["val"]


def test_shuffled_label_uses_permuted_train_labels_and_never_val_labels(parts, monkeypatch):
    train_frame, val_frame = parts
    fits = []
    orig_fit = train._fit
    monkeypatch.setattr(train, "_fit", lambda p, f, feats: (fits.append(f.copy()), orig_fit(p, f, feats))[1])

    scores = shuffled_label_scores(train_frame, val_frame, n_estimators=10, n_jobs=1)
    assert len(fits) == 1
    fitted_on = fits[0]
    assert fitted_on["date"].max() <= TRAIN_END                                      # hanya train
    assert len(fitted_on) == len(train_frame)
    real = train_frame["target_7d"].to_numpy()
    used = fitted_on["target_7d"].to_numpy()
    assert np.array_equal(np.sort(real), np.sort(used))                              # permutasi label train
    assert not np.array_equal(real, used)                                            # urutannya benar-benar diacak
    # Label val tidak dibaca: kolom target val dibuang dan skor tetap sama.
    scores_no_val_labels = shuffled_label_scores(train_frame, val_frame.drop(columns="target_7d"),
                                                 n_estimators=10, n_jobs=1)
    np.testing.assert_allclose(scores, scores_no_val_labels, rtol=1e-6)
    assert len(scores) == len(val_frame)


def test_shuffled_label_is_reproducible(parts):
    train_frame, val_frame = parts
    a = shuffled_label_scores(train_frame, val_frame, n_estimators=10, n_jobs=1)
    b = shuffled_label_scores(train_frame, val_frame, n_estimators=10, n_jobs=1)
    np.testing.assert_allclose(a, b, rtol=1e-9)


def test_evaluate_baselines_sanity_and_no_2025(table, monkeypatch):
    assert table["date"].max() >= TEST_START
    fit_dates = []
    orig_fit = train._fit
    monkeypatch.setattr(train, "_fit", lambda p, f, feats: (fit_dates.append(f["date"].max()), orig_fit(p, f, feats))[1])
    result, val_rate = baselines.evaluate_baselines(table, n_estimators=10, n_jobs=1)

    assert all(d < TEST_START for d in fit_dates)
    assert list(result["model"]) == baselines.BASELINE_NAMES
    ap = result.set_index("model")["ap_val"]
    assert ap["shuffled_label_xgb_d5"] == pytest.approx(val_rate, abs=0.06)         # label diacak -> tanpa sinyal
    assert ap["persistence"] > val_rate + 0.05                                      # sinyal buatan terdeteksi
    assert ap["cell_frequency_plus_persistence"] > val_rate
    for col in ["threshold", "recall", "precision", "f2", "tn", "fp", "fn", "tp"]:
        assert col in result.columns
    assert not any("accuracy" in c.lower() for c in result.columns)


def test_run_writes_csv_and_comparison(table, tmp_path):
    csv_path = tmp_path / "model_table.csv"
    table.to_csv(csv_path, index=False)
    (tmp_path / "outputs").mkdir()
    pd.DataFrame({"model": ["dummy", "rf_d6", "xgb_d5"], "ap_val": [0.1, 0.3, 0.35],
                  "recall": [1.0, 0.7, 0.69], "precision": [0.1, 0.2, 0.24], "f2": [0.35, 0.46, 0.5]}
                 ).to_csv(tmp_path / "outputs" / "validation_benchmark.csv", index=False)

    baselines_df, comparison, val_rate, out_path = baselines.run(csv_path, tmp_path, n_estimators=10, n_jobs=1)
    assert out_path == tmp_path / "outputs" / "baseline_benchmark.csv" and out_path.exists()
    assert list(pd.read_csv(out_path)["model"]) == baselines.BASELINE_NAMES
    assert list(comparison["model"]) == baselines.DISPLAY_ORDER                     # rf_d6 tidak ikut
    assert comparison.loc[comparison["model"] == "xgb_d5", "ap_val"].iloc[0] == 0.35


def test_comparison_without_benchmark_file(tmp_path):
    frame = pd.DataFrame({"model": baselines.BASELINE_NAMES, "ap_val": 0.1, "recall": 0.5,
                          "precision": 0.2, "f2": 0.3})
    assert len(baselines.comparison_table(frame, tmp_path / "tidak_ada.csv")) == 4


def test_source_rules():
    source = Path(baselines.__file__).read_text(encoding="utf-8")
    assert "fillna(0)" not in source
    assert "accuracy" not in source.lower()
    assert "load_train_val_table" in source
