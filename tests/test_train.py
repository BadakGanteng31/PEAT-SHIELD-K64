"""Uji src/train.py (fase validasi). Tabel buatan di dalam tes; tidak memakai data asli."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src import evaluate, features, train
from src.split import TEST_START, TRAIN_END, VAL_END

N_EST = 15  # pohon sedikit supaya cepat


def make_table(seed=0, n_grids=4):
    """Harian 2019-01-01..2025-12-31, beberapa grid, sinyal sederhana: kering + riwayat hotspot -> target.

    Laju positif 2024 sengaja lebih rendah daripada train supaya rasio neg/pos train != val.
    """
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2019-01-01", "2025-12-31", freq="D")
    frames = []
    for g in range(n_grids):
        n = len(dates)
        soil7d = rng.uniform(0.2, 0.5, n)
        rain7d = rng.gamma(2.0, 8.0, n)
        hot7 = rng.integers(0, 4, n).astype(float)
        logit = -2.0 - 9.0 * (soil7d - 0.35) - 0.04 * (rain7d - 16) + 0.5 * hot7
        logit = logit - np.where(dates.year == 2024, 1.2, 0.0)
        target = (rng.random(n) < 1 / (1 + np.exp(-logit))).astype(float)
        frame = pd.DataFrame({
            "grid_id": f"riau_{7 + g:02d}_05", "date": dates,
            "tmax_c": rng.normal(31, 1.5, n), "rain_mm": rng.gamma(1.0, 5.0, n),
            "humidity_pct": rng.normal(80, 6, n), "wind_kmh": np.abs(rng.normal(8, 3, n)),
            "soil_moisture_0_7": soil7d + rng.normal(0, 0.02, n),
            "soil_moisture_7_28": soil7d + 0.05, "rain_7d": rain7d, "rain_14d": rain7d * 1.8,
            "soil_moisture_7d": soil7d, "cdd": rng.integers(0, 15, n).astype(float),
            "hotspot_days_prev7": hot7,
            "season_sin": np.sin(2 * np.pi * dates.day_of_year / 365.25),
            "season_cos": np.cos(2 * np.pi * dates.day_of_year / 365.25),
            "lat_center": 0.6 + 0.25 * g, "lon_center": 101.4 + 0.25 * g,
            "peat_fraction": 0.5, "kabupaten": "UJI", "target_7d": target,
        })
        frame.loc[frame.index[-7:], "target_7d"] = np.nan        # 7 hari terakhir tanpa label
        frame.loc[rng.random(n) < 0.03, "soil_moisture_7d"] = np.nan   # NaN fitur ditangani imputer
        frames.append(frame)
    return pd.concat(frames, ignore_index=True)


@pytest.fixture(scope="module")
def table():
    return make_table()


@pytest.fixture(scope="module")
def spied(table):
    """Satu kali jalan dengan mata-mata di _fit, _score, dan choose_threshold."""
    log = {"fit": [], "score": [], "threshold": []}
    orig_fit, orig_score, orig_choose = train._fit, train._score, evaluate.choose_threshold

    def spy_fit(pipe, frame, feats):
        log["fit"].append((frame["date"].min(), frame["date"].max(), list(feats), len(frame)))
        return orig_fit(pipe, frame, feats)

    def spy_score(pipe, frame, feats):
        log["score"].append((frame["date"].min(), frame["date"].max(), list(feats), len(frame)))
        return orig_score(pipe, frame, feats)

    def spy_choose(y, score):
        log["threshold"].append((np.asarray(y).copy(), np.asarray(score).copy()))
        return orig_choose(y, score)

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(train, "_fit", spy_fit)
        mp.setattr(train, "_score", spy_score)
        mp.setattr(evaluate, "choose_threshold", spy_choose)
        fitted = train.fit_and_evaluate(table, n_estimators=N_EST)
    return fitted, log


# (a) tidak ada baris 2025 yang masuk fit maupun predict
def test_no_2025_rows_in_fit_or_predict(table, spied):
    assert table["date"].max() >= TEST_START                    # tabel uji memang memuat 2025
    _, log = spied
    assert len(log["fit"]) == 5 and len(log["score"]) == 10     # 5 kandidat x (train, val)
    for first, last, _, _ in log["fit"]:
        assert last <= TRAIN_END                                 # fit hanya train
    for first, last, _, _ in log["score"]:
        assert last < TEST_START and last <= VAL_END


def test_csv_loader_drops_2025_before_split(table, tmp_path):
    path = tmp_path / "model_table.csv"
    table.to_csv(path, index=False)
    loaded = train.load_train_val_table(path)
    assert loaded["date"].max() < TEST_START
    assert len(loaded) == int((table["date"] < TEST_START).sum())


# (b) AP dummy ~ proporsi positif validasi
def test_dummy_ap_equals_val_positive_rate(spied):
    result = spied[0]["result"]
    assert result["candidates"]["dummy"]["metrics"]["average_precision"] == pytest.approx(
        result["data"]["val"]["positive_rate"], abs=1e-6)


# (c) model terpilih = AP val tertinggi, dummy tidak pernah terpilih
def test_selected_is_best_ap_val_and_never_dummy(spied):
    result = spied[0]["result"]
    ap = {n: c["metrics"]["average_precision"] for n, c in result["candidates"].items()}
    assert result["selected_model"] != "dummy"
    best_non_dummy = max(v for n, v in ap.items() if n != "dummy")
    assert ap[result["selected_model"]] == best_non_dummy
    assert result["selected_ap_val_minus_dummy"] == pytest.approx(best_non_dummy - ap["dummy"])
    assert result["selected_ap_val_minus_dummy"] > 0           # sinyal buatan harus terdeteksi


def test_select_model_rules():
    rows = [{"name": "dummy", "max_depth": 0, "ap_val": 0.99},     # dummy tertinggi -> tetap tidak boleh
            {"name": "rf_d12", "max_depth": 12, "ap_val": 0.40},
            {"name": "xgb_d3", "max_depth": 3, "ap_val": 0.40},    # seri -> depth lebih kecil
            {"name": "rf_d6", "max_depth": 6, "ap_val": 0.30}]
    assert train.select_model(rows) == "xgb_d3"
    rows[2]["ap_val"] = 0.35
    assert train.select_model(rows) == "rf_d12"
    with pytest.raises(ValueError):
        train.select_model(rows[:1])


# (d) threshold dari data validasi saja
def test_threshold_computed_from_validation_only(table, spied):
    fitted, log = spied
    val_n = fitted["result"]["data"]["val"]["n_rows"]
    assert len(log["threshold"]) == 5
    expected_y = fitted["val_predictions"]["target_7d"].to_numpy()
    for y, score in log["threshold"]:
        assert len(y) == len(score) == val_n
        assert np.array_equal(y, expected_y)                     # label val, bukan train
    preds = fitted["val_predictions"]
    assert fitted["result"]["threshold"] == evaluate.choose_threshold(preds["target_7d"], preds["risk_score"])


# (e) isi validation_run.json
def test_run_json_keys_and_no_accuracy(spied, tmp_path):
    fitted, _ = spied
    paths = train.write_outputs(fitted, out_root=tmp_path)
    text = paths["run_json"].read_text(encoding="utf-8")
    assert "accuracy" not in text.lower()
    data = json.loads(text)
    for key in ["features", "candidates", "selected_model", "threshold", "data", "seed", "versions",
                "runtime_seconds"]:
        assert key in data, key
    assert set(data["candidates"]) == {"dummy", "rf_d6", "rf_d12", "xgb_d3", "xgb_d5"}
    for cand in data["candidates"].values():
        assert "params" in cand and "metrics" in cand and "ap_train" in cand
        for k in ["average_precision", "recall", "precision", "f2", "tn", "fp", "fn", "tp", "brier"]:
            assert k in cand["metrics"], k
    for split in ("train", "val"):
        for k in ["n_rows", "positive_rate", "date_min", "date_max"]:
            assert k in data["data"][split]
    assert set(data["versions"]) >= {"pandas", "scikit-learn", "xgboost"}
    assert data["seed"] == 42
    # file lain
    bench = pd.read_csv(paths["benchmark_csv"])
    assert len(bench) == 5 and bench["selected"].sum() == 1
    assert not any("accuracy" in c.lower() for c in bench.columns)
    preds = pd.read_csv(paths["val_predictions"])
    assert list(preds.columns) == ["grid_id", "date", "lat_center", "lon_center", "risk_score", "target_7d"]
    assert preds["date"].max() <= str(VAL_END.date())
    assert paths["model"].exists()
    assert paths["run_json"].parent == tmp_path / "outputs"


# (f) hasil sama untuk dua kali jalan
def assert_same(a, b, path="result"):
    """Sama persis untuk teks/bilangan bulat/daftar; bilangan desimal dengan toleransi 1e-9.

    Toleransi perlu karena RandomForest dengan n_jobs=-1 menjumlah prediksi pohon dalam urutan
    thread yang tidak tetap, sehingga digit terakhir (~1e-16) skor bisa berbeda antar jalan.
    Hitungan (tp/fp/fn/tn), AP, model terpilih, dan seluruh teks tetap harus persis sama.
    """
    if isinstance(a, dict):
        assert a.keys() == b.keys(), path
        for key in a:
            assert_same(a[key], b[key], f"{path}.{key}")
    elif isinstance(a, list):
        assert len(a) == len(b), path
        for i, (x, y) in enumerate(zip(a, b)):
            assert_same(x, y, f"{path}[{i}]")
    elif isinstance(a, float):
        assert a == pytest.approx(b, rel=1e-9, abs=1e-12), path
    else:
        assert a == b, path


def test_two_runs_give_identical_results(table, spied):
    first = spied[0]
    second = train.fit_and_evaluate(table, n_estimators=N_EST)
    a, b = dict(first["result"]), dict(second["result"])
    a.pop("runtime_seconds"), b.pop("runtime_seconds")
    assert_same(a, b)
    pd.testing.assert_frame_equal(first["val_predictions"], second["val_predictions"], rtol=1e-9, atol=1e-12)


# (g) scale_pos_weight dari train, bukan val
def test_scale_pos_weight_from_train_not_val(table, spied):
    result = spied[0]["result"]
    tr, va = result["data"]["train"], result["data"]["val"]
    from_train = (tr["n_rows"] - tr["n_positive"]) / tr["n_positive"]
    from_val = (va["n_rows"] - va["n_positive"]) / va["n_positive"]
    assert from_train != pytest.approx(from_val, rel=0.05)      # tabel uji memang beda
    for name in ("xgb_d3", "xgb_d5"):
        assert result["candidates"][name]["params"]["scale_pos_weight"] == pytest.approx(from_train)
    assert train.compute_scale_pos_weight([0, 0, 0, 1]) == pytest.approx(3.0)
    with pytest.raises(ValueError):
        train.compute_scale_pos_weight([0, 0])


def test_make_candidates_follow_spec():
    cands = {c.name: c for c in train.make_candidates(2.5, n_estimators=None)}
    assert list(cands) == ["dummy", "rf_d6", "rf_d12", "xgb_d3", "xgb_d5"]
    for c in cands.values():
        steps = dict(c.pipeline.steps)
        assert steps["imputer"].strategy == "median" and steps["imputer"].keep_empty_features is True
    assert dict(cands["rf_d12"].pipeline.steps)["model"].n_estimators == 200
    xgb = dict(cands["xgb_d5"].pipeline.steps)["model"]
    assert xgb.n_estimators == 300 and xgb.max_depth == 5 and xgb.scale_pos_weight == 2.5
    assert dict(cands["dummy"].pipeline.steps)["model"].strategy == "prior"


# (h) --no-coords membuang lat_center dan lon_center
def test_no_coords_drops_coordinates(table, monkeypatch):
    seen = []
    orig_fit = train._fit
    monkeypatch.setattr(train, "_fit", lambda p, f, feats: (seen.append(list(feats)), orig_fit(p, f, feats))[1])
    feats = train.select_features(no_coords=True)
    assert "lat_center" not in feats and "lon_center" not in feats
    assert len(feats) == len(train.MODEL_FEATURES) - 2
    fitted = train.fit_and_evaluate(table, features=feats, n_estimators=N_EST)
    assert all("lat_center" not in s and "lon_center" not in s for s in seen)
    assert fitted["result"]["feature_set"] == "no_coords"
    model = fitted["models"][fitted["result"]["selected_model"]]
    assert model.n_features_in_ == len(feats)


def test_run_end_to_end_writes_suffixed_files_for_no_coords(table, tmp_path):
    path = tmp_path / "model_table.csv"
    table.to_csv(path, index=False)
    _, paths = train.run(path, out_root=tmp_path, no_coords=True, n_estimators=N_EST)
    assert paths["run_json"].name == "validation_run_no_coords.json"
    data = json.loads(paths["run_json"].read_text(encoding="utf-8"))
    assert "lat_center" not in data["features"]
    assert data["data"]["val"]["date_max"] <= str(VAL_END.date())
    _, paths_full = train.run(path, out_root=tmp_path, n_estimators=N_EST)
    assert paths_full["run_json"].name == "validation_run.json"
    assert paths["run_json"].exists() and paths_full["run_json"].exists()   # tidak saling menimpa


# fitur dan kebersihan sumber
def test_model_features_definition():
    expected = list(dict.fromkeys([*features.FEATURE_COLS, "tmax_c", "humidity_pct", "wind_kmh",
                                   "soil_moisture_0_7", "soil_moisture_7_28", "lat_center", "lon_center"]))
    assert train.MODEL_FEATURES == expected and len(expected) == 15
    assert "peat_fraction" not in train.MODEL_FEATURES and "kabupaten" not in train.MODEL_FEATURES


def test_source_rules():
    source = Path(train.__file__).read_text(encoding="utf-8")
    assert "fillna(0)" not in source
    assert "accuracy" not in source.lower()
    assert "eval-test" not in source and "eval_test" not in source
    assert "predict_proba" in source and "[:, 1]" in source
