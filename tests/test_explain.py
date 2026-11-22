"""Uji src/explain.py. Model XGBoost kecil dan data buatan di dalam tes; tanpa data asli."""
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier

from src import evaluate, explain, train
from src.split import split_by_time

FEATURES = ["rain_7d", "soil_moisture_7d", "hotspot_days_prev7", "lat_center", "lon_center"]


def make_small(n=400, seed=0):
    """Baris val buatan (tanggal 2024) dengan sinyal sederhana dan sedikit NaN."""
    rng = np.random.default_rng(seed)
    frame = pd.DataFrame({
        "grid_id": rng.choice(["riau_07_05", "riau_08_08", "riau_11_05"], n),
        "date": pd.to_datetime("2024-01-01") + pd.to_timedelta(rng.integers(0, 360, n), unit="D"),
        "rain_7d": rng.gamma(2.0, 8.0, n), "soil_moisture_7d": rng.uniform(0.2, 0.5, n),
        "hotspot_days_prev7": rng.integers(0, 5, n).astype(float),
        "lat_center": rng.choice([0.6, 0.85, 1.6], n), "lon_center": rng.choice([101.4, 101.6], n),
    })
    logit = -1.5 - 8 * (frame["soil_moisture_7d"] - 0.35) + 0.8 * frame["hotspot_days_prev7"]
    frame["target_7d"] = (rng.random(n) < 1 / (1 + np.exp(-logit))).astype(float)
    frame.loc[rng.random(n) < 0.05, "hotspot_days_prev7"] = np.nan
    return frame.sort_values(["grid_id", "date"]).drop_duplicates(["grid_id", "date"]).reset_index(drop=True)


def make_pipeline(frame, n_estimators=25, features=FEATURES):
    model = XGBClassifier(n_estimators=n_estimators, max_depth=3, learning_rate=0.1, tree_method="hist",
                          n_jobs=1, random_state=42, eval_metric="aucpr")
    pipe = Pipeline([("imputer", SimpleImputer(strategy="median", keep_empty_features=True)), ("model", model)])
    pipe.fit(frame[features], frame["target_7d"].astype(int))
    return pipe


@pytest.fixture(scope="module")
def small():
    frame = make_small()
    return frame, make_pipeline(frame)


def make_run(pipe, frame, features=FEATURES, name="xgb_d5"):
    score = train._score(pipe, frame, features)
    y = frame["target_7d"].astype(int).to_numpy()
    threshold = evaluate.choose_threshold(y, score)
    metrics = evaluate.compute_metrics(y, score, threshold)
    return {"features": list(features), "threshold": threshold, "selected_model": name,
            "candidates": {name: {"metrics": metrics}}}


# (a) jumlah SHAP + nilai dasar = margin model; (b) bentuk matriks
@pytest.mark.parametrize("use_shap", [True, False])
def test_shap_is_additive_and_has_right_shape(small, use_shap):
    frame, pipe = small
    X = explain.impute_features(pipe, frame, FEATURES)
    model = explain.get_xgb_model(pipe)
    values, base, method = explain.compute_shap(model, X, use_shap=use_shap)
    assert values.shape == (len(frame), len(FEATURES))
    margin = model.predict(X.to_numpy(), output_margin=True)
    np.testing.assert_allclose(values.sum(axis=1) + base, margin, atol=1e-4)
    assert explain.check_additivity(model, X, values, base) < 1e-4
    assert ("TreeExplainer" in method) == use_shap


def test_both_methods_agree(small):
    frame, pipe = small
    X = explain.impute_features(pipe, frame, FEATURES)
    model = explain.get_xgb_model(pipe)
    a, base_a, _ = explain.compute_shap(model, X, use_shap=True)
    b, base_b, _ = explain.compute_shap(model, X, use_shap=False)
    np.testing.assert_allclose(a, b, atol=1e-4)
    assert base_a == pytest.approx(base_b, abs=1e-4)


def test_additivity_check_raises_when_values_wrong(small):
    frame, pipe = small
    X = explain.impute_features(pipe, frame, FEATURES)
    model = explain.get_xgb_model(pipe)
    values, base, _ = explain.compute_shap(model, X)
    with pytest.raises(ValueError, match="aditif"):
        explain.check_additivity(model, X, values + 0.5, base)


def test_imputer_is_applied_not_refitted(small):
    frame, pipe = small
    X = explain.impute_features(pipe, frame, FEATURES)
    assert not X.isna().any().any()
    median_train = pipe.named_steps["imputer"].statistics_[FEATURES.index("hotspot_days_prev7")]
    nan_rows = frame["hotspot_days_prev7"].isna()
    assert nan_rows.any()
    assert (X.loc[nan_rows, "hotspot_days_prev7"] == median_train).all()


def test_non_xgboost_model_is_rejected(small):
    frame, _ = small
    rf = Pipeline([("imputer", SimpleImputer(strategy="median", keep_empty_features=True)),
                   ("model", RandomForestClassifier(n_estimators=5, random_state=0))])
    rf.fit(frame[FEATURES], frame["target_7d"].astype(int))
    with pytest.raises(ValueError, match="XGBoost"):
        explain.get_xgb_model(rf)


def test_sample_rows_is_deterministic_and_capped():
    a, b = explain.sample_rows(100, 10, 42), explain.sample_rows(100, 10, 42)
    assert np.array_equal(a, b) and len(set(a)) == 10 and a.max() < 100
    assert len(explain.sample_rows(30, 5000, 42)) == 30


# (d) pemilihan kasus deterministik
def cases_frame():
    rows = [("A", "2024-01-01", 0.90, 1), ("B", "2024-01-02", 0.90, 1), ("C", "2024-01-03", 0.80, 1),   # TP
            ("D", "2024-01-04", 0.70, 0), ("E", "2024-01-05", 0.95, 0), ("F", "2024-01-06", 0.60, 0),  # FP
            ("G", "2024-01-07", 0.30, 1), ("H", "2024-01-08", 0.10, 1), ("I", "2024-01-09", 0.10, 1),  # FN
            ("J", "2024-01-10", 0.05, 0)]                                                                # TN
    return pd.DataFrame(rows, columns=["grid_id", "date", "risk_score", "target_7d"])


def test_select_cases_by_hand_and_deterministic():
    frame = cases_frame()
    chosen = explain.select_cases(frame, 0.5)
    ids = {k: frame.loc[v, "grid_id"] for k, v in chosen.items()}
    # TP: skor tertinggi 0.90 seri A/B -> grid_id terkecil (A); FP: 0.95 (E); FN: 0.10 seri H/I -> H
    assert ids == {"tp": "A", "fp": "E", "fn": "H"}
    for seed in range(5):
        shuffled = frame.sample(frac=1, random_state=seed)
        again = explain.select_cases(shuffled, 0.5)
        assert {k: shuffled.loc[v, "grid_id"] for k, v in again.items()} == ids


def test_select_cases_missing_kind_is_none():
    frame = cases_frame()
    frame = frame[frame["target_7d"] == 1]          # tanpa FP
    assert explain.select_cases(frame, 0.5)["fp"] is None


def test_case_table_top_features_by_hand():
    scored = pd.DataFrame({"grid_id": ["A", "B", "C"], "date": pd.to_datetime(["2024-01-01"] * 3),
                           "risk_score": [0.9, 0.2, 0.1], "target_7d": [0, 1, 0]})   # FP, FN, TN
    original = pd.DataFrame({"f1": [1.0, 2.0, 3.0], "f2": [np.nan, 5.0, 6.0], "f3": [7.0, 8.0, 9.0],
                             "f4": [1.0, 1.0, 1.0]})
    values = np.array([[0.1, -0.5, 0.3, 0.0],      # FP: |.5| f2, |.3| f3, |.1| f1
                       [0.4, 0.1, -0.6, 0.2],      # FN: f3, f1, f4
                       [9.0, 9.0, 9.0, 9.0]])      # TN: tidak masuk tabel
    table = explain.build_case_table(scored, original, values, ["f1", "f2", "f3", "f4"], threshold=0.5)
    assert list(table["jenis"]) == ["FN", "FP"] and list(table["grid_id"]) == ["B", "A"]
    assert list(table.loc[0, ["fitur_1", "fitur_2", "fitur_3"]]) == ["f3", "f1", "f4"]
    assert table.loc[0, "shap_1"] == -0.6
    assert list(table.loc[1, ["fitur_1", "fitur_2", "fitur_3"]]) == ["f2", "f3", "f1"]
    assert np.isnan(table.loc[1, "nilai_1"])         # nilai asli (NaN) dipertahankan, bukan imputasi
    assert table.loc[1, "date"] == "2024-01-01"


# (c) hanya baris yang diberikan, tanpa membaca file; (e) catatan; keluaran lengkap
def test_explain_validation_uses_only_given_rows_and_writes_outputs(small, tmp_path, monkeypatch):
    frame, pipe = small
    run = make_run(pipe, frame)

    def forbidden(*args, **kwargs):
        raise AssertionError("explain_validation tidak boleh membaca file")
    monkeypatch.setattr(pd, "read_csv", forbidden)
    monkeypatch.setattr(joblib, "load", forbidden)

    info = explain.explain_validation(pipe, run, frame, tmp_path, n_sample=100)
    assert info["n_val"] == len(frame) and info["n_sample"] == 100
    assert info["matches_run"] is True
    for name in ["shap_ringkasan.png", "shap_penting.png", "shap_penting.csv", "shap_waterfall_tp.png",
                 "shap_waterfall_fp.png", "shap_waterfall_fn.png", "kasus_fp_fn.csv", "shap_catatan.md"]:
        assert (tmp_path / name).stat().st_size > 0, name
    monkeypatch.undo()

    importance = pd.read_csv(tmp_path / "shap_penting.csv")
    assert list(importance.columns) == ["fitur", "mean_abs_shap"]
    assert set(importance["fitur"]) == set(FEATURES)                          # semua fitur
    assert importance["mean_abs_shap"].is_monotonic_decreasing

    cases = pd.read_csv(tmp_path / "kasus_fp_fn.csv")
    assert len(cases) == info["fp"] + info["fn"]
    assert set(cases["date"]) <= set(frame["date"].dt.strftime("%Y-%m-%d"))     # hanya tanggal yang diberikan
    assert (cases.loc[cases["jenis"] == "FP", "target_7d"] == 0).all()
    assert (cases.loc[cases["jenis"] == "FN", "target_7d"] == 1).all()
    for col in ["grid_id", "date", "risk_score", "target_7d", "fitur_1", "shap_1", "fitur_3", "shap_3"]:
        assert col in cases.columns


def test_notes_state_shap_is_not_causal(small, tmp_path):
    frame, pipe = small
    explain.explain_validation(pipe, make_run(pipe, frame), frame, tmp_path, n_sample=50)
    notes = (tmp_path / "shap_catatan.md").read_text(encoding="utf-8")
    assert "bukan sebab-akibat" in notes
    assert "Keterbatasan" in notes and "lat_center" in notes and "median" in notes.lower()
    assert "bukan probabilitas" in notes
    assert "log-odds" in notes


def test_works_without_shap_package(small, tmp_path, monkeypatch):
    frame, pipe = small
    monkeypatch.setattr(explain, "_import_shap", lambda: None)
    info = explain.explain_validation(pipe, make_run(pipe, frame), frame, tmp_path, n_sample=80)
    assert "pred_contribs" in info["method"]
    for name in ["shap_ringkasan.png", "shap_waterfall_tp.png", "shap_waterfall_fn.png", "shap_penting.png"]:
        assert (tmp_path / name).stat().st_size > 0, name


def test_explain_validation_is_reproducible(small, tmp_path):
    frame, pipe = small
    run = make_run(pipe, frame)
    a = explain.explain_validation(pipe, run, frame, tmp_path / "a", n_sample=100)
    b = explain.explain_validation(pipe, run, frame, tmp_path / "b", n_sample=100)
    pd.testing.assert_frame_equal(a["importance"], b["importance"])
    assert a["cases"] == b["cases"]


def test_end_to_end_ignores_2025_rows(tmp_path):
    from test_train import make_table
    table = make_table()
    csv = tmp_path / "model_table.csv"
    table.to_csv(csv, index=False)

    parts = split_by_time(table[table["date"] < "2025-01-01"])
    train_part, val_part = parts["train"], parts["val"]
    feats = train.MODEL_FEATURES
    spw = train.compute_scale_pos_weight(train_part["target_7d"].astype(int))
    cand = next(c for c in train.make_candidates(spw, n_estimators=10, n_jobs=1) if c.name == "xgb_d5")
    train._fit(cand.pipeline, train_part, feats)
    (tmp_path / "models").mkdir()
    (tmp_path / "outputs").mkdir()
    joblib.dump(cand.pipeline, tmp_path / "models" / "selected_model.joblib")
    (tmp_path / "outputs" / "validation_run.json").write_text(json.dumps(make_run(cand.pipeline, val_part, feats)),
                                                              encoding="utf-8")

    info = explain.run_explain(csv, tmp_path)
    assert info["n_val"] == len(val_part)
    cases = pd.read_csv(tmp_path / "outputs" / "kasus_fp_fn.csv")
    assert cases["date"].max() <= "2024-12-24"                    # tidak ada 2025 maupun hari embargo
    assert info["matches_run"] is True


def test_source_rules():
    source = Path(explain.__file__).read_text(encoding="utf-8")
    assert "fillna(0)" not in source
    assert "accuracy" not in source.lower()
    assert "eval-test" not in source
