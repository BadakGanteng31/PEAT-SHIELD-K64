"""Fase VALIDASI: latih beberapa kandidat model di train (2019-2023), nilai di val (2024).

Test 2025 TIDAK dibaca, dilatih, diprediksi, atau dievaluasi di modul ini. Pembacaan CSV
membuang baris bertanggal >= 2025-01-01 sejak chunk pertama, dan setelah split_by_time hanya
parts["train"] dan parts["val"] yang dipakai. (Evaluasi test adalah tugas D5.)

Skor = predict_proba[:, 1] dan disebut "skor risiko", bukan probabilitas terkalibrasi.

Pemakaian (dari folder proyek):
    python -m src.train                 # semua fitur
    python -m src.train --no-coords     # tanpa lat_center / lon_center (keluaran diberi akhiran _no_coords)
"""
import argparse
import json
import platform
import time
from dataclasses import dataclass
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
import xgboost
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import average_precision_score
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier

from src import evaluate
from src.config import ROOT
from src.split import TEST_START, split_by_time

SEED = 42
TARGET_COL = "target_7d"

# Daftar fitur model, ditulis eksplisit. Sama dengan features.FEATURE_COLS (cuaca harian + 7 fitur
# turunan + koordinat pusat sel); kolom cuaca yang disebut dua kali di spesifikasi hanya dihitung
# sekali. peat_fraction dan kabupaten sengaja BUKAN fitur.
MODEL_FEATURES = [
    "tmax_c", "rain_mm", "humidity_pct", "wind_kmh",
    "soil_moisture_0_7", "soil_moisture_7_28",
    "rain_7d", "rain_14d", "soil_moisture_7d", "cdd", "hotspot_days_prev7",
    "season_sin", "season_cos",
    "lat_center", "lon_center",
]
COORD_COLS = ["lat_center", "lon_center"]

TABLE_PATH = ROOT / "data" / "processed" / "model_table.csv"
READ_CHUNK_ROWS = 100_000


@dataclass
class Candidate:
    name: str
    pipeline: Pipeline
    params: dict
    max_depth: int   # 0 = tanpa pohon (dummy); dipakai untuk tie-break "lebih sederhana"


# ------------------------------------------------------------------ fitur dan data

def select_features(no_coords=False):
    """MODEL_FEATURES; tanpa lat_center/lon_center bila no_coords."""
    return [c for c in MODEL_FEATURES if not (no_coords and c in COORD_COLS)]


def load_train_val_table(path=TABLE_PATH):
    """Baca model_table.csv per chunk dan buang baris >= 2025-01-01 SEBELUM digabung.

    Baris test tidak pernah dikumpulkan di memori. Kolom date dibaca sebagai datetime.
    """
    kept = []
    for chunk in pd.read_csv(path, parse_dates=["date"], chunksize=READ_CHUNK_ROWS):
        kept.append(chunk[chunk["date"] < TEST_START])
    return pd.concat(kept, ignore_index=True)


def compute_scale_pos_weight(y_train):
    """Jumlah negatif / jumlah positif. HANYA dari data train."""
    y = np.asarray(y_train)
    positives = int((y == 1).sum())
    if positives == 0:
        raise ValueError("Train tidak punya kelas positif; scale_pos_weight tidak bisa dihitung.")
    return float((y == 0).sum() / positives)


# ------------------------------------------------------------------ kandidat model

def _pipeline(model):
    return Pipeline([
        ("imputer", SimpleImputer(strategy="median", keep_empty_features=True)),
        ("model", model),
    ])


def make_candidates(scale_pos_weight, n_estimators=None, n_jobs=-1):
    """Daftar kandidat (dummy, rf_d6, rf_d12, xgb_d3, xgb_d5), semua dalam Pipeline imputer median.

    n_estimators (opsional) menggantikan jumlah pohon RF (200) dan XGBoost (300), untuk uji cepat.
    """
    rf_trees = 200 if n_estimators is None else n_estimators
    xgb_trees = 300 if n_estimators is None else n_estimators

    candidates = [Candidate("dummy", _pipeline(DummyClassifier(strategy="prior", random_state=SEED)),
                            {"strategy": "prior", "random_state": SEED}, 0)]
    for depth in (6, 12):
        params = dict(n_estimators=rf_trees, max_depth=depth, min_samples_leaf=5,
                      class_weight="balanced_subsample", n_jobs=n_jobs, random_state=SEED)
        candidates.append(Candidate(f"rf_d{depth}", _pipeline(RandomForestClassifier(**params)), params, depth))
    for depth in (3, 5):
        params = dict(n_estimators=xgb_trees, max_depth=depth, learning_rate=0.05, subsample=0.8,
                      colsample_bytree=0.8, scale_pos_weight=float(scale_pos_weight),
                      eval_metric="aucpr", tree_method="hist", n_jobs=n_jobs, random_state=SEED)
        candidates.append(Candidate(f"xgb_d{depth}", _pipeline(XGBClassifier(**params)), params, depth))
    return candidates


def _fit(pipeline, frame, features):
    """Latih pada `frame` (hanya train). Fungsi terpisah agar tanggal yang masuk bisa diperiksa tes."""
    pipeline.fit(frame[features], frame[TARGET_COL].astype(int))


def _score(pipeline, frame, features):
    """Skor risiko = predict_proba[:, 1] (belum terkalibrasi, bukan probabilitas)."""
    return pipeline.predict_proba(frame[features])[:, 1]


# ------------------------------------------------------------------ evaluasi dan pemilihan

def select_model(results):
    """Pilih kandidat dengan AP validasi tertinggi; dummy tidak boleh terpilih.

    results: daftar dict berkunci name, max_depth, ap_val. Seri -> depth lebih kecil, lalu nama.
    """
    pool = [r for r in results if r["name"] != "dummy"]
    if not pool:
        raise ValueError("Tidak ada kandidat selain dummy.")
    return min(pool, key=lambda r: (-r["ap_val"], r["max_depth"], r["name"]))["name"]


def _data_summary(frame):
    y = frame[TARGET_COL].astype(int)
    return {
        "n_rows": int(len(frame)),
        "n_positive": int(y.sum()),
        "positive_rate": float(y.mean()),
        "date_min": str(frame["date"].min().date()),
        "date_max": str(frame["date"].max().date()),
    }


def fit_and_evaluate(model_table, features=None, n_estimators=None, n_jobs=-1):
    """Latih tiap kandidat di train, nilai di val. Tidak menulis file.

    Segera setelah split_by_time hanya train dan val yang dipakai. Mengembalikan dict dengan
    "result" (siap JSON), "models" (nama -> pipeline terlatih) dan "val_predictions" (DataFrame
    untuk model terpilih).
    """
    started = time.perf_counter()
    features = list(MODEL_FEATURES if features is None else features)
    missing = [c for c in [*features, "date", "grid_id", TARGET_COL] if c not in model_table.columns]
    if missing:
        raise ValueError(f"Kolom wajib hilang di model_table: {missing}")

    parts = split_by_time(model_table)
    train, val = parts["train"], parts["val"]
    del parts                                  # bagian test tidak dipakai lagi
    if train.empty or val.empty:
        raise ValueError("Train atau val kosong setelah split; periksa rentang tanggal model_table.")

    y_train = train[TARGET_COL].astype(int).to_numpy()
    y_val = val[TARGET_COL].astype(int).to_numpy()
    spw = compute_scale_pos_weight(y_train)

    models, val_scores, rows, candidates_json = {}, {}, [], {}
    for cand in make_candidates(spw, n_estimators=n_estimators, n_jobs=n_jobs):
        _fit(cand.pipeline, train, features)
        score_train = _score(cand.pipeline, train, features)
        score_val = _score(cand.pipeline, val, features)
        threshold = evaluate.choose_threshold(y_val, score_val)        # HANYA dari validasi
        metrics = evaluate.compute_metrics(y_val, score_val, threshold)
        ap_train = float(average_precision_score(y_train, score_train))
        models[cand.name], val_scores[cand.name] = cand.pipeline, score_val
        rows.append({"name": cand.name, "max_depth": cand.max_depth,
                     "ap_train": ap_train, "ap_val": metrics["average_precision"]})
        candidates_json[cand.name] = {"params": cand.params, "ap_train": ap_train, "metrics": metrics}

    ap_dummy = next(r["ap_val"] for r in rows if r["name"] == "dummy")
    for r in rows:
        r["ap_val_minus_dummy"] = r["ap_val"] - ap_dummy
        candidates_json[r["name"]]["ap_val_minus_dummy"] = r["ap_val_minus_dummy"]

    selected = select_model(rows)
    threshold = candidates_json[selected]["metrics"]["threshold"]
    predictions = val[["grid_id", "date", "lat_center", "lon_center"]].copy()
    predictions["risk_score"] = val_scores[selected]
    predictions["target_7d"] = y_val

    result = {
        "phase": "validation",
        "seed": SEED,
        "feature_set": "no_coords" if not set(COORD_COLS) & set(features) else "with_coords",
        "features": features,
        "data": {"train": _data_summary(train), "val": _data_summary(val)},
        "candidates": candidates_json,
        "selected_model": selected,
        "threshold": threshold,
        "selected_ap_val_minus_dummy": next(r["ap_val_minus_dummy"] for r in rows if r["name"] == selected),
        "score_note": "risk_score = predict_proba[:, 1]; skor risiko belum terkalibrasi, bukan probabilitas.",
        "versions": {"python": platform.python_version(), "pandas": pd.__version__, "numpy": np.__version__,
                     "scikit-learn": sklearn.__version__, "xgboost": xgboost.__version__},
    }
    result["runtime_seconds"] = round(time.perf_counter() - started, 2)
    return {"result": result, "models": models, "val_predictions": predictions}


# ------------------------------------------------------------------ keluaran

def benchmark_frame(result):
    """Satu baris per kandidat."""
    rows = []
    for name, cand in result["candidates"].items():
        m = cand["metrics"]
        rows.append({
            "model": name, "selected": name == result["selected_model"],
            "ap_train": cand["ap_train"], "ap_val": m["average_precision"],
            "ap_val_minus_dummy": cand["ap_val_minus_dummy"], "threshold": m["threshold"],
            "recall": m["recall"], "precision": m["precision"], "f2": m["f2"],
            "tn": m["tn"], "fp": m["fp"], "fn": m["fn"], "tp": m["tp"], "brier": m["brier"],
        })
    return pd.DataFrame(rows)


def write_outputs(fitted, out_root=ROOT, no_coords=False):
    """Tulis JSON, benchmark CSV, model terpilih, dan val_predictions. Mengembalikan dict path."""
    out_root = Path(out_root)
    suffix = "_no_coords" if no_coords else ""
    paths = {
        "run_json": out_root / "outputs" / f"validation_run{suffix}.json",
        "benchmark_csv": out_root / "outputs" / f"validation_benchmark{suffix}.csv",
        "model": out_root / "models" / f"selected_model{suffix}.joblib",
        "val_predictions": out_root / "data" / "processed" / f"val_predictions{suffix}.csv",
    }
    for path in paths.values():
        path.parent.mkdir(parents=True, exist_ok=True)

    result = fitted["result"]
    paths["run_json"].write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    benchmark_frame(result).to_csv(paths["benchmark_csv"], index=False)
    joblib.dump(fitted["models"][result["selected_model"]], paths["model"])
    fitted["val_predictions"].to_csv(paths["val_predictions"], index=False, date_format="%Y-%m-%d")
    return paths


def run(table_path=TABLE_PATH, out_root=ROOT, no_coords=False, n_estimators=None, n_jobs=-1):
    """Baca tabel (tanpa baris 2025), latih, evaluasi di val, tulis keluaran."""
    table = load_train_val_table(table_path)
    fitted = fit_and_evaluate(table, features=select_features(no_coords),
                              n_estimators=n_estimators, n_jobs=n_jobs)
    paths = write_outputs(fitted, out_root=out_root, no_coords=no_coords)
    return fitted, paths


def main(argv=None):
    parser = argparse.ArgumentParser(description="Fase validasi PEAT-SHIELD (train 2019-2023, val 2024).")
    parser.add_argument("--no-coords", action="store_true", help="buang lat_center dan lon_center dari fitur")
    parser.add_argument("--table", default=str(TABLE_PATH), help="path model_table.csv")
    parser.add_argument("--out-root", default=str(ROOT), help="folder dasar keluaran (outputs/, models/, data/)")
    parser.add_argument("--n-estimators", type=int, default=None, help="kecilkan jumlah pohon (uji cepat)")
    args = parser.parse_args(argv)

    fitted, paths = run(args.table, args.out_root, args.no_coords, args.n_estimators)
    result = fitted["result"]
    pd.set_option("display.width", 200)
    table = benchmark_frame(result)
    print(table.drop(columns=["tn", "fp", "fn", "tp"]).round(4).to_string(index=False))
    print(f"\nModel terpilih: {result['selected_model']} | threshold (dari val): {result['threshold']:.4f}")
    print(f"Selisih AP val terhadap dummy: {result['selected_ap_val_minus_dummy']:.4f}")
    print(f"Waktu jalan: {result['runtime_seconds']} detik")
    for label, path in paths.items():
        print(f"  {label}: {path}")


if __name__ == "__main__":
    main()
