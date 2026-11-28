"""Revisi 28 Nov 2026: 6 kandidat model dipilih lewat P@10 di VALIDASI 2024 (test tidak dibaca).

Hasil evaluasi internal tim: (1) metrik evaluasi utama P@10, bukan AP; (2) minimal 3 model. Modul ini melatih
Logistic Regression, Random Forest, XGBoost, LightGBM, XGBRanker, dan LGBMRanker di train 2019-2023,
menilai semuanya di validasi 2024, dan memilih model dengan P@10 tanggal lengkap tertinggi.

P@10 = untuk tiap tanggal, berapa dari 10 sel dengan skor tertinggi yang benar-benar punya hotspot pada
t+1..t+7; dirata-ratakan antar tanggal. "Tanggal lengkap" = tanggal yang ke-109 selnya berlabel (metrik
utama yang ditetapkan sebelum test dibuka 23 Nov). Seri di batas ke-10 dihitung sebagai nilai harapan.

Baris >= 2025-01-01 dibuang dari panel SEBELUM fitur dihitung, jadi test tidak pernah dimuat di sini.
Skor model = skor risiko (urutan), bukan probabilitas terkalibrasi.

Pemakaian:
    python -m src.train_p10
"""
import argparse
import json
import time
from dataclasses import dataclass, field
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier, LGBMRanker
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier, XGBRanker

from src import baselines
from src.config import ROOT
from src.features import add_features, add_target
from src.features_riwayat import HISTORY_FEATURES, add_history_features
from src.open_test import precision_recall_at_k
from src.split import TEST_START, split_by_time
from src.train import MODEL_FEATURES, SEED, TARGET_COL

FEATURES = MODEL_FEATURES + HISTORY_FEATURES          # 15 fitur lama + 11 fitur riwayat = 26
K = 10
K_VALUES = (5, 10, 20)
PANEL_PATH = ROOT / "data" / "processed" / "panel.csv"
MODEL_DIR = ROOT / "models" / "p10"
VAL_JSON = ROOT / "outputs" / "validation_run_p10.json"
VAL_CSV = ROOT / "outputs" / "validation_benchmark_p10.csv"
SIMPLICITY = ["logreg", "random_forest", "xgboost", "lightgbm", "xgb_ranker", "lgbm_ranker"]


# ------------------------------------------------------------------ data

def load_model_table(panel_path=PANEL_PATH, include_test=False):
    """Panel -> fitur lama + label + fitur riwayat. include_test=False membuang baris >= 2025 lebih dulu."""
    panel = pd.read_csv(panel_path, dtype={"grid_id": str, "date": str})
    if not include_test:
        panel = panel[pd.to_datetime(panel["date"]) < TEST_START]
    table = add_history_features(add_target(add_features(panel)))
    table["date"] = pd.to_datetime(table["date"])
    return table


def labelled(frame):
    return frame.dropna(subset=[TARGET_COL]).reset_index(drop=True)


# ------------------------------------------------------------------ kandidat

@dataclass
class Candidate:
    """Satu kandidat model. ranker=True: dilatih per tanggal (group = satu tanggal) untuk mengurutkan sel."""
    name: str
    model: object
    params: dict
    ranker: bool = False
    note: str = ""
    fitted: bool = field(default=False, repr=False)

    def fit(self, frame, features=FEATURES):
        if self.ranker:
            ordered = frame.sort_values("date", kind="stable")
            groups = ordered.groupby("date", sort=True).size().to_numpy()
            self.model.fit(ordered[features], ordered[TARGET_COL].astype(int), group=groups)
        else:
            self.model.fit(frame[features], frame[TARGET_COL].astype(int))
        self.fitted = True
        return self

    def score(self, frame, features=FEATURES):
        if self.ranker:
            return np.asarray(self.model.predict(frame[features]), dtype=float)
        return np.asarray(self.model.predict_proba(frame[features])[:, 1], dtype=float)


def make_candidates(scale_pos_weight, seed=SEED):
    """Enam kandidat. Hyperparameter dari tuning ringan di validasi (catatan di notebook bagian 5)."""
    imp = lambda: SimpleImputer(strategy="median")
    p_lr = dict(max_iter=2000, class_weight="balanced", C=1.0)
    p_rf = dict(n_estimators=300, max_depth=12, min_samples_leaf=5, class_weight="balanced_subsample",
                n_jobs=-1, random_state=seed)
    p_xgb = dict(n_estimators=400, max_depth=4, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8,
                 min_child_weight=5, scale_pos_weight=float(scale_pos_weight), n_jobs=-1, random_state=seed)
    p_lgb = dict(n_estimators=400, learning_rate=0.03, num_leaves=15, min_child_samples=100, subsample=0.8,
                 subsample_freq=1, colsample_bytree=0.8, scale_pos_weight=float(scale_pos_weight),
                 random_state=seed, verbose=-1)
    p_xr = dict(objective="rank:ndcg", ndcg_exp_gain=False, lambdarank_num_pair_per_sample=10, n_estimators=300,
                max_depth=5, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8, random_state=seed)
    p_lr_rank = dict(objective="lambdarank", n_estimators=400, learning_rate=0.03, num_leaves=31,
                     min_child_samples=50, subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
                     lambdarank_truncation_level=20, random_state=seed, verbose=-1)
    return [
        Candidate("logreg", make_pipeline(imp(), StandardScaler(), LogisticRegression(**p_lr)), p_lr,
                  note="linear; imputasi median + standardisasi di dalam pipeline"),
        Candidate("random_forest", make_pipeline(imp(), RandomForestClassifier(**p_rf)), p_rf,
                  note="bagging pohon; imputasi median di dalam pipeline"),
        Candidate("xgboost", XGBClassifier(**p_xgb), p_xgb, note="boosting; NaN ditangani native"),
        Candidate("lightgbm", LGBMClassifier(**p_lgb), p_lgb, note="boosting leaf-wise; NaN ditangani native"),
        Candidate("xgb_ranker", XGBRanker(**p_xr), p_xr, ranker=True, note="learning-to-rank, group = tanggal"),
        Candidate("lgbm_ranker", LGBMRanker(**p_lr_rank), p_lr_rank, ranker=True,
                  note="learning-to-rank LambdaRank, group = tanggal"),
    ]


# ------------------------------------------------------------------ metrik

def ranking_metrics(frame, score, n_cells):
    """P@k tanggal lengkap (utama) dan semua tanggal, recall@10, dan AP (pendukung)."""
    out = {}
    for k in K_VALUES:
        full = precision_recall_at_k(frame["date"], score, frame[TARGET_COL], k=k, min_cells=n_cells)
        every = precision_recall_at_k(frame["date"], score, frame[TARGET_COL], k=k)
        out[f"p{k}_lengkap"] = full[f"precision_at_{k}"]
        out[f"p{k}_semua"] = every[f"precision_at_{k}"]
        if k == K:
            out["recall10_lengkap"] = full[f"recall_at_{k}"]
            out["n_tanggal_lengkap"] = full["n_dates"]
            out["n_tanggal_semua"] = every["n_dates"]
    out["ap"] = float(average_precision_score(frame[TARGET_COL].astype(int), score))
    return out


def oracle_p10(frame, n_cells):
    """Batas atas P@10: skor = label sebenarnya (tidak bisa dilampaui model mana pun)."""
    y = frame[TARGET_COL].to_numpy(float)
    return {"lengkap": precision_recall_at_k(frame["date"], y, y, k=K, min_cells=n_cells)[f"precision_at_{K}"],
            "semua": precision_recall_at_k(frame["date"], y, y, k=K)[f"precision_at_{K}"]}


def select_model(rows):
    """P@10 tanggal lengkap tertinggi; seri (selisih < 1e-9) -> model yang lebih sederhana (urutan SIMPLICITY)."""
    best = max(r["p10_lengkap"] for r in rows)
    tied = [r["model"] for r in rows if best - r["p10_lengkap"] < 1e-9]
    return min(tied, key=SIMPLICITY.index)


def baseline_scores(train, frame):
    """Skor baseline dari parameter TRAIN saja (fungsi src.baselines)."""
    return {"persistence": baselines.persistence_scores(train, frame)[1],
            "cell_frequency": baselines.cell_frequency_scores(train, frame)[1],
            "cell_frequency_plus_persistence": baselines.rank_average_scores(train, frame)[1]}


# ------------------------------------------------------------------ jalankan

def run(panel_path=PANEL_PATH, model_dir=MODEL_DIR, val_json=VAL_JSON, val_csv=VAL_CSV, candidates=None):
    t0 = time.time()
    table = load_model_table(panel_path, include_test=False)
    parts = split_by_time(table)
    train, val = labelled(parts["train"]), labelled(parts["val"])
    assert val["date"].max() < TEST_START and train["date"].max() < val["date"].min()
    n_cells = int(table["grid_id"].nunique())
    y = train[TARGET_COL].astype(int)
    spw = float((y == 0).sum() / y.sum())

    rows, cand_json = [], {}
    model_dir = Path(model_dir)
    model_dir.mkdir(parents=True, exist_ok=True)
    for cand in candidates or make_candidates(spw):
        t = time.time()
        cand.fit(train)
        m = ranking_metrics(val, cand.score(val), n_cells)
        m["detik_latih"] = round(time.time() - t, 1)
        rows.append({"model": cand.name, "jenis": "model", **m})
        cand_json[cand.name] = {"params": cand.params, "ranker": cand.ranker, "catatan": cand.note, "metrics": m}
        joblib.dump(cand, model_dir / f"{cand.name}.joblib")
        print(f"  {cand.name:14s} P@10 lengkap {m['p10_lengkap']:.3f} | semua {m['p10_semua']:.3f} | "
              f"AP {m['ap']:.3f} | {m['detik_latih']}s", flush=True)
    for name, s in baseline_scores(train, val).items():
        rows.append({"model": name, "jenis": "baseline", **ranking_metrics(val, np.asarray(s, float), n_cells)})

    selected = select_model([r for r in rows if r["jenis"] == "model"])
    bench = pd.DataFrame(rows)
    bench.insert(2, "terpilih", bench["model"] == selected)
    bench.to_csv(val_csv, index=False)
    sel_path = model_dir / f"{selected}.joblib"
    result = {
        "phase": "validation_p10",
        "metrik_utama": "p10_lengkap (P@10 pada tanggal yang ke-109 selnya berlabel)",
        "aturan_pilih": "P@10 tanggal lengkap tertinggi di validasi 2024; seri -> model lebih sederhana",
        "seed": SEED, "features": FEATURES, "n_features": len(FEATURES), "n_cells": n_cells,
        "data": {k: {"n_rows": int(len(v)), "n_positive": int(v[TARGET_COL].sum()),
                     "date_min": str(v["date"].min().date()), "date_max": str(v["date"].max().date())}
                 for k, v in (("train", train), ("val", val))},
        "oracle_p10_val": oracle_p10(val, n_cells),
        "candidates": cand_json,
        "selected_model": selected,
        "selected_model_file": (str(sel_path.relative_to(ROOT)) if sel_path.is_relative_to(ROOT)
                                else str(sel_path)).replace("\\", "/"),
        "selected_model_sha256": baselines_sha(sel_path),
        "detik_total": round(time.time() - t0, 1),
    }
    Path(val_json).write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    return result, bench


def baselines_sha(path):
    import hashlib
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main(argv=None):
    argparse.ArgumentParser(description=__doc__).parse_args(argv)
    result, bench = run()
    print(bench[["model", "jenis", "terpilih", "p10_lengkap", "p10_semua", "p5_lengkap", "p20_lengkap",
                 "recall10_lengkap", "ap"]].round(3).to_string(index=False))
    print(f"\nTerpilih: {result['selected_model']} | batas atas P@10 val: {result['oracle_p10_val']}")


if __name__ == "__main__":
    main()
