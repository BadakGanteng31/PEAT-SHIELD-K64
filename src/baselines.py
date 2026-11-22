"""Baseline sederhana sebagai pembanding model (fase VALIDASI saja).

Semua baseline dipelajari dari train (2019-2023) dan dinilai di val (2024). Test 2025 tidak
dibaca: tabel dibaca dengan train.load_train_val_table (baris 2025 dibuang sejak chunk pertama)
dan setelah split_by_time hanya train dan val yang dipakai.

Baseline:
- persistence: skor = hotspot_days_prev7 (NaN diimputasi median TRAIN).
- cell_frequency: skor = rata-rata target_7d per grid_id di TRAIN. Sel yang tidak ada di train
  mendapat laju positif train keseluruhan (nilai netral: tanpa informasi sel, bukan 0 dan bukan NaN).
- cell_frequency_plus_persistence: rata-rata dua skor di atas setelah diubah menjadi peringkat
  persentil (ECDF dengan peringkat tengah untuk seri) yang dihitung di train, lalu diterapkan ke val.
- shuffled_label_xgb_d5: konfigurasi xgb_d5 yang sama persis (train.make_candidates) dilatih pada
  train dengan target_7d diacak. Uji kewarasan: AP val harus mendekati proporsi positif val.

Pemakaian:  python -m src.baselines
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from src import evaluate, train
from src.config import ROOT
from src.split import split_by_time

TARGET_COL = train.TARGET_COL
PERSISTENCE_COL = "hotspot_days_prev7"
SHUFFLE_SEED = train.SEED

BASELINE_NAMES = ["persistence", "cell_frequency", "cell_frequency_plus_persistence",
                  "shuffled_label_xgb_d5"]
DISPLAY_ORDER = ["dummy", *BASELINE_NAMES, "xgb_d5"]


# ------------------------------------------------------------------ skor baseline

def persistence_scores(train_frame, val_frame):
    """Skor = hotspot_days_prev7; NaN diganti median TRAIN (bukan 0, bukan median val)."""
    median = train_frame[PERSISTENCE_COL].median()      # median mengabaikan NaN
    if np.isnan(median):
        raise ValueError(f"{PERSISTENCE_COL} kosong seluruhnya di train; median tidak bisa dihitung.")
    return (train_frame[PERSISTENCE_COL].fillna(median).to_numpy(float),
            val_frame[PERSISTENCE_COL].fillna(median).to_numpy(float))


def cell_frequency_scores(train_frame, val_frame):
    """Skor = rata-rata target_7d per grid_id di train. Sel baru di val -> laju positif train."""
    y = train_frame[TARGET_COL].astype(float)
    per_cell = y.groupby(train_frame["grid_id"]).mean()
    global_rate = float(y.mean())
    return (train_frame["grid_id"].map(per_cell).to_numpy(float),
            val_frame["grid_id"].map(per_cell).fillna(global_rate).to_numpy(float))


def ecdf_rank(reference, values):
    """Peringkat persentil `values` terhadap sebaran `reference` (train), dengan peringkat tengah untuk seri.

    Mengembalikan nilai di [0, 1]; nilai di bawah semua referensi -> 0, di atas semuanya -> 1.
    """
    ref = np.sort(np.asarray(reference, dtype=float))
    values = np.asarray(values, dtype=float)
    left = np.searchsorted(ref, values, side="left")
    right = np.searchsorted(ref, values, side="right")
    return (left + right) / 2 / len(ref)


def rank_average_scores(train_frame, val_frame):
    """Rata-rata peringkat ECDF (dihitung di train) dari cell_frequency dan persistence."""
    cell_train, cell_val = cell_frequency_scores(train_frame, val_frame)
    pers_train, pers_val = persistence_scores(train_frame, val_frame)
    score_train = (ecdf_rank(cell_train, cell_train) + ecdf_rank(pers_train, pers_train)) / 2
    score_val = (ecdf_rank(cell_train, cell_val) + ecdf_rank(pers_train, pers_val)) / 2
    return score_train, score_val


def shuffled_label_scores(train_frame, val_frame, features=None, n_estimators=None, n_jobs=-1):
    """Latih xgb_d5 (konfigurasi train.py) pada train dengan target diacak; beri skor val.

    Permutasi dilakukan di dalam train (seed tetap). Label val tidak dibaca sama sekali.
    scale_pos_weight tetap dihitung dari train (jumlah positif tidak berubah oleh permutasi).
    """
    features = list(train.MODEL_FEATURES if features is None else features)
    y_train = train_frame[TARGET_COL].astype(int).to_numpy()
    shuffled = train_frame.copy()
    shuffled[TARGET_COL] = np.random.default_rng(SHUFFLE_SEED).permutation(y_train)

    spw = train.compute_scale_pos_weight(y_train)
    candidate = next(c for c in train.make_candidates(spw, n_estimators=n_estimators, n_jobs=n_jobs)
                     if c.name == "xgb_d5")
    train._fit(candidate.pipeline, shuffled, features)
    return train._score(candidate.pipeline, val_frame, features)


# ------------------------------------------------------------------ evaluasi

def score_row(name, y_val, score):
    """AP val dan metrik pada ambang yang dipilih di VALIDASI (evaluate.choose_threshold)."""
    threshold = evaluate.choose_threshold(y_val, score)
    m = evaluate.compute_metrics(y_val, score, threshold)
    return {"model": name, "ap_val": m["average_precision"], "threshold": m["threshold"],
            "recall": m["recall"], "precision": m["precision"], "f2": m["f2"],
            "tn": m["tn"], "fp": m["fp"], "fn": m["fn"], "tp": m["tp"]}


def evaluate_baselines(model_table, features=None, n_estimators=None, n_jobs=-1):
    """Hitung semua baseline. Mengembalikan (DataFrame hasil, proporsi positif val)."""
    parts = split_by_time(model_table)
    train_frame, val_frame = parts["train"], parts["val"]
    del parts                                  # test tidak dipakai
    if train_frame.empty or val_frame.empty:
        raise ValueError("Train atau val kosong setelah split.")
    y_val = val_frame[TARGET_COL].astype(int).to_numpy()

    scores = {
        "persistence": persistence_scores(train_frame, val_frame)[1],
        "cell_frequency": cell_frequency_scores(train_frame, val_frame)[1],
        "cell_frequency_plus_persistence": rank_average_scores(train_frame, val_frame)[1],
        "shuffled_label_xgb_d5": shuffled_label_scores(train_frame, val_frame, features, n_estimators, n_jobs),
    }
    rows = [score_row(name, y_val, scores[name]) for name in BASELINE_NAMES]
    return pd.DataFrame(rows), float(y_val.mean())


def comparison_table(baselines, benchmark_path):
    """Gabungkan baseline dengan baris dummy dan xgb_d5 dari validation_benchmark.csv (bila ada)."""
    columns = ["model", "ap_val", "recall", "precision", "f2"]
    parts = [baselines[columns]]
    benchmark_path = Path(benchmark_path)
    if benchmark_path.exists():
        bench = pd.read_csv(benchmark_path)
        parts.append(bench.loc[bench["model"].isin(["dummy", "xgb_d5"]), columns])
    table = pd.concat(parts, ignore_index=True)
    table["model"] = pd.Categorical(table["model"], DISPLAY_ORDER, ordered=True)
    return table.sort_values("model").reset_index(drop=True)


def run(table_path=train.TABLE_PATH, out_root=ROOT, n_estimators=None, n_jobs=-1):
    table = train.load_train_val_table(table_path)
    baselines, val_rate = evaluate_baselines(table, n_estimators=n_estimators, n_jobs=n_jobs)
    out_root = Path(out_root)
    out_path = out_root / "outputs" / "baseline_benchmark.csv"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    baselines.to_csv(out_path, index=False)
    comparison = comparison_table(baselines, out_root / "outputs" / "validation_benchmark.csv")
    return baselines, comparison, val_rate, out_path


def main(argv=None):
    parser = argparse.ArgumentParser(description="Baseline pembanding (train 2019-2023, val 2024).")
    parser.add_argument("--table", default=str(train.TABLE_PATH), help="path model_table.csv")
    parser.add_argument("--out-root", default=str(ROOT), help="folder dasar keluaran")
    parser.add_argument("--n-estimators", type=int, default=None, help="kecilkan jumlah pohon (uji cepat)")
    args = parser.parse_args(argv)

    _, comparison, val_rate, out_path = run(args.table, args.out_root, args.n_estimators)
    pd.set_option("display.width", 200)
    print(comparison.round(4).to_string(index=False))
    print(f"\nProporsi positif val (AP acuan kelas acak): {val_rate:.4f}")
    print(f"Ditulis: {out_path}")


if __name__ == "__main__":
    main()
