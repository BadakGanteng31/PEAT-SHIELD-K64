"""D5: pembukaan test 2025 SATU KALI, dengan model, fitur, dan threshold yang dibekukan.

Yang dibekukan (dibaca apa adanya, tidak dihitung ulang, tidak dilatih ulang):
- models/selected_model.joblib   : pipeline terlatih dari src.train (fase validasi)
- outputs/validation_run.json    : nama model terpilih, daftar fitur, dan threshold (dipilih di VALIDASI 2024)

Dua mode:
    python -m src.open_test --dry-run   # latihan: VALIDASI 2024 dipakai sebagai pengganti test;
                                        # semua keluaran berawalan dryrun_; tidak menyentuh guard;
                                        # baris 2025 tidak pernah dibaca.
    python -m src.open_test             # PEMBUKAAN SUNGGUHAN. Hanya boleh sekali (aturan proyek nomor 2).

Mode sungguhan menulis outputs/TEST_OPENED.json LEBIH DULU (waktu, commit git, hash artefak, threshold),
baru membaca baris 2025. Bila berkas itu sudah ada, program berhenti. Tidak ada opsi --force.

Skor disebut "skor risiko" (predict_proba[:, 1], belum dikalibrasi), bukan probabilitas.
"""
import argparse
import hashlib
import json
import subprocess
import sys
from datetime import datetime
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
import xgboost
from sklearn.metrics import average_precision_score

from src import baselines, evaluate, train
from src.config import ROOT
from src.split import TEST_END, TEST_START, VAL_END, split_by_time

TARGET_COL = train.TARGET_COL
TOP_K = 10                       # k utama: 10 sel teratas per tanggal (dari sekitar 109 sel gambut)
K_VALUES = (5, 10, 20, 30)       # kurva k; ditetapkan sebelum test dibuka, tidak boleh diubah sesudahnya
MAIN_METRIC = "ap_tanggal_lengkap"   # metrik utama (ditetapkan 23 November 2026, sebelum test dibuka)
AP_ALL_ROWS_NOTE = ("Pendukung; optimis karena label negatif dibuang di sekitar hari satelit tidak merekam "
                    "(positif tetap dipertahankan).")
N_BOOT = 1000
BOOT_SEED = 42
BOOT_LEVEL = 0.95
GUARD_NAME = "TEST_OPENED.json"
DRY_PREFIX = "dryrun_"
BASELINE_ORDER = ["dummy", "persistence", "cell_frequency", "cell_frequency_plus_persistence"]
PREDICTION_COLS = ["grid_id", "date", "lat_center", "lon_center", "risk_score", "target_7d"]
SCORE_NOTE = "risk_score = predict_proba[:, 1]; skor risiko belum terkalibrasi, bukan probabilitas."


class PembukaanGandaError(RuntimeError):
    """Test 2025 sudah pernah dibuka (outputs/TEST_OPENED.json ada)."""


# ------------------------------------------------------------------ jalur, hash, git

def output_paths(out_root, dry_run):
    out_root = Path(out_root)
    prefix = DRY_PREFIX if dry_run else ""
    return {
        "guard": out_root / "outputs" / GUARD_NAME,
        "run_json": out_root / "outputs" / f"{prefix}test_run.json",
        "benchmark_csv": out_root / "outputs" / f"{prefix}test_benchmark.csv",
        "predictions": out_root / "data" / "processed" / f"{prefix}test_predictions.csv",
        "model": out_root / "models" / "selected_model.joblib",
        "validation_run": out_root / "outputs" / "validation_run.json",
    }


def sha256_of(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def git_state(root):
    """Hash commit HEAD dan apakah working tree bersih. None bila git tidak tersedia."""
    def _git(*args):
        try:
            done = subprocess.run(["git", *args], cwd=str(root), capture_output=True, text=True, timeout=60)
        except (OSError, subprocess.SubprocessError):
            return None
        return done.stdout.strip() if done.returncode == 0 else None

    commit = _git("rev-parse", "HEAD")
    status = _git("status", "--porcelain")
    changed = [] if status is None else status.splitlines()
    return {"commit": commit,
            "working_tree_clean": None if status is None else len(changed) == 0,
            "n_changed_files": None if status is None else len(changed),
            "changed_files_first_20": changed[:20]}


def now_iso():
    return datetime.now().astimezone().isoformat(timespec="seconds")


def _plain(obj):
    """Ubah ke tipe JSON biasa; NaN/inf menjadi null (bukan 0)."""
    if isinstance(obj, dict):
        return {str(k): _plain(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_plain(v) for v in obj]
    if isinstance(obj, (bool, np.bool_)):
        return bool(obj)
    if isinstance(obj, (int, np.integer)):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        return float(obj) if np.isfinite(obj) else None
    if isinstance(obj, pd.Timestamp):
        return str(obj.date())
    return obj


def write_json(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(_plain(payload), indent=2, ensure_ascii=False), encoding="utf-8")


# ------------------------------------------------------------------ guard

def check_guard(guard_path):
    """Berhenti bila test sudah pernah dibuka. Tidak ada jalan pintas di kode."""
    if Path(guard_path).exists():
        when = "waktu tidak terbaca"
        try:
            when = json.loads(Path(guard_path).read_text(encoding="utf-8")).get("opened_at", when)
        except (OSError, ValueError):
            pass
        raise PembukaanGandaError(
            f"Test 2025 sudah dibuka ({when}); {guard_path} ada. Test hanya dibuka SEKALI (aturan proyek "
            "nomor 2) dan tidak ada opsi --force. Jangan menjalankan ulang test untuk memperbaiki skor. "
            "Untuk latihan, pakai --dry-run."
        )


def write_guard(guard_path, payload):
    """Tulis guard secara eksklusif ('x'); gagal bila berkas muncul di antara pemeriksaan dan penulisan."""
    guard_path = Path(guard_path)
    guard_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        with open(guard_path, "x", encoding="utf-8") as handle:
            handle.write(json.dumps(_plain(payload), indent=2, ensure_ascii=False))
    except FileExistsError:
        check_guard(guard_path)
        raise


# ------------------------------------------------------------------ artefak beku

def load_frozen(paths):
    """Baca model terpilih, fitur, dan threshold dari validation_run.json. Tidak ada yang dihitung ulang."""
    run = json.loads(Path(paths["validation_run"]).read_text(encoding="utf-8"))
    selected = run["selected_model"]
    threshold = float(run["threshold"])
    candidate_threshold = float(run["candidates"][selected]["metrics"]["threshold"])
    if threshold != candidate_threshold:
        raise ValueError(f"validation_run.json tidak konsisten: threshold {threshold} != threshold "
                         f"kandidat {selected} ({candidate_threshold}).")
    features = list(run["features"])
    if not features:
        raise ValueError("validation_run.json: daftar fitur kosong.")
    return {"run": run, "selected": selected, "threshold": threshold, "features": features,
            "model": joblib.load(paths["model"]),
            "model_sha256": sha256_of(paths["model"]),
            "validation_run_sha256": sha256_of(paths["validation_run"])}


def verify_frozen_on_validation(frozen, val_frame):
    """Pastikan joblib dan validation_run.json cocok: skor ulang VALIDASI harus sama dengan catatan.

    Memakai val saja (bukan test). Gagal keras bila AP atau confusion matrix beda, supaya model yang
    salah tidak membuka test.
    """
    expected = frozen["run"]["candidates"][frozen["selected"]]["metrics"]
    y_val = val_frame[TARGET_COL].astype(int).to_numpy()
    score = train._score(frozen["model"], val_frame, frozen["features"])
    got = evaluate.compute_metrics(y_val, score, frozen["threshold"])
    problems = []
    if abs(got["average_precision"] - expected["average_precision"]) > 1e-6:
        problems.append(f"AP val {got['average_precision']:.8f} != catatan {expected['average_precision']:.8f}")
    for key in ("tn", "fp", "fn", "tp"):
        if got[key] != expected[key]:
            problems.append(f"{key} val {got[key]} != catatan {expected[key]}")
    if problems:
        raise ValueError("Model beku tidak cocok dengan validation_run.json: " + "; ".join(problems))
    return {"average_precision": got["average_precision"], "tn": got["tn"], "fp": got["fp"],
            "fn": got["fn"], "tp": got["tp"], "cocok_dengan_validation_run": True}


# ------------------------------------------------------------------ baseline (parameter dari TRAIN saja)

def score_baselines(train_frame, other_frame):
    """Skor baseline untuk `other_frame`; semua parameter dipelajari dari train_frame.

    Label other_frame tidak dibaca. dummy = laju positif train (konstan).
    """
    prior = float(train_frame[TARGET_COL].astype(float).mean())
    return {
        "dummy": np.full(len(other_frame), prior),
        "persistence": baselines.persistence_scores(train_frame, other_frame)[1],
        "cell_frequency": baselines.cell_frequency_scores(train_frame, other_frame)[1],
        "cell_frequency_plus_persistence": baselines.rank_average_scores(train_frame, other_frame)[1],
    }


def baseline_thresholds(train_frame, val_frame):
    """Threshold tiap baseline dari VALIDASI (choose_threshold pada skor val), bukan dari test."""
    y_val = val_frame[TARGET_COL].astype(int).to_numpy()
    scores = score_baselines(train_frame, val_frame)
    return {name: evaluate.choose_threshold(y_val, scores[name]) for name in BASELINE_ORDER}


# ------------------------------------------------------------------ metrik peringkat per tanggal dan bootstrap

def topk_expected_hits(score, y, k):
    """Jumlah positif yang diharapkan di k skor tertinggi satu tanggal; seri di batas dipecah acak (nilai harapan).

    Mengembalikan (hits, k_efektif). Seri di batas ke-k dihitung sebagai proporsi, jadi hasil tidak
    bergantung urutan baris atau grid_id.
    """
    score = np.asarray(score, dtype=float)
    y = np.asarray(y, dtype=float)
    k = min(int(k), len(score))
    cutoff = np.sort(score)[::-1][k - 1]
    above = score > cutoff
    tied = score == cutoff
    n_above = int(above.sum())
    hits = float(y[above].sum()) + (k - n_above) * float(y[tied].sum()) / int(tied.sum())
    return hits, k


def precision_recall_at_k(dates, score, y, k=TOP_K, min_cells=None):
    """precision@k dan recall@k per tanggal, dirata-ratakan di tanggal yang dihitung.

    min_cells: hanya tanggal dengan sedikitnya sebanyak itu sel berlabel yang dihitung (None = semua).
    Alasan: label target_7d dibuang (NaN) bila jendela t+1..t+7 mencakup hari FIRMS kosong dan tidak
    ada hotspot yang teramati, sedangkan positif tetap ada. Tanggal seperti itu hanya memuat sedikit
    sel dan semuanya positif, sehingga top-k-nya terlalu mudah.

    precision@k dirata-ratakan di tanggal yang dihitung. recall@k hanya di tanggal yang punya minimal
    satu positif (tanpa positif, recall tidak terdefinisi dan tidak dihitung sebagai 0).
    """
    frame = pd.DataFrame({"date": np.asarray(dates), "score": np.asarray(score, dtype=float),
                          "y": np.asarray(y, dtype=float)})
    precisions, recalls, skipped = [], [], 0
    for _, day in frame.groupby("date", sort=True):
        if min_cells is not None and len(day) < min_cells:
            skipped += 1
            continue
        hits, k_eff = topk_expected_hits(day["score"].to_numpy(), day["y"].to_numpy(), k)
        precisions.append(hits / k_eff)
        positives = float(day["y"].sum())
        if positives > 0:
            recalls.append(hits / positives)
    return {f"precision_at_{k}": float(np.mean(precisions)) if precisions else float("nan"),
            f"recall_at_{k}": float(np.mean(recalls)) if recalls else float("nan"),
            "k": int(k), "n_dates": len(precisions), "n_dates_with_positive": len(recalls),
            "n_dates_skipped_partial": skipped}


def complete_date_mask(dates, n_cells):
    """True untuk baris yang tanggalnya punya sedikitnya n_cells sel berlabel (tanggal berlabel lengkap)."""
    series = pd.Series(np.asarray(dates))
    per_date = series.map(series.value_counts())
    return (per_date >= n_cells).to_numpy()


def ap_on_mask(y, score, mask):
    """AP pada subset baris `mask`; NaN bila subset kosong atau tanpa positif."""
    y = np.asarray(y)
    mask = np.asarray(mask, dtype=bool)
    if not mask.any() or y[mask].sum() == 0:
        return float("nan")
    return float(average_precision_score(y[mask], np.asarray(score, dtype=float)[mask]))


def label_coverage(dates, y, n_cells):
    """Ringkasan tanggal berlabel tidak lengkap dan positif yang berada di dalamnya.

    Tanggal tidak lengkap = tanggal dengan kurang dari n_cells sel berlabel (sisanya NaN lalu dibuang;
    lihat catatan label di features.add_target). Persentase dalam skala 0-100.
    """
    y = np.asarray(y, dtype=int)
    complete = complete_date_mask(dates, n_cells)
    incomplete = ~complete
    dates = np.asarray(dates)
    n_dates = int(len(np.unique(dates)))
    n_dates_complete = int(len(np.unique(dates[complete])))
    n_positive = int(y.sum())
    positive_incomplete = int(y[incomplete].sum())

    def pct(part, whole):
        return float(100.0 * part / whole) if whole > 0 else float("nan")

    return {
        "n_cells_required": int(n_cells),
        "n_dates": n_dates, "n_dates_complete": n_dates_complete,
        "n_dates_incomplete": n_dates - n_dates_complete,
        "n_rows": int(len(y)), "n_rows_in_incomplete_dates": int(incomplete.sum()),
        "pct_rows_in_incomplete_dates": pct(int(incomplete.sum()), len(y)),
        "n_positive": n_positive, "n_positive_in_incomplete_dates": positive_incomplete,
        "pct_positive_in_incomplete_dates": pct(positive_incomplete, n_positive),
        "positive_rate_complete_dates": pct(int(y[complete].sum()), int(complete.sum())) / 100
        if complete.any() else float("nan"),
        "positive_rate_incomplete_dates": pct(positive_incomplete, int(incomplete.sum())) / 100
        if incomplete.any() else float("nan"),
    }


def bootstrap_ap_ci(dates, y, score, n_boot=N_BOOT, seed=BOOT_SEED, level=BOOT_LEVEL):
    """Interval kepercayaan persentil untuk AP; resample TANGGAL utuh (blok per tanggal) dengan pengembalian.

    Replikasi tanpa positif dilewati (AP tak terdefinisi) dan dihitung di n_boot_valid.
    """
    dates = np.asarray(dates)
    y = np.asarray(y, dtype=int)
    score = np.asarray(score, dtype=float)
    _, inverse = np.unique(dates, return_inverse=True)
    order = np.argsort(inverse, kind="stable")
    boundaries = np.flatnonzero(np.diff(inverse[order])) + 1
    blocks = np.split(order, boundaries)
    n_dates = len(blocks)

    rng = np.random.default_rng(seed)
    aps = []
    for _ in range(n_boot):
        draw = rng.integers(0, n_dates, n_dates)
        idx = np.concatenate([blocks[i] for i in draw])
        y_boot = y[idx]
        if y_boot.sum() == 0:
            continue
        aps.append(average_precision_score(y_boot, score[idx]))
    if not aps:
        low = high = float("nan")
    else:
        low, high = np.percentile(aps, [100 * (1 - level) / 2, 100 * (1 + level) / 2])
    return {"ap_ci_low": float(low), "ap_ci_high": float(high), "level": level, "n_boot": int(n_boot),
            "n_boot_valid": len(aps), "seed": int(seed), "n_dates": n_dates,
            "method": "persentil; resample antar-TANGGAL (blok tanggal utuh) dengan pengembalian"}


# ------------------------------------------------------------------ evaluasi satu bingkai data

def evaluate_frame(frozen, train_frame, val_frame, eval_frame, n_boot=N_BOOT):
    """Hitung semua metrik pada `eval_frame` (test, atau val pada --dry-run).

    Threshold model = threshold beku. Threshold baseline = dari skor VALIDASI. Tidak ada pelatihan.
    Mengembalikan (metrik JSON, DataFrame benchmark, DataFrame prediksi).
    """
    y = eval_frame[TARGET_COL].astype(int).to_numpy()
    dates = eval_frame["date"].to_numpy()
    model_score = train._score(frozen["model"], eval_frame, frozen["features"])
    base_scores = score_baselines(train_frame, eval_frame)
    base_thresholds = baseline_thresholds(train_frame, val_frame)

    entries = {frozen["selected"]: (model_score, frozen["threshold"], "beku dari validation_run.json")}
    for name in BASELINE_ORDER:
        entries[name] = (base_scores[name], base_thresholds[name], "dipilih di validasi (choose_threshold)")

    ci = bootstrap_ap_ci(dates, y, model_score, n_boot=n_boot)
    n_cells = int(eval_frame["grid_id"].nunique())
    complete = complete_date_mask(dates, n_cells)
    coverage = label_coverage(dates, y, n_cells)
    if complete.any() and y[complete].sum() > 0:
        ci_complete = bootstrap_ap_ci(dates[complete], y[complete], model_score[complete], n_boot=n_boot)
    else:
        ci_complete = {"ap_ci_low": float("nan"), "ap_ci_high": float("nan"), "level": BOOT_LEVEL,
                       "n_boot": int(n_boot), "n_boot_valid": 0, "seed": BOOT_SEED, "n_dates": 0,
                       "method": "tidak dihitung: tidak ada tanggal berlabel lengkap dengan positif"}
    metrics, rows = {}, []
    for name, (score, threshold, source) in entries.items():
        m = evaluate.compute_metrics(y, score, threshold)
        m["average_precision_complete_dates"] = ap_on_mask(y, score, complete)
        by_k, k_columns = {}, {}
        for k in K_VALUES:
            full = precision_recall_at_k(dates, score, y, k, min_cells=n_cells)    # utama: tanggal sel lengkap
            every = precision_recall_at_k(dates, score, y, k)                      # pembanding: semua tanggal
            by_k[str(k)] = {
                "precision": full[f"precision_at_{k}"], "recall": full[f"recall_at_{k}"],
                "precision_all_dates": every[f"precision_at_{k}"], "recall_all_dates": every[f"recall_at_{k}"],
                "n_dates": full["n_dates"], "n_dates_with_positive": full["n_dates_with_positive"],
                "n_dates_all": every["n_dates"], "n_dates_all_with_positive": every["n_dates_with_positive"],
            }
            k_columns[f"precision_at_{k}"] = full[f"precision_at_{k}"]
            k_columns[f"recall_at_{k}"] = full[f"recall_at_{k}"]
            k_columns[f"precision_at_{k}_all_dates"] = every[f"precision_at_{k}"]
            k_columns[f"recall_at_{k}_all_dates"] = every[f"recall_at_{k}"]
        m["by_k"] = by_k
        m[f"precision_at_{TOP_K}"] = by_k[str(TOP_K)]["precision"]                  # k = 10 tetap yang utama
        m[f"recall_at_{TOP_K}"] = by_k[str(TOP_K)]["recall"]
        m["threshold_source"] = source
        is_model = name == frozen["selected"]
        if is_model:
            m["ap_ci_low"], m["ap_ci_high"] = ci["ap_ci_low"], ci["ap_ci_high"]
            m["ap_tanggal_lengkap_ci_low"] = ci_complete["ap_ci_low"]
            m["ap_tanggal_lengkap_ci_high"] = ci_complete["ap_ci_high"]
        metrics[name] = m
        rows.append({
            "model": name, "is_selected_model": is_model,
            "ap_tanggal_lengkap": m["average_precision_complete_dates"],       # METRIK UTAMA
            "ap_tanggal_lengkap_ci_low": ci_complete["ap_ci_low"] if is_model else np.nan,
            "ap_tanggal_lengkap_ci_high": ci_complete["ap_ci_high"] if is_model else np.nan,
            "ap": m["average_precision"],                                       # pendukung (optimis)
            "ap_ci_low": ci["ap_ci_low"] if is_model else np.nan,
            "ap_ci_high": ci["ap_ci_high"] if is_model else np.nan,
            "threshold": m["threshold"], "threshold_source": source,
            "recall": m["recall"], "precision": m["precision"], "f2": m["f2"],
            "tn": m["tn"], "fp": m["fp"], "fn": m["fn"], "tp": m["tp"],
            **k_columns,
        })

    predictions = eval_frame[["grid_id", "date", "lat_center", "lon_center"]].copy()
    predictions["risk_score"] = model_score
    predictions[TARGET_COL] = y
    predictions = predictions.sort_values(["date", "grid_id"], kind="stable").reset_index(drop=True)[PREDICTION_COLS]

    summary = {
        "n_rows": int(len(eval_frame)), "n_positive": int(y.sum()), "positive_rate": float(y.mean()),
        "date_min": str(eval_frame["date"].min().date()), "date_max": str(eval_frame["date"].max().date()),
        "n_dates": int(eval_frame["date"].nunique()), "n_cells": int(eval_frame["grid_id"].nunique()),
    }
    selected_metrics = metrics[frozen["selected"]]
    metrik_utama = {
        "nama": MAIN_METRIC, "model": frozen["selected"],
        "nilai": selected_metrics["average_precision_complete_dates"],
        "ci95_low": ci_complete["ap_ci_low"], "ci95_high": ci_complete["ap_ci_high"],
        "bootstrap": ci_complete,
        "definisi": f"AP pada tanggal dengan seluruh {n_cells} sel berlabel.",
        "pendukung_ap_semua_baris": {
            "nilai": selected_metrics["average_precision"], "ci95_low": ci["ap_ci_low"],
            "ci95_high": ci["ap_ci_high"], "catatan": AP_ALL_ROWS_NOTE},
    }
    return ({"metrik_utama": metrik_utama, "summary": summary, "label_coverage": coverage, "metrics": metrics,
             "bootstrap": ci, "bootstrap_tanggal_lengkap": ci_complete},
            pd.DataFrame(rows), predictions)


def assert_eval_dates(eval_frame, dry_run):
    """Pengaman: dry-run hanya boleh memuat tanggal val; mode sungguhan hanya tanggal test."""
    if eval_frame.empty:
        raise ValueError("Data evaluasi kosong.")
    low, high = eval_frame["date"].min(), eval_frame["date"].max()
    if dry_run and high > VAL_END:
        raise AssertionError(f"--dry-run memuat tanggal {high.date()} setelah val; test tidak boleh tersentuh.")
    if not dry_run and (low < TEST_START or high > TEST_END):
        raise AssertionError(f"Data test di luar 2025: {low.date()}..{high.date()}.")


def read_test_rows(path):
    """Baca baris 2025 saja dari model_table.csv. HANYA dipanggil di mode sungguhan, setelah guard ditulis."""
    kept = []
    for chunk in pd.read_csv(path, parse_dates=["date"], chunksize=train.READ_CHUNK_ROWS):
        kept.append(chunk[chunk["date"] >= TEST_START])
    return pd.concat(kept, ignore_index=True)


# ------------------------------------------------------------------ alur utama

def run(table_path=train.TABLE_PATH, out_root=ROOT, dry_run=False, n_boot=N_BOOT):
    """Jalankan evaluasi. Mode sungguhan menulis guard sebelum label test dibaca."""
    out_root = Path(out_root)
    paths = output_paths(out_root, dry_run)
    if not dry_run:
        check_guard(paths["guard"])

    # --- bagian yang tidak butuh test: artefak beku, train, val (load_train_val_table membuang 2025)
    frozen = load_frozen(paths)
    parts = split_by_time(train.load_train_val_table(table_path))
    train_frame, val_frame = parts["train"], parts["val"]
    del parts
    if train_frame.empty or val_frame.empty:
        raise ValueError("Train atau val kosong setelah split.")
    verification = verify_frozen_on_validation(frozen, val_frame)
    baseline_thresholds(train_frame, val_frame)        # gagal di sini (sebelum guard) bila validasi bermasalah

    opened_at = now_iso()
    git = git_state(out_root)
    guard_payload = {
        "opened_at": opened_at, "mode": "test_2025",
        "git": git,
        "model_file": "models/selected_model.joblib", "model_sha256": frozen["model_sha256"],
        "validation_run_file": "outputs/validation_run.json",
        "validation_run_sha256": frozen["validation_run_sha256"],
        "selected_model": frozen["selected"], "threshold": frozen["threshold"],
        "threshold_source": "outputs/validation_run.json (dipilih di validasi 2024; tidak dihitung ulang)",
        "note": "Test 2025 dibuka sekali. Berkas ini ditulis sebelum label test dibaca. Jangan dihapus.",
    }

    if dry_run:
        eval_frame, split_name = val_frame, "val (pengganti test; --dry-run)"
    else:
        write_guard(paths["guard"], guard_payload)      # SEBELUM label test dibaca
        try:
            full = pd.concat([train.load_train_val_table(table_path), read_test_rows(table_path)],
                             ignore_index=True)
            eval_frame = split_by_time(full)["test"]
            del full
        except Exception:
            print(f"PERINGATAN: error setelah guard ditulis. {paths['guard']} tetap ada; "
                  "keputusan membuka ulang ada di tim, bukan di kode.", file=sys.stderr)
            raise
        split_name = "test 2025"
    assert_eval_dates(eval_frame, dry_run)

    result_core, benchmark, predictions = evaluate_frame(frozen, train_frame, val_frame, eval_frame, n_boot)
    versions = {"python": sys.version.split()[0], "pandas": pd.__version__, "numpy": np.__version__,
                "scikit-learn": sklearn.__version__, "xgboost": xgboost.__version__}
    result = {
        "phase": "dry_run_validation_as_stand_in" if dry_run else "test_2025",
        "dry_run": dry_run, "evaluated_on": split_name, "created_at": now_iso(), "opened_at": opened_at,
        "selected_model": frozen["selected"], "features": frozen["features"],
        "threshold": {"value": frozen["threshold"],
                      "source": "outputs/validation_run.json; dipilih di validasi 2024 dengan choose_threshold, "
                                "dipakai apa adanya (tidak dihitung ulang, tidak disetel dengan data test)"},
        "baseline_threshold_note": "Threshold baseline dipilih dari skor VALIDASI baseline itu sendiri; "
                                   "parameter baseline dipelajari dari TRAIN saja.",
        "top_k": TOP_K, "k_values": list(K_VALUES),
        "metrics_note": "Metrik utama: ap_tanggal_lengkap (AP pada tanggal dengan seluruh sel berlabel; CI 95% "
                        "bootstrap antar-tanggal). Pendukung: AP semua baris (ap; optimis karena label negatif dibuang "
                        "di sekitar hari satelit tidak merekam), precision@k dan recall@k (k utama = 10; kurva k = 5, "
                        "10, 20, 30) pada tanggal berlabel lengkap, dan recall/precision/F2 pada threshold dari "
                        "validasi. Ditetapkan 23 November 2026, sebelum test dibuka.",
        "top_k_note": "k sel teratas per tanggal; seri di batas dihitung sebagai nilai harapan pemecahan acak; "
                      "recall@k hanya di tanggal yang punya positif. Nilai utama (precision_at_k, recall_at_k) "
                      "hanya memakai tanggal dengan seluruh sel berlabel; tanggal yang sebagian selnya NaN "
                      "(jendela label menyentuh hari FIRMS kosong; sisanya hanya positif) tidak dihitung. "
                      "Nilai semua tanggal ada di 'by_k' (kunci *_all_dates) dan kolom *_all_dates sebagai pembanding.",
        **result_core,
        "bootstrap_caveat": "Resample tanggal tidak menangkap korelasi antar tanggal berdekatan "
                            "(label t+1..t+7 saling tumpang tindih); interval kemungkinan terlalu sempit.",
        "validation_reproduction": verification,
        "hashes": {"selected_model.joblib": frozen["model_sha256"],
                   "validation_run.json": frozen["validation_run_sha256"]},
        "git": git, "guard_file": None if dry_run else "outputs/TEST_OPENED.json",
        "score_note": SCORE_NOTE,
        "versions": versions,
        "versions_validation": frozen["run"].get("versions"),
    }

    for key in ("run_json", "benchmark_csv", "predictions"):
        paths[key].parent.mkdir(parents=True, exist_ok=True)
    write_json(paths["run_json"], result)
    benchmark.to_csv(paths["benchmark_csv"], index=False)
    predictions.to_csv(paths["predictions"], index=False, date_format="%Y-%m-%d")
    return result, benchmark, predictions, paths


def format_summary(result, benchmark, paths):
    summary = result["evaluated_on"]
    data = result["summary"]
    lines = []
    if result["dry_run"]:
        lines.append("*** DRY-RUN: ini VALIDASI 2024 sebagai pengganti, BUKAN hasil test. Test 2025 tidak dibuka. ***")
    else:
        lines.append("*** TEST 2025 DIBUKA. Jangan dijalankan ulang untuk memperbaiki skor. ***")
    main = result["metrik_utama"]
    lines.append(f"METRIK UTAMA - {main['nama']} ({main['model']}): {main['nilai']:.4f} "
                 f"(CI 95% [{main['ci95_low']:.4f}, {main['ci95_high']:.4f}]; bootstrap antar-tanggal, "
                 f"{main['bootstrap']['n_boot_valid']}/{main['bootstrap']['n_boot']} replikasi, "
                 f"seed {main['bootstrap']['seed']})")
    lines.append(f"Pendukung - AP semua baris: {main['pendukung_ap_semua_baris']['nilai']:.4f} "
                 f"(optimis: label negatif dibuang di sekitar hari satelit tidak merekam)")
    lines.append(f"Dievaluasi pada: {summary} | baris {data['n_rows']} | positif {data['n_positive']} "
                 f"({data['positive_rate']:.4f}) | {data['date_min']}..{data['date_max']} | "
                 f"{data['n_dates']} tanggal, {data['n_cells']} sel")
    lines.append(f"Model: {result['selected_model']} | threshold beku: {result['threshold']['value']:.4f}")
    head = ["model", "ap_tanggal_lengkap", "ap_tanggal_lengkap_ci_low", "ap_tanggal_lengkap_ci_high",
            "ap", "ap_ci_low", "ap_ci_high", "threshold", "recall", "precision", "f2",
            "tn", "fp", "fn", "tp"]
    k_main = [f"{kind}_at_{k}" for k in K_VALUES for kind in ("precision", "recall")]
    k_all = [f"{c}_all_dates" for c in k_main]
    with pd.option_context("display.width", 250, "display.max_columns", 40):
        lines.append(benchmark[head].round(4).to_string(index=False))
        lines.append("\nPrecision@k dan recall@k per tanggal - tanggal berlabel LENGKAP (utama; k = 10 yang utama):")
        lines.append(benchmark[["model", *k_main]].round(4).to_string(index=False))
        lines.append("\nPrecision@k dan recall@k per tanggal - SEMUA tanggal (pembanding; condong optimis):")
        lines.append(benchmark[["model", *k_all]].round(4).to_string(index=False))
    cov = result["label_coverage"]
    lines.append(f"\nCakupan label: {cov['n_dates_incomplete']} dari {cov['n_dates']} tanggal tidak berlabel lengkap "
                 f"(< {cov['n_cells_required']} sel); {cov['n_rows_in_incomplete_dates']} baris "
                 f"({cov['pct_rows_in_incomplete_dates']:.2f}% baris).")
    lines.append(f"Positif di tanggal tidak lengkap: {cov['n_positive_in_incomplete_dates']} dari {cov['n_positive']} "
                 f"({cov['pct_positive_in_incomplete_dates']:.2f}% dari semua positif); laju positif tanggal lengkap "
                 f"{cov['positive_rate_complete_dates']:.4f}, tanggal tidak lengkap "
                 f"{cov['positive_rate_incomplete_dates']:.4f}.")
    ci = result["bootstrap"]
    lines.append(f"AP semua baris model 95% CI: [{ci['ap_ci_low']:.4f}, {ci['ap_ci_high']:.4f}] "
                 f"({ci['n_boot_valid']}/{ci['n_boot']} replikasi, resample antar-tanggal, seed {ci['seed']})")
    lines.append(f"Prevalensi (AP acuan kelas acak): {data['positive_rate']:.4f}")
    lines.append("Skor adalah skor risiko, bukan probabilitas.")
    for label in ("run_json", "benchmark_csv", "predictions"):
        lines.append(f"  {label}: {paths[label]}")
    return "\n".join(lines)


def build_parser():
    parser = argparse.ArgumentParser(
        description="Pembukaan test 2025 satu kali (model, fitur, threshold dibekukan dari validasi).")
    parser.add_argument("--dry-run", action="store_true",
                        help="latihan: pakai VALIDASI 2024 sebagai pengganti; keluaran berawalan dryrun_; "
                             "tidak menyentuh guard")
    return parser


def main(argv=None):
    args = build_parser().parse_args(argv)
    try:
        result, benchmark, _, paths = run(dry_run=args.dry_run)
    except PembukaanGandaError as error:
        print(f"BERHENTI: {error}", file=sys.stderr)
        sys.exit(1)
    print(format_summary(result, benchmark, paths))


if __name__ == "__main__":
    main()
