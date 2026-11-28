"""Revisi 28 Nov 2026: buka TEST 2025 satu kali lagi untuk model yang dipilih lewat P@10 validasi.

Latar: test 2025 sudah dibuka 23 Nov 2026 untuk xgb_d5 (dipilih lewat AP; lihat outputs/TEST_OPENED.json dan
outputs/test_run.json). Setelah evaluasi internal, tim menetapkan P@10 sebagai metrik utama dan minimal 3 model, lalu memutuskan
(28 Nov 2026) membuka test SEKALI LAGI dengan protokol:
  1. Semua kandidat dilatih di train 2019-2023 dan model dipilih HANYA dari P@10 validasi 2024
     (src/train_p10.py); semua model dibekukan ke models/p10/*.joblib, SHA-256 dicatat.
  2. Penjaga outputs/TEST_OPENED_P10.json ditulis SEBELUM label test dibaca; bila sudah ada, modul ini menolak
     berjalan. Tidak ada pelatihan ulang, penyetelan, atau pemilihan ulang setelah test dibaca.
  3. Hasil test lama (xgb_d5) tetap dilaporkan berdampingan.

Keluaran: outputs/test_run_p10.json, outputs/test_benchmark_p10.csv, outputs/risk_scores.csv (2024-2025,
model terpilih; skor risiko + peringkat + kategori per tanggal).

Pemakaian:
    python -m src.open_test_p10
"""
import argparse
import hashlib
import json
import subprocess
from datetime import datetime, timedelta, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from src import risk_scores as rs
from src.config import ROOT
from src.open_test import precision_recall_at_k
from src.split import TEST_START, split_by_time
from src.train import TARGET_COL
from src.train_p10 import (FEATURES, K, PANEL_PATH, VAL_JSON, baseline_scores, labelled, load_model_table,
                           ranking_metrics)

GUARD = ROOT / "outputs" / "TEST_OPENED_P10.json"
TEST_JSON = ROOT / "outputs" / "test_run_p10.json"
TEST_CSV = ROOT / "outputs" / "test_benchmark_p10.csv"
RISK_CSV = ROOT / "outputs" / "risk_scores.csv"
OLD_TEST_CSV = ROOT / "outputs" / "test_benchmark.csv"
N_BOOT, BOOT_SEED = 1000, 42
WIB = timezone(timedelta(hours=7))


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def git_state():
    def g(*a):
        return subprocess.run(["git", *a], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    changed = [l for l in g("status", "--porcelain").splitlines() if l.strip()]
    return {"commit": g("rev-parse", "HEAD"), "working_tree_clean": not changed, "changed_files": changed[:20]}


def bootstrap_p10(frame, score, n_cells, n_boot=N_BOOT, seed=BOOT_SEED):
    """IK 95% persentil untuk P@10 tanggal lengkap; resample TANGGAL utuh dengan pengembalian."""
    f = pd.DataFrame({"date": frame["date"].to_numpy(), "s": score, "y": frame[TARGET_COL].to_numpy(float)})
    per_date = []
    for _, day in f.groupby("date", sort=True):
        if len(day) >= n_cells:
            per_date.append(precision_recall_at_k(day["date"], day["s"], day["y"], k=K)[f"precision_at_{K}"])
    per_date = np.asarray(per_date)
    rng = np.random.default_rng(seed)
    means = [per_date[rng.integers(0, len(per_date), len(per_date))].mean() for _ in range(n_boot)]
    lo, hi = np.percentile(means, [2.5, 97.5])
    return {"p10_lengkap_ci_low": float(lo), "p10_lengkap_ci_high": float(hi), "n_boot": n_boot, "seed": seed}


def load_candidate(path):
    """Muat model beku. train_p10 dijalankan dengan `python -m`, jadi kelasnya tersimpan sebagai
    __main__.Candidate; kelas yang sama didaftarkan ke __main__ agar file model tidak perlu dibuat ulang."""
    import __main__
    from src.train_p10 import Candidate
    if not hasattr(__main__, "Candidate"):
        __main__.Candidate = Candidate
    return joblib.load(path)


def _resume_allowed():
    """Lanjut hanya bila penjaga mencatat kegagalan SEBELUM metrik dihitung dan belum ada keluaran test."""
    g = json.loads(GUARD.read_text(encoding="utf-8"))
    return (g.get("status") == "percobaan_1_gagal_sebelum_metrik" and not g.get("dilanjutkan")
            and not TEST_JSON.exists() and not TEST_CSV.exists())


def run(force_dry=False):
    resume = False
    if GUARD.exists():
        if not _resume_allowed():
            raise SystemExit(f"{GUARD.name} sudah ada: test 2025 untuk revisi P@10 sudah dibuka. "
                             "Tidak dijalankan ulang.")
        resume = True
    frozen = json.loads(Path(VAL_JSON).read_text(encoding="utf-8"))
    model_files = {n: ROOT / "models" / "p10" / f"{n}.joblib" for n in frozen["candidates"]}
    shas = {n: sha256(p) for n, p in model_files.items()}
    if shas[frozen["selected_model"]] != frozen["selected_model_sha256"]:
        raise SystemExit("Model terpilih berubah sejak validasi (SHA-256 tidak cocok).")
    state = git_state()
    if not state["working_tree_clean"] and not force_dry:
        raise SystemExit(f"Working tree tidak bersih; commit dulu: {state['changed_files']}")

    # 1) Penjaga ditulis SEBELUM label test dibaca.
    if resume:
        g = json.loads(GUARD.read_text(encoding="utf-8"))
        if g["model_sha256"] != shas:
            raise SystemExit("SHA-256 model berbeda dari percobaan 1; tidak dilanjutkan.")
        g["dilanjutkan"] = {"at": datetime.now(WIB).isoformat(timespec="seconds"), "git": state}
        GUARD.write_text(json.dumps(g, indent=2, ensure_ascii=False), encoding="utf-8")
    guard = None if resume else {"opened_at": datetime.now(WIB).isoformat(timespec="seconds"), "mode": "test_2025_revisi_p10",
             "alasan": "Revisi setelah evaluasi internal 27 Nov 2026: metrik utama P@10 dan minimal 3 model. Test pertama dibuka "
                       "23 Nov 2026 untuk xgb_d5 (outputs/TEST_OPENED.json).",
             "selected_model": frozen["selected_model"], "model_sha256": shas,
             "validation_run_file": "outputs/validation_run_p10.json", "validation_run_sha256": sha256(VAL_JSON),
             "git": state, "note": "Test 2025 dibuka sekali untuk revisi P@10. Jangan dihapus."}
    if guard is not None:
        GUARD.write_text(json.dumps(guard, indent=2, ensure_ascii=False), encoding="utf-8")

    # 2) Bangun tabel penuh (fitur hanya memakai masa lalu), ambil train dan test.
    table = load_model_table(PANEL_PATH, include_test=True)
    parts = split_by_time(table)
    train, test = labelled(parts["train"]), labelled(parts["test"])
    assert test["date"].min() >= TEST_START
    n_cells = int(table["grid_id"].nunique())

    rows = []
    scores = {}
    for name, path in model_files.items():
        cand = load_candidate(path)
        s = cand.score(test)
        scores[name] = s
        m = ranking_metrics(test, s, n_cells)
        if name == frozen["selected_model"]:
            m.update(bootstrap_p10(test, s, n_cells))
        rows.append({"model": name, "jenis": "model", "terpilih": name == frozen["selected_model"],
                     "p10_val_lengkap": frozen["candidates"][name]["metrics"]["p10_lengkap"], **m})
    for name, s in baseline_scores(train, test).items():
        rows.append({"model": name, "jenis": "baseline", "terpilih": False,
                     **ranking_metrics(test, np.asarray(s, float), n_cells)})
    y = test[TARGET_COL].to_numpy(float)
    oracle = {"lengkap": precision_recall_at_k(test["date"], y, y, k=K, min_cells=n_cells)[f"precision_at_{K}"],
              "semua": precision_recall_at_k(test["date"], y, y, k=K)[f"precision_at_{K}"]}
    bench = pd.DataFrame(rows)
    bench.to_csv(TEST_CSV, index=False)

    old = pd.read_csv(OLD_TEST_CSV)
    old_sel = old[old["is_selected_model"]].iloc[0]
    result = {"phase": "test_2025_revisi_p10", "guard": str(GUARD.relative_to(ROOT)).replace("\\", "/"),
              "selected_model": frozen["selected_model"], "features": FEATURES,
              "data_test": {"n_rows": int(len(test)), "n_positive": int(y.sum()),
                            "date_min": str(test["date"].min().date()), "date_max": str(test["date"].max().date())},
              "oracle_p10_test": oracle,
              "hasil": {r["model"]: {k: v for k, v in r.items() if k not in ("model",)} for r in rows},
              "test_lama_23nov": {"model": old_sel["model"], "p10_lengkap": float(old_sel["precision_at_10"]),
                                  "p10_semua": float(old_sel["precision_at_10_all_dates"]),
                                  "sumber": "outputs/test_benchmark.csv"}}
    TEST_JSON.write_text(json.dumps(result, indent=2, ensure_ascii=False, default=float), encoding="utf-8")

    # 3) risk_scores.csv: model terpilih untuk semua baris 2024-2025 (bukan hanya yang berlabel).
    window = table[(table["date"] >= rs.START) & (table["date"] <= rs.END)].copy()
    sel = load_candidate(model_files[frozen["selected_model"]])
    window["risk_score"] = sel.score(window)
    window["split"] = np.where(window["date"] < TEST_START, "val", "test")
    window = rs.add_rank_and_category(window)
    window["date"] = window["date"].dt.strftime("%Y-%m-%d")
    window[[c for c in rs.OUTPUT_COLS if c in window.columns]].to_csv(RISK_CSV, index=False)
    return result, bench


def main(argv=None):
    argparse.ArgumentParser(description=__doc__).parse_args(argv)
    result, bench = run()
    print(bench[["model", "jenis", "terpilih", "p10_lengkap", "p10_semua", "p5_lengkap", "p20_lengkap",
                 "recall10_lengkap", "ap"]].round(3).to_string(index=False))
    sel = result["hasil"][result["selected_model"]]
    print(f"\nTerpilih {result['selected_model']}: P@10 test lengkap {sel['p10_lengkap']:.3f} "
          f"(IK 95% {sel['p10_lengkap_ci_low']:.3f}-{sel['p10_lengkap_ci_high']:.3f}); "
          f"test lama {result['test_lama_23nov']}; batas atas {result['oracle_p10_test']}")


if __name__ == "__main__":
    main()
