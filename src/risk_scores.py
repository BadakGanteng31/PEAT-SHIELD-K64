"""D7: skor risiko per grid-hari untuk peta prioritas (kontrak nomor 6 di CLAUDE.md).

Menulis outputs/risk_scores.csv dan outputs/risk_scores_catatan.md.

PENTING: risk_score adalah SKOR RISIKO (predict_proba[:, 1] dari model terpilih), belum dikalibrasi,
BUKAN probabilitas. Hotspot terdeteksi bukan kebakaran pasti; label 0 berarti tidak terdeteksi.

Model, fitur, dan threshold BEKU: models/selected_model.joblib dan outputs/validation_run.json.
Modul ini tidak melatih, menyetel, atau menghitung ulang threshold. Threshold (0,4221) hanya untuk
metrik di open_test.py, bukan untuk peta; threshold bergeser antar tahun, jadi peta memakai PERINGKAT.

Modul ini hanya boleh jalan SESUDAH test dibuka: bila outputs/TEST_OPENED.json belum ada, program
berhenti sebelum membaca tabel apa pun. (Jangan menjalankan open_test dari sini.)

Cakupan: SEMUA baris tanggal 2024-01-01 .. 2025-12-31 pada data/processed/model_table.csv, termasuk baris
yang target_7d-nya NaN (7 hari terakhir tiap tahun, embargo, dan tanggal berlabel tidak lengkap), supaya
tiap tanggal memuat seluruh sel. Kolom:
    grid_id, date, lat_center, lon_center, risk_score,
    split       "val" untuk tahun 2024, "test" untuk tahun 2025 (menurut tahun kalender; baris embargo
                25-31 Desember 2024 ikut berlabel "val" tetapi tidak dipakai dalam metrik),
    target_7d   boleh NaN (tidak diketahui, bukan 0),
    peringkat   1 = skor tertinggi pada tanggal itu; seri: grid_id urut naik (deterministik),
    kategori    "tinggi" bila peringkat <= 10, "sedang" bila 11..30, "rendah" selebihnya
                (konstanta RANK_HIGH_MAX = 10 dan RANK_MEDIUM_MAX = 30).

Pemakaian:  python -m src.risk_scores
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from src import open_test, train
from src.config import ROOT
from src.split import TEST_START

START = pd.Timestamp("2024-01-01")
END = pd.Timestamp("2025-12-31")
RANK_HIGH_MAX = 10        # peringkat 1..10 -> "tinggi"
RANK_MEDIUM_MAX = 30      # peringkat 11..30 -> "sedang"; sisanya "rendah"
CATEGORIES = ("tinggi", "sedang", "rendah")
CONSISTENCY_TOL = 1e-9
OUTPUT_COLS = ["grid_id", "date", "lat_center", "lon_center", "risk_score", "split", "target_7d",
               "peringkat", "kategori"]
CONTRACT_REQUIRED = ["grid_id", "date", "lat_center", "lon_center", "risk_score", "split"]
SCORE_NOTE = "risk_score = predict_proba[:, 1]; skor risiko belum terkalibrasi, bukan probabilitas."


class BelumDibukaError(RuntimeError):
    """outputs/TEST_OPENED.json belum ada: skor 2025 tidak boleh dibuat."""


class KonsistensiSkorError(ValueError):
    """Skor ulang berbeda dari val_predictions.csv / test_predictions.csv."""


def output_paths(out_root):
    out_root = Path(out_root)
    paths = open_test.output_paths(out_root, dry_run=False)
    paths.update({
        "table": out_root / "data" / "processed" / "model_table.csv",
        "val_predictions": out_root / "data" / "processed" / "val_predictions.csv",
        "test_predictions": out_root / "data" / "processed" / "test_predictions.csv",
        "risk_scores": out_root / "outputs" / "risk_scores.csv",
        "notes": out_root / "outputs" / "risk_scores_catatan.md",
    })
    return paths


# ------------------------------------------------------------------ guard

def require_test_opened(paths):
    """Berhenti bila test belum dibuka, atau bila model/validation_run berubah sejak dibuka."""
    guard_path = Path(paths["guard"])
    if not guard_path.exists():
        raise BelumDibukaError(
            f"{guard_path} belum ada: test 2025 belum dibuka. risk_scores.csv memuat skor 2025, jadi baru boleh "
            "dibuat sesudah pembukaan test (python -m src.open_test, dijalankan oleh manusia). Berhenti.")
    guard = json.loads(guard_path.read_text(encoding="utf-8"))
    checks = {"model_sha256": paths["model"], "validation_run_sha256": paths["validation_run"]}
    for key, file_path in checks.items():
        if guard.get(key) != open_test.sha256_of(file_path):
            raise BelumDibukaError(
                f"{Path(file_path).name} berbeda dari saat test dibuka (hash {key} di {guard_path.name} tidak cocok). "
                "Model dan threshold harus beku; skor tidak dibuat.")
    return guard


# ------------------------------------------------------------------ data

def read_score_window(table_path, start=START, end=END):
    """Baca baris tanggal start..end dari model_table.csv per chunk (tanpa memuat tahun lain)."""
    kept = []
    for chunk in pd.read_csv(table_path, parse_dates=["date"], chunksize=train.READ_CHUNK_ROWS):
        kept.append(chunk[(chunk["date"] >= start) & (chunk["date"] <= end)])
    frame = pd.concat(kept, ignore_index=True)
    if frame.empty:
        raise ValueError(f"Tidak ada baris {start.date()}..{end.date()} di {table_path}.")
    return frame


def check_complete_grid(frame, start=START, end=END):
    """Tiap tanggal start..end harus ada, dengan himpunan sel yang sama, dan (grid_id, date) unik."""
    if frame.duplicated(["grid_id", "date"]).any():
        raise ValueError("Ada pasangan (grid_id, date) ganda di tabel.")
    cells = frame["grid_id"].nunique()
    per_date = frame.groupby("date")["grid_id"].nunique()
    expected_dates = pd.date_range(start, end, freq="D")
    missing = expected_dates.difference(per_date.index)
    if len(missing):
        raise ValueError(f"{len(missing)} tanggal hilang di {start.date()}..{end.date()}, mulai {missing[0].date()}.")
    short = per_date[per_date != cells]
    if len(short):
        raise ValueError(f"{len(short)} tanggal tidak memuat seluruh {cells} sel, mulai {short.index[0].date()}.")
    return cells


def assign_split(dates):
    """'val' untuk tahun 2024, 'test' untuk 2025 (menurut tahun kalender)."""
    dates = pd.to_datetime(dates)
    return np.where(dates >= TEST_START, "test", "val")


def category_for_rank(rank):
    """tinggi bila peringkat <= RANK_HIGH_MAX, sedang bila <= RANK_MEDIUM_MAX, selebihnya rendah."""
    rank = np.asarray(rank)
    return np.where(rank <= RANK_HIGH_MAX, "tinggi", np.where(rank <= RANK_MEDIUM_MAX, "sedang", "rendah"))


def add_rank_and_category(frame):
    """Tambahkan peringkat (1 = skor tertinggi per tanggal; seri -> grid_id naik) dan kategori."""
    ordered = frame.sort_values(["date", "risk_score", "grid_id"], ascending=[True, False, True],
                                kind="stable").reset_index(drop=True)
    ordered["peringkat"] = ordered.groupby("date", sort=False).cumcount() + 1
    ordered["kategori"] = category_for_rank(ordered["peringkat"].to_numpy())
    return ordered


# ------------------------------------------------------------------ cek konsistensi

def check_consistency(scored, reference_path, label, tol=CONSISTENCY_TOL):
    """Skor ulang harus sama dengan skor tersimpan (val_predictions / test_predictions).

    Berkas tersimpan menulis skor float32 dengan ~8 digit; bila skor ulang float32, keduanya
    dibandingkan sebagai float32 (jarak bernilai 0 bila sama). Selisih > tol -> KonsistensiSkorError.
    Mengembalikan ringkasan (jumlah baris dibandingkan, selisih maksimum).
    """
    reference_path = Path(reference_path)
    if not reference_path.exists():
        raise KonsistensiSkorError(f"{reference_path} tidak ada; cek konsistensi {label} tidak bisa dilakukan.")
    saved = pd.read_csv(reference_path, parse_dates=["date"], usecols=["grid_id", "date", "risk_score"])
    merged = saved.merge(scored[["grid_id", "date", "risk_score"]], on=["grid_id", "date"], how="left",
                         suffixes=("_tersimpan", "_ulang"), validate="one_to_one")
    if merged["risk_score_ulang"].isna().any():
        raise KonsistensiSkorError(f"{label}: {int(merged['risk_score_ulang'].isna().sum())} baris di "
                                   f"{reference_path.name} tidak ada di hasil skor ulang.")
    stored = merged["risk_score_tersimpan"].to_numpy()
    redone = merged["risk_score_ulang"].to_numpy()
    if scored["risk_score"].dtype == np.float32:
        stored, redone = stored.astype(np.float32), redone.astype(np.float32)
    diff = np.abs(stored.astype(float) - redone.astype(float))
    worst = float(diff.max()) if len(diff) else 0.0
    if worst > tol:
        raise KonsistensiSkorError(f"{label}: skor ulang berbeda dari {reference_path.name} "
                                   f"(selisih maksimum {worst:.3e} > {tol:.0e}, {int((diff > tol).sum())} baris).")
    return {"berkas": reference_path.name, "n_baris_dibandingkan": int(len(merged)), "selisih_maksimum": worst}


# ------------------------------------------------------------------ alur utama

def build_risk_scores(frozen, frame):
    """Skor semua baris dengan model beku (tanpa fit), tambahkan split, peringkat, kategori."""
    check_complete_grid(frame)
    scored = frame[["grid_id", "date", "lat_center", "lon_center"]].copy()
    scored["risk_score"] = train._score(frozen["model"], frame, frozen["features"])
    scored["split"] = assign_split(frame["date"])
    scored[train.TARGET_COL] = frame[train.TARGET_COL].to_numpy()          # boleh NaN: bukan 0
    return add_rank_and_category(scored)[OUTPUT_COLS]


def category_counts(frame):
    return {c: int((frame["kategori"] == c).sum()) for c in CATEGORIES}


def summarize(result, threshold):
    """Ringkasan terukur dari keluaran (untuk catatan dan terminal)."""
    info = {}
    for split in ("val", "test"):
        part = result[result["split"] == split]
        info[split] = {
            "n_rows": int(len(part)), "n_dates": int(part["date"].nunique()),
            "date_min": str(part["date"].min().date()), "date_max": str(part["date"].max().date()),
            "kategori": category_counts(part),
            "pct_rows_score_ge_threshold": float(100 * (part["risk_score"] >= threshold).mean()),
            "n_target_nan": int(part[train.TARGET_COL].isna().sum()),
        }
    info["all"] = {"n_rows": int(len(result)), "n_dates": int(result["date"].nunique()),
                   "n_cells": int(result["grid_id"].nunique()), "kategori": category_counts(result)}
    return info


def notes_text(info, threshold):
    val, test = info["val"], info["test"]

    def fmt(n):
        return f"{n:,}".replace(",", ".")

    def pct(x):
        return f"{x:.1f}".replace(".", ",")

    thr = f"{threshold:.4f}".replace(".", ",")

    def counts(part):
        k = part["kategori"]
        return f"{fmt(k['tinggi'])} / {fmt(k['sedang'])} / {fmt(k['rendah'])}"

    return f"""# risk_scores.csv — catatan

Dibuat oleh `src/risk_scores.py` (D7) dari model beku (`models/selected_model.joblib`, `outputs/validation_run.json`).
Berkas CSV-nya (`outputs/risk_scores.csv`) tidak dilacak git (ada di `.gitignore`); catatan ini dilacak.

## Peringatan
- **`risk_score` adalah skor risiko, bukan probabilitas.** Nilainya `predict_proba[:, 1]` dari model terpilih
  dan belum dikalibrasi. Jangan membacanya sebagai "peluang X persen".
- Label hotspot VIIRS bukan kebakaran pasti: label 0 berarti **tidak terdeteksi**, bukan tidak ada api.
- SHAP dan skor menjelaskan perilaku model, bukan sebab-akibat. Tidak ada klaim rupiah, emisi, atau korban.

## Cakupan
- Semua baris tanggal 2024-01-01 .. 2025-12-31 pada `model_table.csv`, termasuk baris yang `target_7d`-nya
  NaN (7 hari terakhir tiap tahun, embargo, dan tanggal berlabel tidak lengkap), supaya tiap tanggal memuat
  seluruh {info['all']['n_cells']} sel.
- val (2024): {fmt(val['n_rows'])} baris, {val['n_dates']} tanggal ({val['date_min']}..{val['date_max']}).
- test (2025): {fmt(test['n_rows'])} baris, {test['n_dates']} tanggal ({test['date_min']}..{test['date_max']}).
- Baris `target_7d` kosong: val {fmt(val['n_target_nan'])}, test {fmt(test['n_target_nan'])}.

## Kolom
| Kolom | Arti |
|---|---|
| `grid_id` | `riau_{{iy:02d}}_{{ix:02d}}` (`src.config.grid_id_for`) |
| `date` | tanggal observasi t, `YYYY-MM-DD` (WIB) |
| `lat_center`, `lon_center` | pusat sel grid 0,25° |
| `risk_score` | skor risiko (bukan probabilitas) untuk hotspot pada t+1..t+7 |
| `split` | `val` untuk tahun 2024, `test` untuk 2025 (menurut tahun kalender; baris embargo 25-31 Desember 2024 ikut `val` tetapi tidak dipakai dalam metrik) |
| `target_7d` | label 0/1; **kosong bila tidak diketahui** (bukan 0) |
| `peringkat` | 1 = skor tertinggi pada tanggal itu; seri diselesaikan deterministik dengan `grid_id` menaik |
| `kategori` | aturan di bawah |

## Aturan kategori (konstanta di `src/risk_scores.py`)
| Kategori | Peringkat |
|---|---|
| `tinggi` | 1 sampai {RANK_HIGH_MAX} (`RANK_HIGH_MAX`) |
| `sedang` | {RANK_HIGH_MAX + 1} sampai {RANK_MEDIUM_MAX} (`RANK_MEDIUM_MAX`) |
| `rendah` | selebihnya |

Kategori berdasarkan peringkat harian, bukan ambang skor: setiap tanggal selalu punya {RANK_HIGH_MAX} sel `tinggi`
dan {RANK_MEDIUM_MAX - RANK_HIGH_MAX} sel `sedang`, berapa pun tinggi skornya. Jumlah baris tinggi / sedang / rendah:
val {counts(val)}; test {counts(test)}.

## Threshold dan peta
- Threshold {thr} (dipilih di validasi 2024, dibekukan) **hanya untuk metrik** (recall, precision,
  F2) di `open_test.py`. Jangan dipakai untuk mewarnai atau memotong peta.
- Threshold bergeser antar tahun: persentase baris dengan skor di atas threshold adalah
  {pct(val['pct_rows_score_ge_threshold'])}% pada val dan {pct(test['pct_rows_score_ge_threshold'])}% pada test
  (diukur dari keluaran ini). Karena itu **peta memakai peringkat per tanggal**, bukan ambang skor.

## Konsistensi
Skor baris yang juga ada di `data/processed/val_predictions.csv` dan `test_predictions.csv` dicocokkan dengan hasil
skor ulang (toleransi 1e-9); bila berbeda, program berhenti dengan error dan tidak menulis berkas.
"""


def run(out_root=ROOT):
    """Buat risk_scores.csv dan catatannya. Berhenti bila test belum dibuka."""
    paths = output_paths(out_root)
    require_test_opened(paths)                         # sebelum membaca tabel apa pun
    frozen = open_test.load_frozen(paths)
    frame = read_score_window(paths["table"])
    result = build_risk_scores(frozen, frame)

    checks = {"val": check_consistency(result, paths["val_predictions"], "val"),
              "test": check_consistency(result, paths["test_predictions"], "test")}

    info = summarize(result, frozen["threshold"])
    paths["risk_scores"].parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(paths["risk_scores"], index=False, date_format="%Y-%m-%d")
    paths["notes"].write_text(notes_text(info, frozen["threshold"]), encoding="utf-8")
    return result, info, checks, paths


def main(argv=None):
    argparse.ArgumentParser(description="Skor risiko per grid-hari (model beku; sesudah test dibuka).").parse_args(argv)
    try:
        result, info, checks, paths = run()
    except BelumDibukaError as error:
        print(f"BERHENTI: {error}", file=sys.stderr)
        sys.exit(1)
    except KonsistensiSkorError as error:
        print(f"GAGAL (konsistensi skor): {error}", file=sys.stderr)
        sys.exit(2)
    print(SCORE_NOTE)
    for split in ("val", "test"):
        part = info[split]
        print(f"{split}: {part['n_rows']} baris, {part['n_dates']} tanggal | kategori {part['kategori']}")
    print(f"Konsistensi: {checks}")
    print(f"Ditulis: {paths['risk_scores']}\n         {paths['notes']}")


if __name__ == "__main__":
    main()
