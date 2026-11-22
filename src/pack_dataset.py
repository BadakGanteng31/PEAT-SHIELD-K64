"""Kemas folder dataset/ untuk pengumpulan (Y4): salin file data final dan tulis MANIFEST.csv.

Dokumen (README.md, kamus_kolom.md, LISENSI.md, sumber_geospasial.md) ditulis tangan dan ikut git.
File data yang disalin ke dataset/ TIDAK ikut git (lihat dataset/.gitignore); dibagikan lewat Drive
dan diunggah bersama notebook saat pengumpulan.

Pemakaian:
    python -m src.pack_dataset                 # panel, grid, daftar outage (+ model_table/risk_scores bila ada)
    python -m src.pack_dataset --with-interim  # ikut firms_grid_daily.csv dan weather_grid_daily.csv
"""
import argparse
import shutil
from pathlib import Path

import pandas as pd

from .build_dataset import detect_outage_days
from .fetch_geo import sha256
from .config import ROOT

DATASET_DIR = ROOT / "dataset"

# (sumber, nama di dataset/, wajib?)
FILES = [
    (ROOT / "data" / "processed" / "panel.csv", "panel.csv", True),
    (ROOT / "data" / "processed" / "grid_riau_gambut.geojson", "grid_riau_gambut.geojson", True),
    (ROOT / "data" / "processed" / "grid_cells_attr.csv", "grid_cells_attr.csv", True),
    (ROOT / "data" / "processed" / "model_table.csv", "model_table.csv", False),   # Deftrian (D1)
    (ROOT / "outputs" / "risk_scores.csv", "risk_scores.csv", False),              # Deftrian (D7)
]
INTERIM = [
    (ROOT / "data" / "interim" / "firms_grid_daily.csv", "firms_grid_daily.csv", True),
    (ROOT / "data" / "interim" / "weather_grid_daily.csv", "weather_grid_daily.csv", True),
]


def _describe(path: Path) -> dict:
    rows = cols = ""
    if path.suffix == ".csv":
        df = pd.read_csv(path, nrows=0)
        cols = len(df.columns)
        with open(path, "rb") as f:
            rows = sum(1 for _ in f) - 1
    return {"file": path.name, "rows": rows, "columns": cols,
            "size_mb": round(path.stat().st_size / 1e6, 2), "sha256": sha256(path)}


def run(with_interim: bool = False) -> pd.DataFrame:
    DATASET_DIR.mkdir(exist_ok=True)
    written = []
    for src, name, required in FILES + (INTERIM if with_interim else []):
        if not src.exists():
            if required:
                raise FileNotFoundError(f"{src} belum ada; jalankan tahap sebelumnya dulu")
            print(f"  lewati {name} (belum ada)")
            continue
        shutil.copy2(src, DATASET_DIR / name)
        written.append(DATASET_DIR / name)

    outage = detect_outage_days(mode="any")
    outage_path = DATASET_DIR / "viirs_outage_days.csv"
    outage.to_csv(outage_path, index=False)
    written.append(outage_path)

    manifest = pd.DataFrame([_describe(p) for p in written])
    manifest.to_csv(DATASET_DIR / "MANIFEST.csv", index=False)
    print(manifest.to_string(index=False))
    print(f"Total {manifest.size_mb.sum():.1f} MB -> {DATASET_DIR}")
    return manifest


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--with-interim", action="store_true")
    run(with_interim=ap.parse_args().with_interim)
