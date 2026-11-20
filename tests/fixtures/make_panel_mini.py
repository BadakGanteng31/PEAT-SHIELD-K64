"""DATA UJI KODE, BUKAN DATA ASLI.

Menulis tests/fixtures/panel_mini.csv: 3 grid x 120 hari berurutan (mulai 2023-09-01), nilai
acak dengan seed tetap. Dipakai hanya untuk menguji kode (src/features.py); tidak boleh dipakai
sebagai hasil, angka, atau gambar apa pun. Nama kabupaten dan peat_fraction adalah isian palsu.

Berisi: beberapa hari hotspot, beberapa hari hujan NaN, dan satu hari soil_moisture_0_7 NaN.

Jalankan dari folder proyek:
    .\\.venv\\Scripts\\python.exe tests\\fixtures\\make_panel_mini.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src.config import grid_cells  # noqa: E402

SEED = 20231101
START = "2023-09-01"
DAYS = 120
GRID_IDS = ["riau_07_05", "riau_08_08", "riau_11_05"]   # harus ada di grid_cells()
COLUMNS = ["grid_id", "date", "hotspot_count", "rain_mm", "soil_moisture_0_7", "tmax_c",
           "humidity_pct", "wind_kmh", "soil_moisture_7_28", "lat_center", "lon_center",
           "kabupaten", "peat_fraction"]


def make_panel():
    rng = np.random.default_rng(SEED)
    centers = {c["grid_id"]: c for c in grid_cells()}
    dates = pd.date_range(START, periods=DAYS, freq="D")
    frames = []
    for i, grid_id in enumerate(GRID_IDS):
        center = centers[grid_id]        # KeyError bila grid_id tidak valid
        rain = np.where(rng.random(DAYS) < 0.45, rng.gamma(1.5, 6.0, DAYS), 0.0).round(1)
        hotspot = np.zeros(DAYS, dtype=int)
        hotspot[rng.choice(np.arange(10, DAYS - 10), size=5, replace=False)] = rng.integers(1, 4, 5)
        soil = (0.35 + 0.05 * np.sin(np.arange(DAYS) / 12) + rng.normal(0, 0.01, DAYS)).round(3)
        soil_deep = (soil + 0.05).round(3)
        frame = pd.DataFrame({
            "grid_id": grid_id,
            "date": dates,
            "hotspot_count": hotspot,
            "rain_mm": rain,
            "soil_moisture_0_7": soil,
            "tmax_c": (31 + rng.normal(0, 1.2, DAYS)).round(1),
            "humidity_pct": (80 + rng.normal(0, 5, DAYS)).round(1),
            "wind_kmh": np.abs(rng.normal(8, 3, DAYS)).round(1),
            "soil_moisture_7_28": soil_deep,
            "lat_center": center["lat_center"],
            "lon_center": center["lon_center"],
            "kabupaten": f"KABUPATEN_UJI_{'ABC'[i]}",
            "peat_fraction": round(0.4 + 0.2 * i, 2),
        })
        frames.append(frame)
    panel = pd.concat(frames, ignore_index=True)

    # Hujan NaN (dua hari berurutan di grid 0, satu hari di grid 1) dan satu hari soil NaN.
    panel.loc[(panel.grid_id == GRID_IDS[0]) & panel.date.isin(pd.to_datetime(["2023-10-10", "2023-10-11"])), "rain_mm"] = np.nan
    panel.loc[(panel.grid_id == GRID_IDS[1]) & (panel.date == "2023-11-05"), "rain_mm"] = np.nan
    panel.loc[(panel.grid_id == GRID_IDS[2]) & (panel.date == "2023-10-20"), "soil_moisture_0_7"] = np.nan
    return panel[COLUMNS]


if __name__ == "__main__":
    out = Path(__file__).with_name("panel_mini.csv")
    panel = make_panel()
    panel.to_csv(out, index=False, date_format="%Y-%m-%d")
    print(f"Tulis {out} ({len(panel)} baris)")
