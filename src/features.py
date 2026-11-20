"""Fitur (hanya data hari t dan masa lalu) dan label hotspot 7 hari ke depan.

Aturan modul ini:
1. Fitur pada baris tanggal t HANYA memakai data tanggal <= t (tanpa kebocoran masa depan).
2. target_7d = 1 bila ada hotspot_count > 0 pada t+1..t+7 di grid yang sama; 0 bila ketujuh hari
   itu diketahui dan semuanya tanpa hotspot; NaN bila jendela t+1..t+7 belum lengkap di data
   (7 hari terakhir tiap grid) atau tidak bisa dipastikan karena ada hotspot_count kosong.
3. Data kosong (NaN) TIDAK pernah dianggap 0 mm hujan / hari kering / tidak ada hotspot.
   Rolling memakai min_periods penuh: jendela yang belum lengkap atau mengandung NaN -> NaN.
4. Semua perhitungan per grid_id. Rolling dan shift bekerja per BARIS, jadi tiap grid harus
   berupa deret harian tanpa tanggal hilang dan tanpa baris ganda. Pemeriksaan itu tugas
   validasi panel (src/build_dataset.py, milik Yosafat); modul ini tidak memeriksanya.

Pemakaian:
    from src.features import add_features, add_target, build_model_table
    build_model_table("data/processed/panel.csv", "data/processed/model_table.csv")
"""
from pathlib import Path

import numpy as np
import pandas as pd

DRY_MM = 1.0   # hari kering = rain_mm < DRY_MM; rain_mm >= DRY_MM = hari basah
HORIZON = 7

# Fitur turunan yang dihitung add_features.
DERIVED_FEATURE_COLS = [
    "rain_7d", "rain_14d", "soil_moisture_7d", "cdd", "hotspot_days_prev7",
    "season_sin", "season_cos",
]
# Seluruh kolom masukan model: cuaca harian + fitur turunan + koordinat pusat sel.
FEATURE_COLS = [
    "tmax_c", "rain_mm", "humidity_pct", "wind_kmh",
    "soil_moisture_0_7", "soil_moisture_7_28",
    *DERIVED_FEATURE_COLS,
    "lat_center", "lon_center",
]
TARGET_COL = "target_7d"


def _consecutive_dry_days(rain):
    """Hari kering berturut-turut yang berakhir di hari t (satu grid, urut tanggal).

    - hari basah (rain >= DRY_MM) -> 0, dan streak mulai lagi dari sana.
    - hujan NaN -> NaN. Hari kering sesudahnya juga NaN sampai hari basah berikutnya, karena
      panjang streak tidak diketahui lagi.
    - Awal data dihitung mulai 0 (streak sebelum data tidak diketahui).
    """
    values = rain.to_numpy(dtype=float)
    out = np.full(len(values), np.nan)
    streak = 0
    known = True
    for i, value in enumerate(values):
        if np.isnan(value):
            known = False
        elif value >= DRY_MM:
            streak = 0
            known = True
            out[i] = 0.0
        elif known:
            streak += 1
            out[i] = float(streak)
        # kering tetapi streak tidak diketahui -> tetap NaN
    return pd.Series(out, index=rain.index)


def _hotspot_flag(panel):
    """1.0 bila hotspot_count > 0, 0.0 bila 0, NaN bila hotspot_count kosong."""
    count = panel["hotspot_count"]
    return (count > 0).astype(float).where(count.notna())


def _sorted_copy(panel):
    return panel.sort_values(["grid_id", "date"], kind="stable").reset_index(drop=True)


def add_features(panel):
    """Tambahkan fitur masa lalu per grid_id. Mengembalikan salinan terurut (grid_id, date)."""
    data = _sorted_copy(panel)
    by_grid = data.groupby("grid_id", sort=False)
    flag = _hotspot_flag(data)

    data["rain_7d"] = by_grid["rain_mm"].transform(lambda s: s.rolling(7, min_periods=7).sum())
    data["rain_14d"] = by_grid["rain_mm"].transform(lambda s: s.rolling(14, min_periods=14).sum())
    data["soil_moisture_7d"] = by_grid["soil_moisture_0_7"].transform(
        lambda s: s.rolling(7, min_periods=7).mean()
    )
    data["cdd"] = by_grid["rain_mm"].transform(_consecutive_dry_days)
    # Jendela t-6..t (termasuk hari t).
    data["hotspot_days_prev7"] = flag.groupby(data["grid_id"], sort=False).transform(
        lambda s: s.rolling(7, min_periods=7).sum()
    )

    day_of_year = pd.to_datetime(data["date"]).dt.day_of_year
    data["season_sin"] = np.sin(2 * np.pi * day_of_year / 365.25)
    data["season_cos"] = np.cos(2 * np.pi * day_of_year / 365.25)
    return data


def add_target(panel, horizon=HORIZON):
    """target_7d: ada hotspot pada t+1..t+horizon di grid yang sama (lihat aturan 2 di atas)."""
    data = _sorted_copy(panel)
    by_grid = data.groupby("grid_id", sort=False)
    flag = _hotspot_flag(data)
    flag_by_grid = flag.groupby(data["grid_id"], sort=False)

    future = pd.concat([flag_by_grid.shift(-k) for k in range(1, horizon + 1)], axis=1)
    rows_after = by_grid.cumcount(ascending=False)     # banyak baris setelah hari t di grid itu
    window_complete = rows_after >= horizon
    any_hotspot = future.max(axis=1, skipna=True).eq(1.0)
    all_known = future.notna().all(axis=1)

    target = pd.Series(np.nan, index=data.index)
    target[window_complete & any_hotspot] = 1.0
    target[window_complete & all_known & ~any_hotspot] = 0.0
    data[TARGET_COL] = target
    return data


def build_model_table(panel_path, out_path):
    """Baca panel.csv, tambah fitur dan target, tulis model_table.csv. Mengembalikan tabelnya."""
    panel = pd.read_csv(panel_path, parse_dates=["date"])
    table = add_target(add_features(panel))
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(out_path, index=False)
    return table
