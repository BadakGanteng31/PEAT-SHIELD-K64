"""Unduh data cuaca harian Open-Meteo (model bawaan) untuk seluruh sel kotak Riau (N2).

INPUT:  src.config.grid_cells() (272 sel) & cache data/raw/weather/*.csv
OUTPUT: data/interim/weather_grid_daily.csv (nilai kosong tetap NaN, bukan 0)
"""
import argparse
import time
from pathlib import Path
from typing import Callable
import pandas as pd
import requests
from .config import END, ROOT, START, grid_cells

API_URL = "https://archive-api.open-meteo.com/v1/archive"
FIELDS = [
    "temperature_2m_max",
    "precipitation_sum",
    "relative_humidity_2m_mean",
    "wind_speed_10m_mean",
    "soil_moisture_0_to_7cm_mean",
    "soil_moisture_7_to_28cm_mean",
]
RENAME = {
    "time": "date",
    "temperature_2m_max": "tmax_c",
    "precipitation_sum": "rain_mm",
    "relative_humidity_2m_mean": "humidity_pct",
    "wind_speed_10m_mean": "wind_kmh",
    "soil_moisture_0_to_7cm_mean": "soil_moisture_0_7",
    "soil_moisture_7_to_28cm_mean": "soil_moisture_7_28",
}
WEATHER_COLS = [
    "tmax_c",
    "rain_mm",
    "humidity_pct",
    "wind_kmh",
    "soil_moisture_0_7",
    "soil_moisture_7_28",
]
OUTPUT_COLS = ["grid_id", "date", "lat_center", "lon_center", *WEATHER_COLS]


def fetch_cell_from_api(cell: dict, start: str, end: str) -> pd.DataFrame:
    """Ambil data harian satu sel dari Open-Meteo dengan penanganan rate-limit."""
    params = {
        "latitude": cell["lat_center"],
        "longitude": cell["lon_center"],
        "start_date": start,
        "end_date": end,
        "daily": ",".join(FIELDS),
        "timezone": "Asia/Jakarta",
    }
    last_error = None
    for attempt in range(4):
        try:
            resp = requests.get(API_URL, params=params, timeout=120)
            resp.raise_for_status()
            payload = resp.json()
            if "daily" not in payload:
                raise RuntimeError(f"Respons API tidak memuat kunci 'daily': {payload}")
            d = pd.DataFrame(payload["daily"]).rename(columns=RENAME)
            missing = set(WEATHER_COLS) - set(d.columns)
            if missing:
                raise ValueError(f"Kolom cuaca hilang dari API: {missing}")
            return d
        except (requests.RequestException, ValueError, RuntimeError) as exc:
            last_error = exc
            if attempt < 3:
                wait_sec = 65 if "429" in str(exc) else (2 ** attempt * 4)
                print(f"  Retry {attempt + 1}/3 pada {cell['grid_id']} dalam {wait_sec}d ({exc})")
                time.sleep(wait_sec)
    raise RuntimeError(f"Gagal mengambil {cell['grid_id']}: {last_error}")


def normalize_cell_frame(
    df: pd.DataFrame, cell: dict, start: str, end: str
) -> pd.DataFrame:
    """Pastikan deret tanggal harian lengkap tanpa celah dan tanpa fillna(0)."""
    out = df.copy()
    out["date_dt"] = pd.to_datetime(out["date"]).dt.normalize()
    out = out.drop_duplicates(subset=["date_dt"])

    full_dates = pd.DataFrame({"date_dt": pd.date_range(start, end, freq="D")})
    merged = full_dates.merge(out[["date_dt", *WEATHER_COLS]], on="date_dt", how="left")
    for col in WEATHER_COLS:
        merged[col] = pd.to_numeric(merged[col], errors="coerce")

    merged["grid_id"] = cell["grid_id"]
    merged["date"] = merged["date_dt"].dt.strftime("%Y-%m-%d")
    merged["lat_center"] = cell["lat_center"]
    merged["lon_center"] = cell["lon_center"]
    return merged[OUTPUT_COLS]


def run(
    limit_cells: int | None = None,
    cells: list[dict] | None = None,
    weather_dir: Path | None = None,
    out_path: Path | None = None,
    start: str = START,
    end: str = END,
    fetcher: Callable[[dict, str, str], pd.DataFrame] = fetch_cell_from_api,
    sleep_sec: float = 1.2,
) -> pd.DataFrame:
    all_cells = cells if cells is not None else grid_cells()
    selected = all_cells[:limit_cells] if limit_cells else all_cells
    weather_dir = weather_dir or (ROOT / "data" / "raw" / "weather")
    out_path = out_path or (ROOT / "data" / "interim" / "weather_grid_daily.csv")
    weather_dir.mkdir(parents=True, exist_ok=True)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    expected_days = len(pd.date_range(start, end, freq="D"))
    results = []
    cache_hits = 0

    for i, cell in enumerate(selected, 1):
        cache = weather_dir / f"{cell['grid_id']}.csv"
        loaded_from_cache = False
        if cache.exists():
            cached_df = pd.read_csv(cache)
            if set(WEATHER_COLS).issubset(cached_df.columns) and "date" in cached_df.columns:
                norm = normalize_cell_frame(cached_df, cell, start, end)
                if len(norm) == expected_days and norm["date"].min() == start and norm["date"].max() == end:
                    results.append(norm)
                    cache_hits += 1
                    loaded_from_cache = True
        if loaded_from_cache:
            continue

        print(f"[{i}/{len(selected)}] Mengambil {cell['grid_id']} (cache={cache_hits})...")
        raw_cell = fetcher(cell, start, end)
        norm = normalize_cell_frame(raw_cell, cell, start, end)
        norm.to_csv(cache, index=False, na_rep="")
        results.append(norm)
        if sleep_sec > 0 and i < len(selected):
            time.sleep(sleep_sec)

    merged = pd.concat(results, ignore_index=True)
    merged = merged.sort_values(["grid_id", "date"]).reset_index(drop=True)[OUTPUT_COLS]
    merged.to_csv(out_path, index=False, na_rep="")
    print(
        f"Selesai N2: {len(merged):,} baris ({len(selected)} grid, {cache_hits} dari cache) -> {out_path}"
    )
    return merged


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit-cells", type=int, default=None)
    opts = parser.parse_args()
    run(limit_cells=opts.limit_cells)
