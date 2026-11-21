"""Agregasi harian titik panas NASA FIRMS VIIRS S-NPP ke seluruh sel grid kotak Riau (N3).

INPUT:  data/raw/firms/*.csv
OUTPUT: data/interim/firms_grid_daily.csv (grid_id, date, hotspot_count)
"""
import argparse
from pathlib import Path
import pandas as pd
from .config import CONFIDENCE_KEEP, END, ROOT, START, grid_cells, grid_id_for

REQUIRED_COLS = {"latitude", "longitude", "acq_date", "acq_time", "confidence"}
ALLOWED_SATELLITES = {"N", "SNPP", "S-NPP", "SUOMI NPP", "SUOMI-NPP"}
ALLOWED_CONFIDENCE = {"l", "n", "h", "low", "nominal", "high"}


def load_raw_firms(firms_dir: Path) -> tuple[pd.DataFrame, dict]:
    """Muat seluruh CSV FIRMS mentah dan hitung statistik audit awal."""
    files = sorted(p for p in firms_dir.glob("*.csv"))
    if not files:
        raise FileNotFoundError(f"Tidak ditemukan file CSV FIRMS di {firms_dir}")

    frames = []
    file_stats = []
    for path in files:
        d = pd.read_csv(path, low_memory=False)
        d.columns = d.columns.str.strip().str.lower()
        missing = REQUIRED_COLS - set(d.columns)
        if missing:
            raise ValueError(f"{path.name} kehilangan kolom wajib: {missing}")
        file_stats.append(
            {
                "file": path.name,
                "rows": int(len(d)),
                "acq_date_min": str(d["acq_date"].min()),
                "acq_date_max": str(d["acq_date"].max()),
            }
        )
        frames.append(d)

    df = pd.concat(frames, ignore_index=True)

    if "satellite" in df.columns:
        sats = set(df["satellite"].astype(str).str.strip().str.upper().dropna().unique())
        if sats - ALLOWED_SATELLITES:
            raise ValueError(f"Ditemukan sensor selain VIIRS S-NPP: {sats}")
    else:
        sats = {"N"}

    conf = df["confidence"].astype(str).str.strip().str.lower()
    if not conf.isin(ALLOWED_CONFIDENCE).all():
        raise ValueError("Nilai confidence tidak sesuai kategori VIIRS l/n/h.")

    conf_counts = conf.value_counts().to_dict()
    conf_pct = (conf.value_counts(normalize=True) * 100).round(2).to_dict()
    dup_raw = int(
        df.duplicated(subset=["latitude", "longitude", "acq_date", "acq_time"]).sum()
    )

    meta = {
        "files": file_stats,
        "raw_rows": int(len(df)),
        "satellites": sorted(sats),
        "confidence_counts": {str(k): int(v) for k, v in conf_counts.items()},
        "confidence_pct": {str(k): float(v) for k, v in conf_pct.items()},
        "raw_duplicates": dup_raw,
    }
    return df, meta


def aggregate_firms_daily(
    raw_df: pd.DataFrame,
    cells: list[dict] | None = None,
    start: str = START,
    end: str = END,
) -> tuple[pd.DataFrame, dict]:
    """Filter confidence n/h, konversi UTC->WIB, dan bangun panel harian lengkap (0-fill)."""
    cells = cells if cells is not None else grid_cells()
    valid_grid_ids = [c["grid_id"] for c in cells]
    valid_grid_set = set(valid_grid_ids)

    conf = raw_df["confidence"].astype(str).str.strip().str.lower()
    keep_set = {c.lower() for c in CONFIDENCE_KEEP}
    out = raw_df[conf.isin(keep_set)].copy()
    after_conf_rows = int(len(out))

    if "type" in out.columns:
        out = out[pd.to_numeric(out["type"], errors="coerce").eq(0)].copy()
    after_type_rows = int(len(out))

    out["latitude"] = pd.to_numeric(out["latitude"], errors="coerce")
    out["longitude"] = pd.to_numeric(out["longitude"], errors="coerce")
    out = out.dropna(subset=["latitude", "longitude"])

    acq_time = (
        out["acq_time"]
        .astype(str)
        .str.replace(r"\.0$", "", regex=True)
        .str.zfill(4)
    )
    ts_utc = pd.to_datetime(
        out["acq_date"].astype(str) + " " + acq_time,
        format="%Y-%m-%d %H%M",
        errors="coerce",
        utc=True,
    )
    out["date_dt"] = (
        ts_utc.dt.tz_convert("Asia/Jakarta").dt.tz_localize(None).dt.normalize()
    )
    out = out.dropna(subset=["date_dt"])

    out["grid_id"] = [
        grid_id_for(lat, lon) for lat, lon in zip(out["latitude"], out["longitude"])
    ]
    out = out[out["grid_id"].isin(valid_grid_set)].copy()

    date_start = pd.Timestamp(start)
    date_end = pd.Timestamp(end)
    out = out[out["date_dt"].between(date_start, date_end)].copy()

    dedup_cols = ["grid_id", "date_dt", "latitude", "longitude", "acq_date", "acq_time"]
    if "satellite" in out.columns:
        dedup_cols.append("satellite")
    out = out.drop_duplicates(subset=dedup_cols)
    in_bbox_rows = int(len(out))

    counts = (
        out.groupby(["grid_id", "date_dt"])
        .size()
        .rename("hotspot_count")
        .reset_index()
    )

    all_dates = pd.date_range(date_start, date_end, freq="D")
    full_index = pd.MultiIndex.from_product(
        [valid_grid_ids, all_dates], names=["grid_id", "date_dt"]
    ).to_frame(index=False)

    panel = full_index.merge(counts, on=["grid_id", "date_dt"], how="left")
    panel["hotspot_count"] = panel["hotspot_count"].fillna(0).astype(int)
    panel["date"] = panel["date_dt"].dt.strftime("%Y-%m-%d")
    panel = (
        panel[["grid_id", "date", "hotspot_count"]]
        .sort_values(["grid_id", "date"])
        .reset_index(drop=True)
    )

    stats = {
        "after_confidence_rows": after_conf_rows,
        "after_type_rows": after_type_rows,
        "in_bbox_detections": in_bbox_rows,
        "total_panel_rows": int(len(panel)),
        "total_grids": len(valid_grid_ids),
        "total_days": len(all_dates),
        "active_grid_days": int((panel["hotspot_count"] > 0).sum()),
        "total_hotspots": int(panel["hotspot_count"].sum()),
    }
    return panel, stats


def run(firms_dir: Path | None = None, out_path: Path | None = None) -> pd.DataFrame:
    firms_dir = firms_dir or (ROOT / "data" / "raw" / "firms")
    out_path = out_path or (ROOT / "data" / "interim" / "firms_grid_daily.csv")
    raw_df, meta = load_raw_firms(firms_dir)
    panel, stats = aggregate_firms_daily(raw_df)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    panel.to_csv(out_path, index=False)
    print(
        f"Selesai N3: {stats['total_panel_rows']:,} baris ({stats['total_grids']} grid x "
        f"{stats['total_days']} hari) | {stats['total_hotspots']:,} hotspot pada "
        f"{stats['active_grid_days']:,} grid-hari -> {out_path}"
    )
    return panel


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--firms-dir", type=Path, default=None)
    parser.add_argument("--out", type=Path, default=None)
    opts = parser.parse_args()
    run(opts.firms_dir, opts.out)
