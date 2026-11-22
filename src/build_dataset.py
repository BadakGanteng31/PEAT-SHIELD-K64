"""Panel Y3: gabungkan grid gambut Riau, hotspot harian, dan cuaca harian menjadi panel.csv.

INPUT:  data/processed/grid_riau_gambut.geojson   (Y2, src/build_grid.py)
        data/interim/firms_grid_daily.csv         (N3)
        data/interim/weather_grid_daily.csv       (N2)
        data/raw/firms/*.csv                      (N1, hanya untuk mendeteksi hari outage satelit)
OUTPUT: data/processed/panel.csv
        outputs/laporan_nan_panel.md

Aturan:
1. Tidak ada fillna(0). Pasangan (grid_id, date) yang tidak ada di file sumber menjadi NaN.
2. Dua perbaikan "0 palsu" (disepakati tim 22 Nov 2026; bisa dimatikan untuk analisis sensitivitas):
   a. soil_zero_to_nan: kelembapan tanah tepat 0 -> NaN. Nilai 0 berasal dari titik pusat sel di laut
      (Open-Meteo), bukan tanah kering; tanah gambut di darat tidak pernah tepat 0.
   b. outage_to_nan: hotspot_count -> NaN pada tanggal WIB ketika arsip FIRMS kosong total di seluruh
      area unduhan (termasuk sumber panas tetap/suar gas). Satelit tidak merekam, jadi "tidak ada hotspot"
      tidak diketahui. Dengan outage_mode="any", tanggal yang kehilangan lintasan siang ATAU malam juga
      dianggap outage.
3. validate_panel menolak kolom wajib hilang, duplikat (grid_id, date), celah tanggal, dan hotspot negatif
   atau pecahan.

Pemakaian:
    python -m src.build_dataset
    python -m src.build_dataset --no-soil-zero-nan --no-outage-nan
"""
import argparse
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd

from .config import END, ROOT, START

GRID_PATH = ROOT / "data" / "processed" / "grid_riau_gambut.geojson"
FIRMS_PATH = ROOT / "data" / "interim" / "firms_grid_daily.csv"
WEATHER_PATH = ROOT / "data" / "interim" / "weather_grid_daily.csv"
RAW_FIRMS_DIR = ROOT / "data" / "raw" / "firms"
PANEL_PATH = ROOT / "data" / "processed" / "panel.csv"
REPORT_PATH = ROOT / "outputs" / "laporan_nan_panel.md"

WEATHER_COLS = ["tmax_c", "rain_mm", "humidity_pct", "wind_kmh", "soil_moisture_0_7", "soil_moisture_7_28"]
SOIL_COLS = ["soil_moisture_0_7", "soil_moisture_7_28"]
REQUIRED_COLS = ["grid_id", "date", "lat_center", "lon_center", "hotspot_count", *WEATHER_COLS]
OPTIONAL_COLS = ["kabupaten", "peat_fraction"]
GRID_ID_PATTERN = r"riau_\d{2}_\d{2}"
DATE_PATTERN = r"\d{4}-\d{2}-\d{2}"


# ---------------------------------------------------------------- validasi

def validate_panel(panel: pd.DataFrame, start: str | None = None, end: str | None = None) -> None:
    """Lempar ValueError berisi SEMUA masalah bila panel melanggar kontrak panel.csv.

    Dicek: kolom wajib; grid_id/date tidak kosong dan berformat benar; (grid_id, date) unik; tiap grid
    berupa deret harian tanpa celah dan semua grid mencakup rentang tanggal yang sama (bila start/end
    diberikan, rentang itu harus tepat start..end); hotspot_count bilangan bulat >= 0 atau NaN;
    lat_center/lon_center tetap per grid. Nilai cuaca NaN diizinkan (NaN bukan 0).
    """
    problems = []
    missing = [c for c in REQUIRED_COLS if c not in panel.columns]
    if missing:
        raise ValueError(f"Kolom wajib hilang: {missing}")

    gid, date = panel["grid_id"], panel["date"]
    if gid.isna().any() or date.isna().any():
        problems.append("grid_id atau date kosong")
    bad_gid = ~gid.astype(str).str.fullmatch(GRID_ID_PATTERN)
    if bad_gid.any():
        problems.append(f"grid_id salah format: {sorted(gid[bad_gid].astype(str).unique())[:5]}")
    bad_date = ~date.astype(str).str.fullmatch(DATE_PATTERN)
    if bad_date.any():
        problems.append(f"date bukan YYYY-MM-DD: {sorted(date[bad_date].astype(str).unique())[:5]}")

    dup = panel.duplicated(["grid_id", "date"])
    if dup.any():
        problems.append(f"duplikat (grid_id, date): {int(dup.sum())} baris")

    if not bad_date.any() and not dup.any():
        d = pd.to_datetime(date)
        span = d.groupby(gid).agg(["min", "max", "size"])
        expected_days = (span["max"] - span["min"]).dt.days + 1
        gaps = span.index[expected_days != span["size"]]
        if len(gaps):
            problems.append(f"celah tanggal pada {len(gaps)} grid, mis. {list(gaps[:5])}")
        if span["min"].nunique() > 1 or span["max"].nunique() > 1:
            problems.append("rentang tanggal tidak sama antar grid")
        if start is not None and (span["min"] != pd.Timestamp(start)).any():
            problems.append(f"ada grid yang tidak mulai di {start}")
        if end is not None and (span["max"] != pd.Timestamp(end)).any():
            problems.append(f"ada grid yang tidak berakhir di {end}")

    hs = pd.to_numeric(panel["hotspot_count"], errors="coerce")
    if (hs.isna() & panel["hotspot_count"].notna()).any():
        problems.append("hotspot_count berisi nilai bukan angka")
    known = hs.dropna()
    if (known < 0).any() or (known != np.floor(known)).any():
        problems.append("hotspot_count negatif atau pecahan")

    for c in ("lat_center", "lon_center"):
        if (panel.groupby("grid_id")[c].nunique(dropna=False) > 1).any():
            problems.append(f"{c} tidak tetap per grid")

    if problems:
        raise ValueError("Panel tidak lolos validate_panel:\n- " + "\n- ".join(problems))


# ---------------------------------------------------------------- outage satelit

def detect_outage_days(raw_firms_dir: Path = RAW_FIRMS_DIR, start: str = START, end: str = END,
                       mode: str = "total") -> pd.DataFrame:
    """Tanggal WIB ketika lintasan S-NPP tidak terekam di seluruh area arsip FIRMS mentah.

    Dihitung dari SEMUA deteksi mentah (semua confidence dan type, termasuk suar gas) sebagai penanda
    satelit merekam. Waktu UTC dikonversi ke WIB seperti di fetch_firms, jadi lintasan malam
    (~17-19 UTC) masuk ke tanggal WIB berikutnya.
    mode="total": tanpa deteksi sama sekali; mode="any": lintasan siang ATAU malam kosong.
    Kolom: date (YYYY-MM-DD), n_day, n_night, status ("kosong total" / "siang hilang" / "malam hilang").
    """
    if mode not in ("total", "any"):
        raise ValueError("mode harus 'total' atau 'any'")
    files = sorted(Path(raw_firms_dir).glob("*.csv"))
    if not files:
        raise FileNotFoundError(f"Tidak ada CSV FIRMS mentah di {raw_firms_dir}")
    raw = pd.concat([pd.read_csv(p, usecols=["acq_date", "acq_time", "daynight"]) for p in files],
                    ignore_index=True)
    t = raw["acq_time"].astype(str).str.replace(r"\.0$", "", regex=True).str.zfill(4)
    ts = pd.to_datetime(raw["acq_date"].astype(str) + " " + t, format="%Y-%m-%d %H%M", utc=True)
    raw["date"] = ts.dt.tz_convert("Asia/Jakarta").dt.tz_localize(None).dt.normalize()
    days = pd.date_range(start, end, freq="D")
    counts = (raw.groupby(["date", raw["daynight"].str.upper()]).size().unstack(fill_value=0)
              .reindex(index=days, columns=["D", "N"], fill_value=0))
    out = pd.DataFrame({"n_day": counts["D"], "n_night": counts["N"]})
    out["status"] = np.select(
        [(out.n_day == 0) & (out.n_night == 0), out.n_day == 0, out.n_night == 0],
        ["kosong total", "siang hilang", "malam hilang"], default="")
    keep = out["status"].eq("kosong total") if mode == "total" else out["status"].ne("")
    out = out[keep].rename_axis("date").reset_index()
    out["date"] = out["date"].dt.strftime("%Y-%m-%d")
    return out[["date", "n_day", "n_night", "status"]]


# ---------------------------------------------------------------- panel

def build_panel(grid: pd.DataFrame, firms: pd.DataFrame, weather: pd.DataFrame,
                start: str = START, end: str = END, soil_zero_to_nan: bool = True,
                outage_dates=()) -> tuple[pd.DataFrame, dict]:
    """Panel harian (grid terpilih x semua tanggal) tanpa fillna(0). Mengembalikan (panel, statistik).

    grid: minimal grid_id, lat_center, lon_center; kabupaten dan peat_fraction ikut bila ada.
    outage_dates: tanggal 'YYYY-MM-DD' yang hotspot_count-nya dijadikan NaN.
    """
    gcols = ["grid_id", "lat_center", "lon_center"] + [c for c in OPTIONAL_COLS if c in grid.columns]
    g = pd.DataFrame(grid[gcols]).drop_duplicates("grid_id")
    dates = pd.date_range(start, end, freq="D").strftime("%Y-%m-%d")
    base = pd.MultiIndex.from_product([g["grid_id"], dates], names=["grid_id", "date"]).to_frame(index=False)

    f = firms[["grid_id", "date", "hotspot_count"]]
    w = weather[["grid_id", "date", *WEATHER_COLS]]
    for name, df in (("firms", f), ("weather", w)):
        if df.duplicated(["grid_id", "date"]).any():
            raise ValueError(f"{name}: ada duplikat (grid_id, date)")

    panel = base.merge(g, on="grid_id", how="left")
    panel = panel.merge(f, on=["grid_id", "date"], how="left")
    panel = panel.merge(w, on=["grid_id", "date"], how="left")
    stats = {
        "missing_firms_rows": int(panel["hotspot_count"].isna().sum()),
        "missing_weather_rows": int(panel[WEATHER_COLS].isna().all(axis=1).sum()),
    }

    stats["soil_zero_rows"] = {c: int(panel[c].eq(0).sum()) for c in SOIL_COLS}
    stats["soil_zero_cells"] = sorted(panel.loc[panel[SOIL_COLS].eq(0).any(axis=1), "grid_id"].unique())
    if soil_zero_to_nan:
        for c in SOIL_COLS:
            panel[c] = panel[c].mask(panel[c].eq(0))

    outage = set(outage_dates)
    on_outage = panel["date"].isin(outage)
    stats["outage_days"] = len(outage & set(dates))
    stats["outage_rows"] = int(on_outage.sum())
    stats["outage_hotspots_dropped"] = int(panel.loc[on_outage, "hotspot_count"].fillna(0).sum())
    panel["hotspot_count"] = panel["hotspot_count"].mask(on_outage).astype("Int64")

    cols = REQUIRED_COLS + [c for c in OPTIONAL_COLS if c in panel.columns]
    panel = panel[cols].sort_values(["grid_id", "date"]).reset_index(drop=True)
    return panel, stats


# ---------------------------------------------------------------- laporan

def _pct(n, total):
    return f"{n / total * 100:.2f}%" if total else "-"


def nan_report(panel: pd.DataFrame, stats: dict, outage: pd.DataFrame, settings: dict) -> str:
    n = len(panel)
    year = panel["date"].str[:4]
    cols = ["hotspot_count", *WEATHER_COLS]
    lines = [
        "# Laporan NaN panel (Y3)",
        "",
        "Dibuat oleh `src/build_dataset.py`. Angka di bawah dihitung dari `data/processed/panel.csv`.",
        "",
        "## Ringkasan",
        f"- Periode: `{panel['date'].min()}` s.d. `{panel['date'].max()}`, {panel['date'].nunique():,} hari",
        f"- Sel grid: {panel['grid_id'].nunique()} (sel gambut Riau terpilih di Y2)",
        f"- Baris: {n:,}",
        f"- Pengaturan: soil_zero_to_nan = `{settings['soil_zero_to_nan']}`, "
        f"outage_to_nan = `{settings['outage_to_nan']}` (mode `{settings['outage_mode']}`)",
        f"- Pasangan (grid_id, date) tanpa data hotspot di file sumber: {stats['missing_firms_rows']:,}; "
        f"tanpa data cuaca: {stats['missing_weather_rows']:,}",
        "- Tidak ada `fillna(0)`. NaN di bawah berarti nilai tidak diketahui.",
        "",
        "## NaN per kolom",
        "| Kolom | NaN | Persen |",
        "| :--- | ---: | ---: |",
        *[f"| `{c}` | {int(panel[c].isna().sum()):,} | {_pct(int(panel[c].isna().sum()), n)} |" for c in cols],
        "",
        "## NaN per tahun (persen baris)",
        "| Tahun | Baris | " + " | ".join(f"`{c}`" for c in cols) + " |",
        "| :---: | ---: | " + " | ".join("---:" for _ in cols) + " |",
    ]
    for y, grp in panel.groupby(year):
        lines.append(f"| {y} | {len(grp):,} | " + " | ".join(f"{grp[c].isna().mean() * 100:.2f}%" for c in cols) + " |")

    sz = stats["soil_zero_rows"]
    lines += [
        "",
        "## Kelembapan tanah bernilai 0",
        f"Di data sumber (sebelum diubah), baris bernilai tepat 0: `soil_moisture_0_7` {sz['soil_moisture_0_7']:,}, "
        f"`soil_moisture_7_28` {sz['soil_moisture_7_28']:,}, pada {len(stats['soil_zero_cells'])} sel: "
        + (", ".join(f"`{c}`" for c in stats["soil_zero_cells"]) or "-") + ".",
        "Nilai 0 berasal dari titik pusat sel yang jatuh di laut (Open-Meteo), bukan tanah kering. "
        + ("Semuanya diubah menjadi NaN." if settings["soil_zero_to_nan"] else "Dibiarkan 0 (soil_zero_to_nan mati)."),
        "",
        "## Hari outage satelit VIIRS S-NPP",
        f"Tanggal WIB tanpa deteksi apa pun di seluruh area arsip FIRMS mentah (termasuk suar gas): "
        f"{int((outage['status'] == 'kosong total').sum())} hari. Tanggal yang hanya kehilangan lintasan siang "
        f"atau malam: {int((outage['status'] != 'kosong total').sum())} hari.",
    ]
    if settings["outage_to_nan"]:
        lines.append(f"`hotspot_count` dijadikan NaN pada {stats['outage_days']} tanggal ({stats['outage_rows']:,} baris; "
                     f"hotspot yang tertimpa: {stats['outage_hotspots_dropped']}). `features.add_target` membuat "
                     "`target_7d` NaN bila jendela t+1..t+7 memuat NaN dan tidak ada hotspot yang terdeteksi.")
    else:
        lines.append("Dibiarkan 0 (outage_to_nan mati).")
    lines += ["", "| Tanggal (WIB) | Deteksi siang | Deteksi malam | Status | Dijadikan NaN |",
              "| :---: | ---: | ---: | :--- | :---: |"]
    applied = set(settings.get("applied_outage_dates", ()))
    for r in outage.itertuples():
        lines.append(f"| {r.date} | {r.n_day} | {r.n_night} | {r.status} | {'ya' if r.date in applied else 'tidak'} |")
    lines += [
        "",
        "## Keterbatasan",
        "1. Hari yang hanya kehilangan satu lintasan tetap dipakai (kecuali mode `any`); hotspot hari itu bisa "
        "kurang terhitung.",
        "2. Outage dideteksi dari seluruh area unduhan, bukan khusus Riau; lintasan yang hilang hanya di atas "
        "Riau tidak terdeteksi.",
        "3. Tanggal 2019-01-01 WIB kehilangan lintasan malam 2018-12-31 UTC karena tidak ikut terunduh.",
        "4. Tutupan awan tebal dan asap juga membuat hotspot tidak terdeteksi; itu tidak dijadikan NaN.",
    ]
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------- jalankan

def run(soil_zero_to_nan: bool = True, outage_to_nan: bool = True, outage_mode: str = "total") -> pd.DataFrame:
    grid = gpd.read_file(GRID_PATH)
    firms = pd.read_csv(FIRMS_PATH, dtype={"grid_id": str, "date": str})
    weather = pd.read_csv(WEATHER_PATH, dtype={"grid_id": str, "date": str})
    outage = detect_outage_days(mode="any")  # laporan selalu memuat semua tanggal bermasalah
    applied = []
    if outage_to_nan:
        applied = outage["date"] if outage_mode == "any" else outage.loc[outage.status == "kosong total", "date"]
        applied = list(applied)
    panel, stats = build_panel(grid, firms, weather, soil_zero_to_nan=soil_zero_to_nan, outage_dates=applied)
    validate_panel(panel, start=START, end=END)

    PANEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    panel.to_csv(PANEL_PATH, index=False, na_rep="")
    settings = {"soil_zero_to_nan": soil_zero_to_nan, "outage_to_nan": outage_to_nan,
                "outage_mode": outage_mode, "applied_outage_dates": applied}
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text(nan_report(panel, stats, outage, settings), encoding="utf-8")
    print(f"Selesai Y3: {len(panel):,} baris ({panel.grid_id.nunique()} grid) -> {PANEL_PATH}; "
          f"laporan -> {REPORT_PATH}")
    return panel


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-soil-zero-nan", action="store_true")
    ap.add_argument("--no-outage-nan", action="store_true")
    ap.add_argument("--outage-mode", choices=["total", "any"], default="total")
    a = ap.parse_args()
    run(soil_zero_to_nan=not a.no_soil_zero_nan, outage_to_nan=not a.no_outage_nan, outage_mode=a.outage_mode)
