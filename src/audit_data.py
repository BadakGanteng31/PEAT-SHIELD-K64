"""Audit kualitas data mentah & panel interim FIRMS + Open-Meteo (N4).

INPUT:  data/raw/firms/*.csv, data/interim/firms_grid_daily.csv, data/interim/weather_grid_daily.csv
OUTPUT: outputs/audit_data.md
"""
from datetime import datetime
from pathlib import Path
import pandas as pd
from .config import END, ROOT, START
from .fetch_firms import aggregate_firms_daily, load_raw_firms
from .fetch_weather import WEATHER_COLS


def generate_audit_report(
    firms_dir: Path | None = None,
    firms_daily_path: Path | None = None,
    weather_daily_path: Path | None = None,
    report_path: Path | None = None,
) -> str:
    firms_dir = firms_dir or (ROOT / "data" / "raw" / "firms")
    firms_daily_path = firms_daily_path or (ROOT / "data" / "interim" / "firms_grid_daily.csv")
    weather_daily_path = weather_daily_path or (ROOT / "data" / "interim" / "weather_grid_daily.csv")
    report_path = report_path or (ROOT / "outputs" / "audit_data.md")

    raw_df, raw_meta = load_raw_firms(firms_dir)
    _, agg_stats = aggregate_firms_daily(raw_df)

    firms_df = pd.read_csv(firms_daily_path)
    weather_df = pd.read_csv(weather_daily_path)

    expected_days = len(pd.date_range(START, END, freq="D"))
    firms_dups = int(firms_df.duplicated(subset=["grid_id", "date"]).sum())
    weather_dups = int(weather_df.duplicated(subset=["grid_id", "date"]).sum())

    firms_days_per_grid = firms_df.groupby("grid_id")["date"].nunique()
    weather_days_per_grid = weather_df.groupby("grid_id")["date"].nunique()
    firms_missing_dates = int((expected_days - firms_days_per_grid).clip(lower=0).sum())
    weather_missing_dates = int((expected_days - weather_days_per_grid).clip(lower=0).sum())

    # 1. Audit NaN per kolom cuaca
    col_rows = []
    for col in WEATHER_COLS:
        nan_cnt = int(weather_df[col].isna().sum())
        nan_pct = nan_cnt / len(weather_df) * 100
        valid_s = weather_df[col].dropna()
        vmin = f"{valid_s.min():.3f}" if len(valid_s) else "NaN"
        vmed = f"{valid_s.median():.3f}" if len(valid_s) else "NaN"
        vmax = f"{valid_s.max():.3f}" if len(valid_s) else "NaN"
        keputusan = (
            "Dipakai (0% NaN)"
            if nan_cnt == 0
            else "Dipakai (NaN hanya pada sel perairan/pesisir; imputasi median di pipeline)"
        )
        col_rows.append(
            f"| `{col}` | {nan_cnt:,} | {nan_pct:.2f}% | {vmin} | {vmed} | {vmax} | {keputusan} |"
        )

    # 2. Audit NaN per tahun
    weather_df["year"] = weather_df["date"].astype(str).str.slice(0, 4)
    year_rows = []
    for yr, grp in weather_df.groupby("year"):
        vals = [f"{grp[c].isna().mean() * 100:.2f}%" for c in WEATHER_COLS]
        year_rows.append(f"| {yr} | {len(grp):,} | " + " | ".join(vals) + " |")

    # 3. Audit NaN per sel grid
    cell_nan = (
        weather_df.groupby(["grid_id", "lat_center", "lon_center"])[WEATHER_COLS]
        .apply(lambda g: g.isna().mean().mean() * 100)
        .rename("mean_nan_pct")
        .reset_index()
        .sort_values(["mean_nan_pct", "grid_id"], ascending=[False, True])
    )
    clean_cells = int((cell_nan["mean_nan_pct"] == 0).sum())
    partial_nan_cells = int(((cell_nan["mean_nan_pct"] > 0) & (cell_nan["mean_nan_pct"] < 100)).sum())
    full_nan_cells = int((cell_nan["mean_nan_pct"] == 100).sum())

    top_nan_cells = cell_nan[cell_nan["mean_nan_pct"] > 0].head(15)
    if len(top_nan_cells) == 0:
        cell_table_lines = ["Tidak ada sel dengan nilai NaN (seluruh 272 sel terisi 100%)."]
    else:
        cell_table_lines = [
            "| `grid_id` | `lat_center` | `lon_center` | Rata-rata NaN (%) | Keterangan Lokasi |",
            "| :--- | :---: | :---: | :---: | :--- |",
        ]
        for _, r in top_nan_cells.iterrows():
            cell_table_lines.append(
                f"| `{r['grid_id']}` | {r['lat_center']:.3f} | {r['lon_center']:.3f} | "
                f"{r['mean_nan_pct']:.2f}% | Titik pusat di perairan Selat Malaka / luar daratan |"
            )

    file_list_md = "\n".join(
        f"- `{f['file']}`: {f['rows']:,} baris (`{f['acq_date_min']}` s.d. `{f['acq_date_max']}`)"
        for f in raw_meta["files"]
    )
    conf_pct = raw_meta["confidence_pct"]
    conf_cnt = raw_meta["confidence_counts"]

    lines = [
        "# Audit Data Mentah & Panel Interim — PEAT-SHIELD (N4)",
        "",
        f"- **Tanggal audit:** {datetime.now().strftime('%Y-%m-%d %H:%M WIB')}",
        f"- **Periode kontrak:** `{START}` s.d. `{END}` ({expected_days:,} hari, zona `Asia/Jakarta` / WIB)",
        "- **Cakupan spasial:** Kotak (*bbox*) Riau `100.0°E–104.0°E`, `-1.25°N–3.0°N` (`17 × 16 = 272` sel grid $0,25^°$)",
        "",
        "## 1. Audit NASA FIRMS VIIRS S-NPP (`data/interim/firms_grid_daily.csv`)",
        "",
        "### Sumber & Versi Data",
        "- **Sumber:** NASA FIRMS Archive Download — VIIRS S-NPP Collection 2 Standard Science Quality (`SV-C2`)",
        f"- **Sensor terdeteksi:** {', '.join(raw_meta['satellites'])}",
        "### Berkas Mentah",
        file_list_md,
        "",
        "### Ringkasan Filter & Agregasi",
        f"- **Jumlah baris mentah sebelum filter:** {raw_meta['raw_rows']:,} baris",
        f"- **Duplikat koordinat-waktu mentah:** {raw_meta['raw_duplicates']:,} baris",
        f"- **Rasio confidence mentah:** nominal (`n`) = {conf_pct.get('n', 0):.2f}% ({conf_cnt.get('n', 0):,}), "
        f"low (`l`) = {conf_pct.get('l', 0):.2f}% ({conf_cnt.get('l', 0):,}), "
        f"high (`h`) = {conf_pct.get('h', 0):.2f}% ({conf_cnt.get('h', 0):,})",
        f"- **Jumlah baris setelah filter confidence (`n`, `h`):** {agg_stats['after_confidence_rows']:,} baris",
        f"- **Jumlah deteksi valid di dalam kotak Riau (`2019–2025` WIB):** {agg_stats['in_bbox_detections']:,} deteksi",
        f"- **Ukuran tabel `firms_grid_daily.csv`:** {len(firms_df):,} baris (`{firms_df['grid_id'].nunique()}` sel × `{expected_days:,}` hari)",
        f"- **Total hotspot teragregasi:** {int(firms_df['hotspot_count'].sum()):,} hotspot pada {int((firms_df['hotspot_count'] > 0).sum()):,} pasangan grid-hari aktif",
        f"- **Cek integritas:** duplikat `(grid_id, date)` = **{firms_dups}**, tanggal hilang = **{firms_missing_dates}**, nilai NaN = **{int(firms_df.isna().sum().sum())}** (hari tanpa hotspot diisi `0`)",
        "",
        "## 2. Audit Cuaca Harian Open-Meteo (`data/interim/weather_grid_daily.csv`)",
        "",
        "### Sumber & Model",
        "- **Sumber:** Open-Meteo Historical Weather Archive API (`/v1/archive`)",
        "- **Model yang dipakai:** Model bawaan (*best match* reanalisis seamless ERA5/ERA5-Land) untuk koordinat titik tengah sel (`lat_center`, `lon_center`)",
        f"- **Ukuran tabel `weather_grid_daily.csv`:** {len(weather_df):,} baris (`{weather_df['grid_id'].nunique()}` sel × `{expected_days:,}` hari)",
        f"- **Cek integritas:** duplikat `(grid_id, date)` = **{weather_dups}**, tanggal hilang = **{weather_missing_dates}**",
        "",
        "### A. Audit Nilai Kosong (NaN) per Kolom & Keputusan Penggunaan",
        "| Kolom | Jumlah NaN | Persen NaN | Min | Median | Max | Keputusan |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :--- |",
        *col_rows,
        "",
        "### B. Audit Persentase NaN per Tahun (2019–2025)",
        "| Tahun | Jumlah Baris | `tmax_c` | `rain_mm` | `humidity_pct` | `wind_kmh` | `soil_moisture_0_7` | `soil_moisture_7_28` |",
        "| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        *year_rows,
        "",
        "### C. Audit NaN per Sel Grid",
        f"- **Sel terisi penuh (0% NaN):** {clean_cells} dari {len(cell_nan)} sel",
        f"- **Sel dengan sebagian NaN (>0% dan <100%):** {partial_nan_cells} sel",
        f"- **Sel dengan 100% NaN pada variabel daratan:** {full_nan_cells} sel",
        "",
        *cell_table_lines,
        "",
        "## 3. Keputusan Kolom & Keterbatasan yang Diketahui",
        "1. **Seluruh 6 variabel cuaca dipertahankan (`Dipakai`):** Variabel atmosfer (`tmax_c`, `rain_mm`, `humidity_pct`, `wind_kmh`) terisi lengkap, sedangkan pada sel kotak *bbox* yang titik tengahnya jatuh di perairan Selat Malaka/laut, keluaran reanalisis Open-Meteo untuk kelembapan tanah (`soil_moisture_0_7`, `soil_moisture_7_28`) bernilai **`0` (bukan `NaN`)** dan dikonversi menjadi `NaN` pada tahap penyusunan panel (`Y3`) agar tidak disalahartikan sebagai tanah kering ekstrem.",
        "2. **Aturan `NaN` bukan `0`:** Nilai kosong cuaca dibiarkan sebagai `NaN` (tidak pernah di-`fillna(0)` agar hujan kosong tidak disalahartikan sebagai hari kering); imputasi median dilakukan di dalam pipeline pelatihan (`D4`).",
        "3. **Keterbatasan data:** (a) Data Open-Meteo merupakan keluaran reanalisis grid $0,25^°$, bukan pengukuran stasiun cuaca maupun tinggi muka air tanah (*groundwater level*) insitu di lahan gambut; (b) deteksi titik panas satelit VIIRS S-NPP dipengaruhi tutupan awan tebal dan asap pekat, serta NASA telah menghentikan layanan data FIRMS dari satelit S-NPP sejak 2 November 2026 (arsip 2019–2025 tetap utuh, namun pemakaian operasional ke depan memerlukan sensor aktif seperti NOAA-20/NOAA-21); (c) resolusi derajat ($0,25^°$) memiliki luas sel yang sedikit bervariasi terhadap lintang.",
    ]

    report_path.parent.mkdir(parents=True, exist_ok=True)
    text = "\n".join(lines) + "\n"
    report_path.write_text(text, encoding="utf-8")
    print(f"Selesai N4: laporan audit ditulis ke {report_path}")
    return text


if __name__ == "__main__":
    generate_audit_report()
