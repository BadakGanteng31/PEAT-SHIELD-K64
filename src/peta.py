"""Peta Y5: grid, gambut, hotspot, dan peta prioritas patroli dari risk_scores.csv.

Semua fungsi peta mengembalikan matplotlib Figure (tidak memanggil plt.show), jadi bisa dipakai di
notebook maupun disimpan ke file. Tidak memakai peta dasar daring; batas kabupaten digambar dari
geoBoundaries ADM2.

Aturan peta prioritas: yang ditampilkan PERINGKAT atau KATEGORI sel, bukan nilai skor dan bukan
"peluang X%". risk_score adalah skor risiko untuk mengurutkan sel, belum dikalibrasi sebagai probabilitas.

Pemakaian:
    python -m src.peta                    # peta grid, gambut, hotspot -> outputs/peta/
    from src.peta import baca_risk_scores, peta_prioritas
    fig = peta_prioritas(baca_risk_scores("outputs/risk_scores.csv"), muat_grid(), tanggal="2024-09-15")
"""
from pathlib import Path

import geopandas as gpd
import matplotlib
import numpy as np
import pandas as pd
from matplotlib import colors
from matplotlib.figure import Figure
from matplotlib.patches import Patch

from .build_grid import cell_polygons, load_riau_kabupaten
from .config import ROOT

GRID_PATH = ROOT / "data" / "processed" / "grid_riau_gambut.geojson"
GRID_ATTR_PATH = ROOT / "data" / "processed" / "grid_cells_attr.csv"
PANEL_PATH = ROOT / "data" / "processed" / "panel.csv"
RISK_PATH = ROOT / "outputs" / "risk_scores.csv"
OUT_DIR = ROOT / "outputs" / "peta"

# Kontrak final (22 Nov 2026) memakai risk_score seperti CLAUDE.md; nama lama dari dokumen pembagian tugas tetap diterima.
RISK_ALIASES = {"skor_risiko": "risk_score"}
WARNA_KATEGORI = ["#b2182b", "#ef8a62", "#fddbc7", "#f7f7f7"]  # urutan kategori paling prioritas dulu
BATAS_PETA = (100.0, 104.0, -1.25, 3.0)  # barat, timur, selatan, utara


# ---------------------------------------------------------------- data

def muat_grid(path: Path = GRID_PATH) -> gpd.GeoDataFrame:
    """109 sel gambut terpilih (Y2) beserta poligonnya."""
    return gpd.read_file(path)


def muat_semua_sel(path: Path = GRID_ATTR_PATH) -> gpd.GeoDataFrame:
    """272 sel kotak Riau beserta atribut Y2 dan poligonnya."""
    attr = pd.read_csv(path, dtype={"grid_id": str})
    return cell_polygons(attr.to_dict("records"))  # semua kolom atribut ikut terbawa


def baca_risk_scores(path_or_df) -> pd.DataFrame:
    """Baca dan periksa risk_scores.csv; kembalikan DataFrame dengan kolom risk_score.

    Wajib: grid_id, date, dan risk_score (atau skor_risiko). Opsional: peringkat, kategori, split,
    lat_center, lon_center, target_7d. Menolak duplikat (grid_id, date) dan risk_score bukan angka.
    """
    df = path_or_df.copy() if isinstance(path_or_df, pd.DataFrame) else pd.read_csv(
        path_or_df, dtype={"grid_id": str, "date": str})
    df = df.rename(columns={k: v for k, v in RISK_ALIASES.items() if k in df.columns and v not in df.columns})
    missing = [c for c in ("grid_id", "date", "risk_score") if c not in df.columns]
    if missing:
        raise ValueError(f"risk_scores kehilangan kolom wajib: {missing}")
    df["date"] = pd.to_datetime(df["date"]).dt.strftime("%Y-%m-%d")
    if df.duplicated(["grid_id", "date"]).any():
        raise ValueError("risk_scores punya duplikat (grid_id, date)")
    score = pd.to_numeric(df["risk_score"], errors="coerce")
    if (score.isna() & df["risk_score"].notna()).any():
        raise ValueError("risk_score berisi nilai bukan angka")
    df["risk_score"] = score
    return df


def tambah_peringkat(risk: pd.DataFrame) -> pd.DataFrame:
    """Peringkat per tanggal: 1 = skor tertinggi. Skor sama dapat peringkat sama; NaN tidak diberi peringkat.

    Bila kolom peringkat sudah ada (dari Deftrian), dipakai apa adanya.
    """
    out = risk.copy()
    if "peringkat" not in out.columns:
        out["peringkat"] = out.groupby("date")["risk_score"].rank(method="min", ascending=False)
    out["peringkat"] = out["peringkat"].astype("Int64")
    return out


def hotspot_per_sel(panel: pd.DataFrame, mulai: str | None = None, akhir: str | None = None) -> pd.DataFrame:
    """Total deteksi dan banyak hari ber-hotspot per sel dalam rentang tanggal (inklusif).

    Hari dengan hotspot_count NaN (satelit tidak merekam) tidak dihitung, dan banyaknya dilaporkan di
    kolom hari_nan; tidak dianggap 0.
    """
    p = panel
    if mulai is not None:
        p = p[p["date"] >= mulai]
    if akhir is not None:
        p = p[p["date"] <= akhir]
    hs = pd.to_numeric(p["hotspot_count"], errors="coerce")
    return (p.assign(_hs=hs, _aktif=hs.gt(0), _nan=hs.isna())
            .groupby("grid_id")
            .agg(total_deteksi=("_hs", "sum"), hari_hotspot=("_aktif", "sum"), hari_nan=("_nan", "sum"))
            .reset_index())


# ---------------------------------------------------------------- gambar

def _kanvas(judul: str, kab: gpd.GeoDataFrame | None, figsize=(8, 8)):
    fig = Figure(figsize=figsize)
    ax = fig.add_subplot()
    if kab is not None:
        kab.boundary.plot(ax=ax, color="#555555", linewidth=0.5, zorder=3)
    ax.set_xlim(*BATAS_PETA[:2])
    ax.set_ylim(*BATAS_PETA[2:])
    ax.set_aspect("equal")
    ax.set_xlabel("Bujur (°BT)")
    ax.set_ylabel("Lintang (°)")
    ax.set_title(judul, fontsize=11)
    return fig, ax


def _label_kabupaten(ax, kab: gpd.GeoDataFrame):
    for _, r in kab.iterrows():
        p = r.geometry.representative_point()
        ax.text(p.x, p.y, r["kabupaten"], fontsize=6, ha="center", color="#333333", zorder=4)


def peta_grid(semua_sel: gpd.GeoDataFrame, kab: gpd.GeoDataFrame | None = None) -> Figure:
    """Kotak grid 0,25 derajat: sel terpilih (gambut Riau) vs tidak terpilih."""
    fig, ax = _kanvas(f"Grid 0,25°: {int(semua_sel['is_selected'].sum())} sel gambut Riau terpilih "
                      f"dari {len(semua_sel)}", kab)
    semua_sel.plot(ax=ax, facecolor="none", edgecolor="#bbbbbb", linewidth=0.4)
    semua_sel[semua_sel["is_selected"]].plot(ax=ax, facecolor="#9ecae1", edgecolor="#3182bd", linewidth=0.6)
    if kab is not None:
        _label_kabupaten(ax, kab)
    ax.legend(handles=[Patch(facecolor="#9ecae1", edgecolor="#3182bd", label="sel terpilih"),
                       Patch(facecolor="none", edgecolor="#bbbbbb", label="sel lain di kotak Riau")],
              loc="lower left", fontsize=8)
    return fig


def peta_gambut(semua_sel: gpd.GeoDataFrame, kab: gpd.GeoDataFrame | None = None,
                kolom: str = "peat_fraction_riau") -> Figure:
    """Porsi luas sel yang bergambut (0-1); garis tebal = sel terpilih."""
    fig, ax = _kanvas("Porsi gambut per sel (gambut di dalam Riau)", kab)
    semua_sel.plot(ax=ax, column=kolom, cmap="YlOrBr", vmin=0, vmax=1, edgecolor="#dddddd", linewidth=0.3,
                   legend=True, legend_kwds={"label": "porsi luas sel bergambut", "shrink": 0.6})
    semua_sel[semua_sel["is_selected"]].boundary.plot(ax=ax, color="#08519c", linewidth=0.8)
    return fig


def peta_hotspot(panel: pd.DataFrame, grid: gpd.GeoDataFrame, kab: gpd.GeoDataFrame | None = None,
                 mulai: str | None = None, akhir: str | None = None,
                 nilai: str = "hari_hotspot") -> Figure:
    """Hotspot per sel terpilih dalam rentang tanggal; nilai = 'hari_hotspot' atau 'total_deteksi'."""
    hs = hotspot_per_sel(panel, mulai, akhir)
    g = grid[["grid_id", "geometry"]].merge(hs, on="grid_id", how="left")
    rentang = f"{mulai or panel['date'].min()} s.d. {akhir or panel['date'].max()}"
    label = {"hari_hotspot": "hari dengan hotspot", "total_deteksi": "total deteksi hotspot"}[nilai]
    fig, ax = _kanvas(f"Hotspot VIIRS per sel, {rentang}", kab)
    vmax = max(float(g[nilai].max()), 1.0)
    g.plot(ax=ax, column=nilai, cmap="Reds", norm=colors.LogNorm(vmin=1, vmax=vmax) if vmax > 10 else None,
           edgecolor="#dddddd", linewidth=0.3, legend=True,
           legend_kwds={"label": label, "shrink": 0.6}, missing_kwds={"color": "#f0f0f0"})
    g[g[nilai].fillna(0) == 0].plot(ax=ax, color="#f7f7f7", edgecolor="#dddddd", linewidth=0.3)
    ax.text(0.01, 0.01, "Hari tanpa rekaman satelit tidak dihitung. Hotspot = deteksi panas satelit, "
            "bukan kebakaran pasti.", transform=ax.transAxes, fontsize=6.5, color="#444444")
    return fig


def peta_prioritas(risk: pd.DataFrame, grid: gpd.GeoDataFrame, tanggal: str | None = None,
                   kab: gpd.GeoDataFrame | None = None, top_n: int = 10) -> Figure:
    """Peta prioritas patroli untuk satu tanggal.

    Bila risk punya kolom kategori, sel diwarnai per kategori (urutan kategori mengikuti peringkat
    terbaiknya). Bila tidak, sel diwarnai menurut peringkat. top_n sel teratas diberi nomor peringkat.
    Nilai risk_score tidak ditampilkan.
    """
    r = tambah_peringkat(baca_risk_scores(risk))
    tanggal = tanggal or r["date"].max()
    r = r[r["date"] == tanggal]
    if r.empty:
        raise ValueError(f"Tidak ada skor untuk tanggal {tanggal}")
    g = grid[["grid_id", "geometry"]].merge(r[["grid_id", "peringkat"] + (["kategori"] if "kategori" in r else [])],
                                            on="grid_id", how="left")
    if g["peringkat"].isna().all():
        raise ValueError("Tidak ada grid_id risk_scores yang cocok dengan grid")

    fig, ax = _kanvas(f"Prioritas patroli, {tanggal} (1 = paling prioritas)", kab)
    if "kategori" in g.columns:
        urutan = (g.dropna(subset=["kategori"]).groupby("kategori")["peringkat"].min().sort_values().index)
        warna = dict(zip(urutan, WARNA_KATEGORI + ["#cccccc"] * max(0, len(urutan) - len(WARNA_KATEGORI))))
        g.plot(ax=ax, color=[warna.get(k, "#f0f0f0") for k in g["kategori"]], edgecolor="#999999", linewidth=0.3)
        ax.legend(handles=[Patch(facecolor=warna[k], edgecolor="#999999", label=str(k)) for k in urutan],
                  title="kategori", loc="lower left", fontsize=8)
    else:
        n = int(g["peringkat"].max())
        g.plot(ax=ax, column=g["peringkat"].astype(float), cmap="YlOrRd_r", vmin=1, vmax=max(n, 2),
               edgecolor="#999999", linewidth=0.3, legend=True,
               legend_kwds={"label": "peringkat (1 = paling prioritas)", "shrink": 0.6},
               missing_kwds={"color": "#f0f0f0"})
    top = g[g["peringkat"] <= top_n]
    top.boundary.plot(ax=ax, color="black", linewidth=1.0, zorder=5)
    for _, row in top.iterrows():
        c = row.geometry.centroid
        ax.text(c.x, c.y, str(int(row["peringkat"])), ha="center", va="center", fontsize=7,
                fontweight="bold", zorder=6)
    ax.text(0.01, 0.01, "Urutan skor risiko model, bukan peluang kebakaran.", transform=ax.transAxes,
            fontsize=6.5, color="#444444")
    return fig


def tabel_prioritas(risk: pd.DataFrame, grid: gpd.GeoDataFrame, tanggal: str | None = None,
                    top_n: int = 10) -> pd.DataFrame:
    """Daftar top_n sel prioritas untuk satu tanggal: peringkat, grid_id, kabupaten, koordinat pusat."""
    r = tambah_peringkat(baca_risk_scores(risk))
    tanggal = tanggal or r["date"].max()
    r = r[(r["date"] == tanggal) & r["grid_id"].isin(grid["grid_id"])]
    cols = ["grid_id"] + [c for c in ("kabupaten", "lat_center", "lon_center") if c in grid.columns]
    out = r.merge(pd.DataFrame(grid[cols]), on="grid_id", how="left", suffixes=("_risk", ""))
    keep = ["peringkat", "grid_id"] + [c for c in ("kategori", "kabupaten", "lat_center", "lon_center")
                                       if c in out.columns]
    return out.sort_values("peringkat").head(top_n)[keep].reset_index(drop=True)


def simpan(fig: Figure, path: Path, dpi: int = 150) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=dpi, bbox_inches="tight")
    return path


def run() -> list[Path]:
    """Buat peta grid, gambut, dan hotspot dari data asli; peta prioritas bila risk_scores.csv sudah ada."""
    kab = load_riau_kabupaten()
    semua = muat_semua_sel()
    grid = muat_grid()
    panel = pd.read_csv(PANEL_PATH, dtype={"grid_id": str, "date": str})
    out = [
        simpan(peta_grid(semua, kab), OUT_DIR / "peta_grid.png"),
        simpan(peta_gambut(semua, kab), OUT_DIR / "peta_gambut.png"),
        simpan(peta_hotspot(panel, grid, kab), OUT_DIR / "peta_hotspot_2019_2025.png"),
    ]
    if RISK_PATH.exists():
        out.append(simpan(peta_prioritas(pd.read_csv(RISK_PATH, dtype={"grid_id": str, "date": str}), grid,
                                         kab=kab), OUT_DIR / "peta_prioritas.png"))
    else:
        print(f"  {RISK_PATH} belum ada; peta prioritas dilewati")
    for p in out:
        print("Peta:", p)
    return out


if __name__ == "__main__":
    matplotlib.use("Agg")
    run()
