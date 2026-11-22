"""Tabel grid Y2: porsi Riau, porsi gambut, dan kabupaten dominan per sel 0,25 derajat; saring sel gambut.

INPUT:  data/raw/admin/geoBoundaries-IDN-ADM2_simplified.geojson, data/raw/peat/*.tif (lihat src/fetch_geo.py)
OUTPUT: data/processed/grid_cells_attr.csv      (272 sel kotak Riau + atribut, untuk audit)
        data/processed/grid_riau_gambut.geojson (sel terpilih + poligon sel)

Definisi kolom (semua porsi dihitung terhadap luas SATU sel penuh, 0..1):
  riau_fraction       luas sel yang berada di dalam Provinsi Riau
  peat_fraction       luas sel yang bergambut, di dalam maupun di luar Riau. Dipakai karena hotspot
                      (firms_grid_daily) dihitung untuk sel penuh, bukan hanya bagian Riau-nya.
  peat_fraction_riau  luas sel yang bergambut DAN di dalam Riau
  kabupaten           kabupaten/kota Riau dengan irisan terluas di sel; kosong bila sel di luar Riau
  kabupaten_fraction  luas irisan kabupaten itu terhadap luas sel

Sel terpilih: peat_fraction_riau >= MIN_PEAT_FRACTION_RIAU (0,05; disepakati 22 Nov 2026).
Dari 159 sel yang menyentuh Riau: 109 sel terpilih, memuat 78,8% hotspot sel-sel Riau. Ambang 0,05 adalah
titik patah sebaran (>=0,01: 130 sel, >=0,05: 109, >=0,1: 104) dan membuang sel yang hanya tersentuh
tipis di tepi/pesisir.

Pemakaian:
    python -m src.build_grid
"""
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
from rasterio.features import geometry_mask
from rasterio.windows import from_bounds
from shapely.geometry import box

from .config import ROOT, STEP, grid_cells
from .fetch_geo import ADM2_FILE, PEAT_DIR, PEAT_TILES, RIAU_KABUPATEN

EQUAL_AREA_CRS = "EPSG:6933"  # untuk luas irisan poligon

# Ambang saringan sel gambut; ubah hanya lewat kesepakatan tim.
MIN_PEAT_FRACTION_RIAU = 0.05

OUT_ATTR = ROOT / "data" / "processed" / "grid_cells_attr.csv"
OUT_GEOJSON = ROOT / "data" / "processed" / "grid_riau_gambut.geojson"


def cell_polygons(cells: list[dict] | None = None, step: float = STEP) -> gpd.GeoDataFrame:
    """Poligon kotak tiap sel dari koordinat pusatnya (EPSG:4326)."""
    df = pd.DataFrame(cells if cells is not None else grid_cells())
    h = step / 2
    geoms = [box(x - h, y - h, x + h, y + h) for x, y in zip(df.lon_center, df.lat_center)]
    return gpd.GeoDataFrame(df, geometry=geoms, crs="EPSG:4326")


def load_riau_kabupaten(adm2_path: Path = ADM2_FILE, names=RIAU_KABUPATEN) -> gpd.GeoDataFrame:
    """12 kabupaten/kota Riau dari geoBoundaries ADM2; gagal bila ada nama yang hilang atau ganda."""
    adm2 = gpd.read_file(adm2_path)
    kab = adm2[adm2["shapeName"].isin(names)][["shapeName", "geometry"]]
    kab = kab.rename(columns={"shapeName": "kabupaten"})
    counts = kab["kabupaten"].value_counts()
    missing = sorted(set(names) - set(counts.index))
    dup = sorted(counts[counts > 1].index)
    if missing or dup:
        raise ValueError(f"Kabupaten hilang: {missing}; nama ganda: {dup}")
    return kab.to_crs("EPSG:4326").reset_index(drop=True)


def admin_attributes(cells: gpd.GeoDataFrame, kab: gpd.GeoDataFrame) -> pd.DataFrame:
    """riau_fraction, kabupaten dominan, dan kabupaten_fraction per sel (luas di CRS sama-luas)."""
    c = cells[["grid_id", "geometry"]].to_crs(EQUAL_AREA_CRS)
    k = kab.to_crs(EQUAL_AREA_CRS)
    cell_area = c.set_index("grid_id").area
    inter = gpd.overlay(c, k, how="intersection", keep_geom_type=True)
    inter["frac"] = inter.area.values / cell_area.loc[inter["grid_id"]].values
    riau = inter.groupby("grid_id")["frac"].sum()
    top = inter.sort_values(["grid_id", "frac"], ascending=[True, False]).drop_duplicates("grid_id")
    out = pd.DataFrame({"grid_id": c["grid_id"]})
    out["riau_fraction"] = out["grid_id"].map(riau).fillna(0.0).clip(upper=1.0)
    out["kabupaten"] = out["grid_id"].map(top.set_index("grid_id")["kabupaten"])
    out["kabupaten_fraction"] = out["grid_id"].map(top.set_index("grid_id")["frac"]).fillna(0.0)
    return out


def peat_attributes(cells: gpd.GeoDataFrame, raster_paths: list[Path], riau_geom=None) -> pd.DataFrame:
    """peat_fraction dan peat_fraction_riau per sel dari raster gambut 0/1 (EPSG:4326).

    Tiap sel dibaca dari tile yang memuatnya utuh (batas tile kelipatan 10 derajat = kelipatan STEP).
    Porsi = rata-rata piksel; variasi luas piksel di dalam satu sel 0,25 derajat diabaikan (< 0,01%).
    Sel yang tidak tercakup tile mana pun menjadi NaN (bukan 0).
    """
    srcs = [rasterio.open(p) for p in raster_paths]
    try:
        rows = []
        for gid, geom in zip(cells["grid_id"], cells.geometry):
            minx, miny, maxx, maxy = geom.bounds
            src = next((s for s in srcs if s.bounds.left <= minx + 1e-9 and s.bounds.right >= maxx - 1e-9
                        and s.bounds.bottom <= miny + 1e-9 and s.bounds.top >= maxy - 1e-9), None)
            if src is None:
                rows.append((gid, np.nan, np.nan))
                continue
            win = from_bounds(minx, miny, maxx, maxy, src.transform).round_offsets().round_lengths()
            peat = src.read(1, window=win) == 1
            pf = float(peat.mean())
            pfr = np.nan
            if riau_geom is not None:
                inside = ~geometry_mask([riau_geom], out_shape=peat.shape,
                                        transform=src.window_transform(win))
                pfr = float((peat & inside).mean())
            rows.append((gid, pf, pfr))
    finally:
        for s in srcs:
            s.close()
    return pd.DataFrame(rows, columns=["grid_id", "peat_fraction", "peat_fraction_riau"])


def build_grid_table(adm2_path: Path = ADM2_FILE, peat_dir: Path = PEAT_DIR,
                     cells: list[dict] | None = None,
                     min_peat_fraction_riau: float = MIN_PEAT_FRACTION_RIAU) -> gpd.GeoDataFrame:
    """Semua sel kotak Riau dengan atribut admin dan gambut, plus kolom is_selected."""
    g = cell_polygons(cells)
    kab = load_riau_kabupaten(adm2_path)
    riau_geom = kab.union_all()
    adm = admin_attributes(g, kab)
    peat = peat_attributes(g, [peat_dir / f"{t}.tif" for t in PEAT_TILES], riau_geom)
    g = g.merge(adm, on="grid_id").merge(peat, on="grid_id")
    # NaN (sel tanpa tile gambut) tidak pernah terpilih: NaN >= x bernilai False.
    g["is_selected"] = g["peat_fraction_riau"] >= min_peat_fraction_riau
    return g


def run() -> gpd.GeoDataFrame:
    g = build_grid_table()
    OUT_ATTR.parent.mkdir(parents=True, exist_ok=True)
    g.drop(columns="geometry").to_csv(OUT_ATTR, index=False, float_format="%.6f")
    sel = g[g["is_selected"]].drop(columns="is_selected")
    sel.to_file(OUT_GEOJSON, driver="GeoJSON")
    print(f"Selesai Y2: {len(sel)} sel terpilih dari {len(g)} -> {OUT_GEOJSON}")
    return g


if __name__ == "__main__":
    run()
