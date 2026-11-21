"""Tes src/build_grid.py dengan raster dan poligon sintetis — uji kode, bukan data."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import geopandas as gpd
import numpy as np
import pytest
import rasterio
from rasterio.transform import from_origin
from shapely.geometry import box

from src.build_grid import (admin_attributes, build_grid_table, cell_polygons,
                            load_riau_kabupaten, peat_attributes)
from src.fetch_geo import RIAU_KABUPATEN

RES = 0.05  # 5 x 5 piksel per sel 0,25 derajat

# Tiga sel uji di baris lintang 0..0.25: A (100.00-100.25), B (100.25-100.50), C (100.50-100.75).
CELLS = [
    {"grid_id": "uji_A", "lat_center": 0.125, "lon_center": 100.125},
    {"grid_id": "uji_B", "lat_center": 0.125, "lon_center": 100.375},
    {"grid_id": "uji_C", "lat_center": 0.125, "lon_center": 100.625},
]


def _write_tile(path, west, north, arr):
    with rasterio.open(path, "w", driver="GTiff", height=arr.shape[0], width=arr.shape[1], count=1,
                       dtype="uint8", crs="EPSG:4326", transform=from_origin(west, north, RES, RES),
                       nodata=0) as dst:
        dst.write(arr.astype("uint8"), 1)


def _peat_tile(tmp_path):
    """Tile 10N_100E uji: lon 100.0-100.5, lat 0.0-0.25 (sel A dan B; sel C di luar tile)."""
    arr = np.zeros((5, 10), dtype="uint8")
    arr[:, 0:2] = 1          # sel A: 2 kolom kiri dari 5 = 40% gambut
    arr[0, 5] = 1            # sel B: 1 piksel dari 25 = 4% gambut
    p = tmp_path / "10N_100E.tif"
    _write_tile(p, 100.0, 0.25, arr)
    return p


def _admin(tmp_path, names=RIAU_KABUPATEN):
    """Kabupaten uji: nama pertama menutupi separuh kiri sel A; sisanya kotak kecil jauh dari sel uji."""
    geoms = [box(100.0, 0.0, 100.125, 0.25)]
    geoms += [box(110 + i, 5, 110.1 + i, 5.1) for i in range(len(names) - 1)]
    g = gpd.GeoDataFrame({"shapeName": list(names)}, geometry=geoms, crs="EPSG:4326")
    p = tmp_path / "adm2.geojson"
    g.to_file(p, driver="GeoJSON")
    return p


def test_peat_fraction_per_sel_dan_nan_di_luar_tile_uji_kode_bukan_data(tmp_path):
    cells = cell_polygons(CELLS)
    riau = box(100.0, 0.0, 100.125, 0.25)  # separuh kiri sel A
    out = peat_attributes(cells, [_peat_tile(tmp_path)], riau).set_index("grid_id")
    assert out.loc["uji_A", "peat_fraction"] == pytest.approx(0.40)
    # Gambut sel A ada di 2 kolom paling kiri, semuanya di dalam separuh kiri sel.
    assert out.loc["uji_A", "peat_fraction_riau"] == pytest.approx(0.40)
    assert out.loc["uji_B", "peat_fraction"] == pytest.approx(0.04)
    assert out.loc["uji_B", "peat_fraction_riau"] == pytest.approx(0.0)
    # Sel C tidak tercakup tile: NaN, bukan 0.
    assert np.isnan(out.loc["uji_C", "peat_fraction"])
    assert np.isnan(out.loc["uji_C", "peat_fraction_riau"])


def test_admin_riau_fraction_dan_kabupaten_dominan_uji_kode_bukan_data():
    cells = cell_polygons(CELLS)
    kab = gpd.GeoDataFrame(
        {"kabupaten": ["KAB_X", "KAB_Y"]},
        geometry=[box(100.0, 0.0, 100.05, 0.25), box(100.05, 0.0, 100.25, 0.25)],
        crs="EPSG:4326",
    )
    out = admin_attributes(cells, kab).set_index("grid_id")
    assert out.loc["uji_A", "riau_fraction"] == pytest.approx(1.0, abs=1e-6)
    assert out.loc["uji_A", "kabupaten"] == "KAB_Y"          # 80% sel, lebih luas dari KAB_X (20%)
    assert out.loc["uji_A", "kabupaten_fraction"] == pytest.approx(0.8, abs=1e-6)
    assert out.loc["uji_B", "riau_fraction"] == 0.0
    assert out.loc["uji_B", "kabupaten"] is None or np.isnan(out.loc["uji_B", "kabupaten"])


def test_load_kabupaten_gagal_bila_nama_hilang_uji_kode_bukan_data(tmp_path):
    p = _admin(tmp_path, names=RIAU_KABUPATEN[:-1])
    with pytest.raises(ValueError, match="hilang"):
        load_riau_kabupaten(p)


def test_build_grid_table_menyaring_dengan_ambang_uji_kode_bukan_data(tmp_path):
    _peat_tile(tmp_path)
    _write_tile(tmp_path / "00N_100E.tif", 100.0, 0.0, np.zeros((5, 10)))  # tile selatan, tanpa gambut
    adm = _admin(tmp_path)
    g = build_grid_table(adm2_path=adm, peat_dir=tmp_path, cells=CELLS,
                         min_peat_fraction_riau=0.05).set_index("grid_id")
    assert g.loc["uji_A", "riau_fraction"] == pytest.approx(0.5, abs=1e-6)
    assert g.loc["uji_A", "kabupaten"] == RIAU_KABUPATEN[0]
    assert bool(g.loc["uji_A", "is_selected"]) is True       # 40% gambut di dalam Riau
    assert bool(g.loc["uji_B", "is_selected"]) is False      # gambutnya di luar Riau
    assert bool(g.loc["uji_C", "is_selected"]) is False      # NaN tidak pernah terpilih
