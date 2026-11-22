"""Batas kabupaten/kota Riau versi ringan untuk folder dataset/ (D10).

Sumber: geoBoundaries gbOpen IDN ADM2 (BPS, WFP, OCHA ROAP; CC BY 3.0 IGO), berkas yang sama dengan yang
dipakai src/build_grid.py (versi dan SHA-256 tercatat di dataset/sumber_geospasial.md). Hanya 12
kabupaten/kota Riau; geometri disederhanakan dengan simplify(preserve_topology=True), tolerance 0,003 derajat
(sekitar 330 m, jauh di bawah ukuran sel 0,25 derajat); koordinat dibulatkan ke 5 desimal. Nama kabupaten
dipertahankan di kolom `kabupaten`.

Berkas ini hanya untuk menggambar garis batas di peta notebook. Bukan untuk menghitung luas atau analisis
tingkat desa.

Pemakaian:  python -m src.batas_ringan
"""
from pathlib import Path

import geopandas as gpd

from .build_grid import load_riau_kabupaten
from .config import ROOT
from .fetch_geo import ADM2_FILE, RIAU_KABUPATEN

TOLERANCE_DEG = 0.003
COORDINATE_PRECISION = 5
MAX_BYTES = 2_000_000
OUT_PATH = ROOT / "dataset" / "batas_kabupaten_riau.geojson"


def buat_batas_ringan(adm2_path: Path = ADM2_FILE, out_path: Path = OUT_PATH,
                      tolerance: float = TOLERANCE_DEG) -> gpd.GeoDataFrame:
    """Tulis GeoJSON 12 kabupaten/kota Riau yang disederhanakan; gagal bila nama hilang, geometri tidak valid, atau > 2 MB."""
    kab = load_riau_kabupaten(adm2_path)                       # gagal bila ada nama yang hilang atau ganda
    kab = kab.assign(geometry=kab.geometry.simplify(tolerance, preserve_topology=True))
    if kab.geometry.is_empty.any() or not kab.is_valid.all():
        raise ValueError("Penyederhanaan menghasilkan geometri kosong atau tidak valid; kecilkan tolerance.")
    if sorted(kab["kabupaten"]) != sorted(RIAU_KABUPATEN):
        raise ValueError("Nama kabupaten berubah setelah penyederhanaan.")

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    kab[["kabupaten", "geometry"]].to_file(out_path, driver="GeoJSON", COORDINATE_PRECISION=COORDINATE_PRECISION)
    ukuran = out_path.stat().st_size
    if ukuran >= MAX_BYTES:
        raise ValueError(f"{out_path.name} berukuran {ukuran} byte (>= {MAX_BYTES}); naikkan tolerance.")
    return kab


if __name__ == "__main__":
    hasil = buat_batas_ringan()
    print(f"{len(hasil)} kabupaten -> {OUT_PATH} ({OUT_PATH.stat().st_size / 1024:.1f} KB)")
