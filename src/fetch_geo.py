"""Ambil dan periksa data geospasial Y1: batas kabupaten/kota Riau dan peta gambut.

OUTPUT:
  data/raw/admin/geoBoundaries-IDN-ADM2_simplified.geojson  (+ meta_IDN_ADM2.json)
  data/raw/peat/10N_100E.tif, data/raw/peat/00N_100E.tif

Sumber (rincian, lisensi, dan tanggal ambil ada di dataset/sumber_geospasial.md):
  - Batas kabupaten/kota: geoBoundaries gbOpen IDN ADM2 (BPS, WFP, OCHA ROAP; CC BY 3.0 IGO).
    Batas Provinsi Riau = gabungan 12 kabupaten/kota di RIAU_KABUPATEN (satu sumber, satu lisensi).
  - Gambut: GFW "Global peatland extent" gfw_peatlands v20230315 (CC BY 4.0), raster 0,00025 derajat,
    nilai 1 = gambut, 0 = bukan gambut / tidak ada data. Riau butuh dua tile 10x10 derajat.

Unduhan tile gambut dari GFW Data API butuh API key. Tanpa GFW_API_KEY di environment, skrip ini
hanya memeriksa tile yang sudah diunduh manual lewat portal (lihat PEAT_PORTAL).

Pemakaian:
    python -m src.fetch_geo            # unduh batas wilayah bila belum ada, periksa tile gambut
"""
import hashlib
import json
import os
from pathlib import Path

import requests

from .config import ROOT

ADMIN_DIR = ROOT / "data" / "raw" / "admin"
PEAT_DIR = ROOT / "data" / "raw" / "peat"

# Versi geoBoundaries dikunci ke commit rilis yang dipakai (build 12 Des 2023).
GB_COMMIT = "9469f09"
ADM2_URL = (
    f"https://github.com/wmgeolab/geoBoundaries/raw/{GB_COMMIT}/releaseData/gbOpen/IDN/ADM2/"
    "geoBoundaries-IDN-ADM2_simplified.geojson"
)
ADM2_META_URL = "https://www.geoboundaries.org/api/current/gbOpen/IDN/ADM2/"
ADM2_FILE = ADMIN_DIR / "geoBoundaries-IDN-ADM2_simplified.geojson"

# 12 kabupaten/kota Provinsi Riau, sesuai kolom shapeName geoBoundaries ADM2 (unik se-Indonesia).
RIAU_KABUPATEN = (
    "Bengkalis", "Indragiri Hilir", "Indragiri Hulu", "Kampar", "Kepulauan Meranti",
    "Kota Dumai", "Kota Pekanbaru", "Kuantan Singingi", "Pelalawan", "Rokan Hilir",
    "Rokan Hulu", "Siak",
)

PEAT_VERSION = "v20230315"
PEAT_TILES = ("10N_100E", "00N_100E")  # nama tile = sudut kiri atas; tiap tile 10x10 derajat
PEAT_PORTAL = "https://data.globalforestwatch.org/datasets/aed14a0e0a8d40c69a73321275caf3e8"
PEAT_API = (
    "https://data-api.globalforestwatch.org/dataset/gfw_peatlands/{version}/download/geotiff"
    "?grid=10/40000&tile_id={tile}&pixel_meaning=is"
)


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _download(url: str, dest: Path, headers: dict | None = None) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    with requests.get(url, headers=headers, stream=True, timeout=300) as r:
        r.raise_for_status()
        with open(tmp, "wb") as f:
            for chunk in r.iter_content(1 << 20):
                f.write(chunk)
    tmp.replace(dest)


def fetch_admin(force: bool = False) -> Path:
    """Unduh batas kabupaten/kota (ADM2) dan metadatanya bila belum ada."""
    if force or not ADM2_FILE.exists():
        _download(ADM2_URL, ADM2_FILE)
    meta_path = ADMIN_DIR / "meta_IDN_ADM2.json"
    if force or not meta_path.exists():
        meta = requests.get(ADM2_META_URL, timeout=60).json()
        meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return ADM2_FILE


def fetch_peat(force: bool = False) -> list[Path]:
    """Unduh tile gambut bila GFW_API_KEY tersedia; selain itu hanya cek tile yang sudah ada."""
    key = os.environ.get("GFW_API_KEY")
    paths = []
    for tile in PEAT_TILES:
        dest = PEAT_DIR / f"{tile}.tif"
        if (force or not dest.exists()) and key:
            _download(PEAT_API.format(version=PEAT_VERSION, tile=tile), dest,
                      headers={"x-api-key": key})
        if not dest.exists():
            raise FileNotFoundError(
                f"{dest} belum ada. Unduh tile {tile} lewat {PEAT_PORTAL} "
                f"(klik kotak tile, buka download_url) atau set GFW_API_KEY."
            )
        paths.append(dest)
    return paths


def check_peat_tile(path: Path) -> dict:
    """Pastikan tile gambut berupa raster EPSG:4326, 0,00025 derajat, nilai hanya 0/1."""
    import numpy as np
    import rasterio

    with rasterio.open(path) as src:
        info = {
            "file": path.name,
            "crs": str(src.crs),
            "bounds": tuple(round(b, 6) for b in src.bounds),
            "res": tuple(round(r, 8) for r in src.res),
            "dtype": src.dtypes[0],
        }
        if info["crs"] != "EPSG:4326" or info["res"] != (0.00025, 0.00025):
            raise ValueError(f"{path.name}: CRS/resolusi tidak sesuai: {info}")
        # Cek nilai pada sampel baris (seluruh tile 40000x40000 terlalu besar untuk dibaca sekaligus).
        rows = src.read(1, window=((0, src.height), (0, 1)))
        vals = set(np.unique(rows).tolist())
        if not vals <= {0, 1}:
            raise ValueError(f"{path.name}: nilai di luar 0/1: {sorted(vals)}")
    info["sha256"] = sha256(path)
    return info


def run() -> None:
    adm2 = fetch_admin()
    print(f"ADM2: {adm2} (sha256 {sha256(adm2)[:16]}...)")
    for p in fetch_peat():
        print("Gambut:", check_peat_tile(p))


if __name__ == "__main__":
    run()
