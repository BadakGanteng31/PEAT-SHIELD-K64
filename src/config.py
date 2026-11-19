"""Definisi grid dan periode PEAT-SHIELD K64.

Grid = kotak Riau penuh (BUKAN bbox demo 101-102E / 0-1N dari repo lama), 0,25 derajat.
Asal nilai (repo lama C:\\New folder\\PEAT-SHIELD, hanya dibaca):
  - origin/geo-yosafat, src/build_grid.py (Y2): GRID_WEST/SOUTH/EAST/NORTH, STEP, rumus
    grid_id = "riau_{iy:02d}_{ix:02d}" dan grid_id_for (EPS 1e-9 pada floor).
  - origin/data-nizham, commit 68f32a1 ("use riau grid_id_for in fetch_firms"): fetch_firms
    memakai grid_id_for versi Riau ini.
Asal kotak dibulatkan ke kelipatan 0,25 di luar bbox Riau (100.02..103.81 E, -1.12..2.92 N).

Kotak ini hanya kerangka grid. Penyaringan ke sel yang menyentuh Riau / mengandung gambut
(peat_fraction > 0) adalah tugas Yosafat, bukan di sini.
"""
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

# Periode data
START = "2019-01-01"
END = "2025-12-31"

# Kotak grid Riau (derajat): barat, selatan, timur, utara.
WEST, SOUTH, EAST, NORTH = 100.0, -1.25, 104.0, 3.0
STEP = 0.25  # derajat; bukan resolusi meter yang konstan
EPS = 1e-9   # toleransi float agar titik tepat di garis grid masuk ke sel atas/kanan

NY = round((NORTH - SOUTH) / STEP)  # 17 baris
NX = round((EAST - WEST) / STEP)    # 16 kolom

# Filter confidence VIIRS: hanya nominal (n) dan high (h); low (l) dibuang.
CONFIDENCE_KEEP = ("n", "h")


def grid_id_for(lat, lon):
    """grid_id "riau_{iy:02d}_{ix:02d}" untuk titik (lat, lon), atau None bila di luar kotak.

    iy = floor((lat - SOUTH) / STEP + EPS), ix = floor((lon - WEST) / STEP + EPS).
    Batas bawah/kiri masuk ke sel. Rumus sama dengan build_grid.grid_id_for di repo lama;
    bedanya hanya titik di luar kotak mengembalikan None (repo lama mengembalikan ID di luar grid).
    """
    iy = math.floor((lat - SOUTH) / STEP + EPS)
    ix = math.floor((lon - WEST) / STEP + EPS)
    if not (0 <= iy < NY and 0 <= ix < NX):
        return None
    return f"riau_{iy:02d}_{ix:02d}"


def grid_cells():
    """Semua sel di dalam kotak: grid_id dan koordinat pusat (dibulatkan 6 desimal, seperti make_cells)."""
    return [
        {"grid_id": f"riau_{iy:02d}_{ix:02d}",
         "lat_center": round(SOUTH + iy * STEP + STEP / 2, 6),
         "lon_center": round(WEST + ix * STEP + STEP / 2, 6)}
        for iy in range(NY) for ix in range(NX)
    ]
