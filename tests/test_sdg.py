"""Tes src/sdg.py (overlay indikatif SDG, Y6) dengan data contoh kecil — uji kode, bukan data."""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib

matplotlib.use("Agg")

import numpy as np
import pandas as pd
import pytest
from matplotlib.figure import Figure

from src.build_grid import cell_polygons
from src.sdg import (cek_tanpa_klaim, kelompok_overlay, peta_overlay_sdg, ringkasan_kabupaten,
                     ringkasan_tahunan, tabel_kaitan_sdg)

ROOT = Path(__file__).resolve().parents[1]
SEL = [
    {"grid_id": "riau_05_04", "lat_center": 0.125, "lon_center": 101.125},
    {"grid_id": "riau_05_05", "lat_center": 0.125, "lon_center": 101.375},
    {"grid_id": "riau_06_04", "lat_center": 0.375, "lon_center": 101.125},
]


def _grid():
    g = cell_polygons(SEL)
    g["kabupaten"] = ["KAB_UJI_A", "KAB_UJI_A", "KAB_UJI_B"]
    g["peat_fraction_riau"] = [0.9, 0.1, 0.6]
    return g


def _panel():
    rows = []
    for d in ("2023-08-01", "2023-08-02", "2024-08-01", "2024-08-02"):
        for gid, hs, rain in (("riau_05_04", 2, 0.0), ("riau_05_05", 0, 5.0), ("riau_06_04", 1, 1.0)):
            rows.append({"grid_id": gid, "date": d, "hotspot_count": hs, "rain_mm": rain})
    p = pd.DataFrame(rows)
    p.loc[(p.grid_id == "riau_06_04") & (p.date == "2024-08-02"), "hotspot_count"] = np.nan  # outage
    p.loc[(p.grid_id == "riau_05_05") & (p.date == "2024-08-01"), "rain_mm"] = np.nan
    return p


@pytest.mark.parametrize("teks", [
    "Kerugian diperkirakan Rp 2,5 triliun",
    "sekitar 3 juta rupiah per hektar",
    "melepas 1.200 ton CO2",
    "emisi PM2.5 mencapai 150 µg",
    "lahan terbakar 5.000 ha",
    "menyebabkan 120 kasus ISPA",
    "korban: 3",
])
def test_cek_tanpa_klaim_menangkap_klaim_angka_uji_kode_bukan_data(teks):
    assert cek_tanpa_klaim(teks)


@pytest.mark.parametrize("teks", [
    "Tidak diklaim: emisi CO2, kerugian rupiah, luas terbakar, atau korban.",
    "SDG 13 target 13.1; 109 sel; 2019 s.d. 2025",
    "hari-sel ber-hotspot 3813 pada tahun 2019",
])
def test_cek_tanpa_klaim_tidak_salah_tangkap_uji_kode_bukan_data(teks):
    assert cek_tanpa_klaim(teks) == []


def test_tabel_kaitan_sdg_lengkap_dan_tanpa_klaim_uji_kode_bukan_data():
    t = tabel_kaitan_sdg()
    assert [s.split()[1] for s in t["sdg"]] == ["3", "8", "13", "15"]
    assert t["tidak diklaim"].str.len().gt(0).all()
    assert cek_tanpa_klaim(t.to_string()) == []


def test_ringkasan_kabupaten_tidak_menghitung_nan_uji_kode_bukan_data():
    r = ringkasan_kabupaten(_panel(), _grid()).set_index("kabupaten")
    assert r.loc["KAB_UJI_A", "sel"] == 2
    assert r.loc["KAB_UJI_A", "hari_sel_hotspot"] == 4         # riau_05_04 tiap hari, riau_05_05 tidak pernah
    assert r.loc["KAB_UJI_B", "hari_sel_hotspot"] == 3         # 1 hari NaN tidak dihitung
    assert r["pangsa_hari_sel_hotspot"].sum() == pytest.approx(1.0)


def test_ringkasan_tahunan_hujan_tahun_tidak_lengkap_tidak_dihitung_uji_kode_bukan_data():
    r = ringkasan_tahunan(_panel()).set_index("tahun")
    assert r.loc["2023", "hari_sel_nan"] == 0 and r.loc["2024", "hari_sel_nan"] == 1
    assert r.loc["2023", "rata_hujan_tahunan_mm"] == pytest.approx((0 + 10 + 2) / 3)
    # 2024: riau_05_05 punya hujan NaN -> tidak ikut rata-rata (bukan dianggap 0)
    assert r.loc["2024", "rata_hujan_tahunan_mm"] == pytest.approx((0 + 2) / 2)


def test_kelompok_overlay_dan_peta_uji_kode_bukan_data():
    k = kelompok_overlay(_grid(), _panel(), batas_gambut=0.5, batas_hotspot=3).set_index("grid_id")
    assert k.loc["riau_05_04", "kelompok"] == "gambut tinggi, hotspot sering"
    assert k.loc["riau_05_05", "kelompok"] == "gambut rendah, hotspot jarang"
    assert k.loc["riau_06_04", "kelompok"] == "gambut tinggi, hotspot sering"
    fig = peta_overlay_sdg(_grid(), _panel())
    assert isinstance(fig, Figure)
    teks = " ".join(t.get_text() for t in fig.findobj(matplotlib.text.Text))
    assert "Indikatif" in teks and cek_tanpa_klaim(teks) == []


def test_notebook_bagian_y6_tanpa_klaim_uji_kode_bukan_data():
    nb = ROOT / "notebooks" / "bagian_y6_sdg.ipynb"
    if not nb.exists():
        pytest.skip("notebook bagian Y6 belum dibuat")
    cells = json.loads(nb.read_text(encoding="utf-8"))["cells"]
    teks = "\n".join("".join(c["source"]) for c in cells if c["cell_type"] == "markdown")
    assert cek_tanpa_klaim(teks) == []
