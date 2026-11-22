"""Tes src/peta.py dengan grid dan risk_scores contoh kecil — uji kode, bukan data.

Skor di sini dibuat tangan; angka dan gambarnya tidak boleh dipakai sebagai hasil.
"""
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
from src.peta import (baca_risk_scores, hotspot_per_sel, peta_gambut, peta_grid, peta_hotspot,
                      peta_prioritas, simpan, tabel_prioritas, tambah_peringkat)

SEL = [
    {"grid_id": "riau_05_04", "lat_center": 0.125, "lon_center": 101.125},
    {"grid_id": "riau_05_05", "lat_center": 0.125, "lon_center": 101.375},
    {"grid_id": "riau_06_04", "lat_center": 0.375, "lon_center": 101.125},
    {"grid_id": "riau_06_05", "lat_center": 0.375, "lon_center": 101.375},
]


def _grid():
    g = cell_polygons(SEL)
    g["kabupaten"] = ["KAB_UJI_A", "KAB_UJI_A", "KAB_UJI_B", "KAB_UJI_B"]
    g["peat_fraction_riau"] = [0.9, 0.1, 0.5, 0.0]
    g["is_selected"] = [True, True, True, False]
    return g


def _risk(**extra):
    rows = []
    for d, skor in (("2024-09-01", [0.9, 0.2, 0.5, 0.7]), ("2024-09-02", [0.1, 0.8, 0.8, 0.3])):
        for s, v in zip(SEL, skor):
            rows.append({"grid_id": s["grid_id"], "date": d, "risk_score": v, "split": "val"})
    df = pd.DataFrame(rows)
    for k, v in extra.items():
        df[k] = v
    return df


def _teks_gambar(fig: Figure) -> str:
    return " ".join(t.get_text() for t in fig.findobj(matplotlib.text.Text))


# ------------------------------------------------------------ baca_risk_scores

def test_baca_risk_scores_terima_nama_skor_risiko_uji_kode_bukan_data():
    df = baca_risk_scores(_risk().rename(columns={"risk_score": "skor_risiko"}))
    assert "risk_score" in df.columns and len(df) == 8


@pytest.mark.parametrize("rusak, pesan", [
    (lambda d: d.drop(columns="risk_score"), "kolom wajib"),
    (lambda d: pd.concat([d, d.iloc[[0]]]), "duplikat"),
    (lambda d: d.assign(risk_score=d.risk_score.astype(object).where(d.index != 0, "tinggi")), "bukan angka"),
])
def test_baca_risk_scores_menolak_input_rusak_uji_kode_bukan_data(rusak, pesan):
    with pytest.raises(ValueError, match=pesan):
        baca_risk_scores(rusak(_risk()))


def test_baca_risk_scores_dari_csv_uji_kode_bukan_data(tmp_path):
    p = tmp_path / "risk_scores.csv"
    _risk().to_csv(p, index=False)
    assert len(baca_risk_scores(p)) == 8


# ------------------------------------------------------------ peringkat

def test_peringkat_per_tanggal_1_untuk_skor_tertinggi_dan_seri_sama_uji_kode_bukan_data():
    r = tambah_peringkat(baca_risk_scores(_risk())).set_index(["date", "grid_id"])["peringkat"]
    assert r[("2024-09-01", "riau_05_04")] == 1
    assert r[("2024-09-01", "riau_05_05")] == 4
    # 2024-09-02: dua sel seri di 0.8 -> sama-sama peringkat 1, berikutnya 3.
    assert r[("2024-09-02", "riau_05_05")] == 1 and r[("2024-09-02", "riau_06_04")] == 1
    assert r[("2024-09-02", "riau_06_05")] == 3


def test_peringkat_dari_deftrian_dipakai_apa_adanya_uji_kode_bukan_data():
    r = tambah_peringkat(baca_risk_scores(_risk(peringkat=7)))
    assert (r["peringkat"] == 7).all()


def test_tabel_prioritas_urut_dan_hanya_sel_grid_uji_kode_bukan_data():
    t = tabel_prioritas(_risk(), _grid().iloc[:3], tanggal="2024-09-01", top_n=2)
    assert list(t["grid_id"]) == ["riau_05_04", "riau_06_04"]   # riau_06_05 (peringkat 2) bukan sel grid
    assert "risk_score" not in t.columns


# ------------------------------------------------------------ peta

def test_peta_prioritas_tanpa_persen_dan_tanpa_nilai_skor_uji_kode_bukan_data(tmp_path):
    fig = peta_prioritas(_risk(), _grid(), tanggal="2024-09-01")
    assert isinstance(fig, Figure)
    teks = _teks_gambar(fig)
    assert "%" not in teks
    assert "0.9" not in teks and "0.7" not in teks          # nilai skor tidak ditulis di peta
    assert "peringkat" in teks
    assert simpan(fig, tmp_path / "p.png").stat().st_size > 0


def test_peta_prioritas_pakai_kategori_bila_ada_uji_kode_bukan_data():
    kategori = ["Tinggi", "Rendah", "Sedang", "Sedang"] * 2
    fig = peta_prioritas(_risk(kategori=kategori), _grid(), tanggal="2024-09-01")
    teks = _teks_gambar(fig)
    assert "Tinggi" in teks and "Sedang" in teks and "%" not in teks


def test_peta_prioritas_gagal_bila_tanggal_tidak_ada_uji_kode_bukan_data():
    with pytest.raises(ValueError, match="Tidak ada skor"):
        peta_prioritas(_risk(), _grid(), tanggal="2030-01-01")


def test_peta_prioritas_tanggal_bawaan_adalah_tanggal_terakhir_uji_kode_bukan_data():
    fig = peta_prioritas(_risk(), _grid())
    assert "2024-09-02" in _teks_gambar(fig)


def test_hotspot_per_sel_tidak_menganggap_nan_sebagai_0_uji_kode_bukan_data():
    panel = pd.DataFrame({
        "grid_id": ["riau_05_04"] * 4 + ["riau_05_05"] * 4,
        "date": ["2024-01-01", "2024-01-02", "2024-01-03", "2024-01-04"] * 2,
        "hotspot_count": [2, np.nan, 0, 1, 0, 0, np.nan, 0],
    })
    h = hotspot_per_sel(panel).set_index("grid_id")
    assert h.loc["riau_05_04", "total_deteksi"] == 3
    assert h.loc["riau_05_04", "hari_hotspot"] == 2
    assert h.loc["riau_05_04", "hari_nan"] == 1
    h2 = hotspot_per_sel(panel, mulai="2024-01-02", akhir="2024-01-03").set_index("grid_id")
    assert h2.loc["riau_05_04", "total_deteksi"] == 0 and h2.loc["riau_05_04", "hari_nan"] == 1


def test_peta_grid_gambut_hotspot_menghasilkan_figure_uji_kode_bukan_data():
    g = _grid()
    panel = pd.DataFrame({"grid_id": [s["grid_id"] for s in SEL], "date": ["2024-01-01"] * 4,
                          "hotspot_count": [3, 0, 1, np.nan]})
    for fig in (peta_grid(g), peta_gambut(g), peta_hotspot(panel, g[g.is_selected])):
        assert isinstance(fig, Figure)
