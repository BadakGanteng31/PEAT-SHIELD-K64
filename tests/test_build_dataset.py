"""Tes src/build_dataset.py (panel Y3) dengan data sintetis kecil — uji kode, bukan data."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
import pytest

from src.build_dataset import build_panel, detect_outage_days, validate_panel
from src.features import add_target

FIXTURE = Path(__file__).resolve().parent / "fixtures" / "panel_mini.csv"
START, END = "2020-01-01", "2020-01-05"
DATES = pd.date_range(START, END).strftime("%Y-%m-%d")


def _grid():
    return pd.DataFrame({
        "grid_id": ["riau_05_04", "riau_05_05"],
        "lat_center": [0.125, 0.125], "lon_center": [101.125, 101.375],
        "kabupaten": ["KAB_UJI", "KAB_UJI"], "peat_fraction": [0.5, 0.2],
    })


def _firms(grid_ids=("riau_05_04", "riau_05_05", "riau_09_09")):
    rows = [{"grid_id": g, "date": d, "hotspot_count": 0} for g in grid_ids for d in DATES]
    f = pd.DataFrame(rows)
    f.loc[(f.grid_id == "riau_05_04") & (f.date == "2020-01-03"), "hotspot_count"] = 2
    return f


def _weather(grid_ids=("riau_05_04", "riau_05_05", "riau_09_09")):
    rows = []
    for g in grid_ids:
        for d in DATES:
            rows.append({"grid_id": g, "date": d, "tmax_c": 31.0, "rain_mm": 1.5, "humidity_pct": 80.0,
                         "wind_kmh": 5.0, "soil_moisture_0_7": 0.4, "soil_moisture_7_28": 0.41})
    w = pd.DataFrame(rows)
    w.loc[(w.grid_id == "riau_05_04") & (w.date == "2020-01-02"), "rain_mm"] = np.nan
    w.loc[w.grid_id == "riau_05_05", ["soil_moisture_0_7", "soil_moisture_7_28"]] = 0.0  # sel "laut"
    return w


# ------------------------------------------------------------ validate_panel

def test_validate_panel_menerima_fixture_kontrak_uji_kode_bukan_data():
    validate_panel(pd.read_csv(FIXTURE))


def test_validate_panel_menolak_kolom_hilang_uji_kode_bukan_data():
    p = pd.read_csv(FIXTURE).drop(columns="rain_mm")
    with pytest.raises(ValueError, match="rain_mm"):
        validate_panel(p)


@pytest.mark.parametrize("rusak, pesan", [
    (lambda p: pd.concat([p, p.iloc[[0]]]), "duplikat"),
    (lambda p: p.drop(index=5), "celah tanggal"),
    (lambda p: p.assign(hotspot_count=p.hotspot_count.where(p.index != 3, -1)), "negatif"),
    (lambda p: p.assign(hotspot_count=p.hotspot_count.where(p.index != 3, 1.5)), "pecahan"),
    (lambda p: p.assign(date=p.date.where(p.index != 0, "01/09/2023")), "YYYY-MM-DD"),
    (lambda p: p.assign(grid_id=p.grid_id.where(p.index != 0, "grid_1")), "grid_id salah format"),
])
def test_validate_panel_menolak_panel_rusak_uji_kode_bukan_data(rusak, pesan):
    with pytest.raises(ValueError, match=pesan):
        validate_panel(rusak(pd.read_csv(FIXTURE)))


def test_validate_panel_cek_rentang_start_end_uji_kode_bukan_data():
    p = pd.read_csv(FIXTURE)
    with pytest.raises(ValueError, match="tidak mulai"):
        validate_panel(p, start="2019-01-01")


# ------------------------------------------------------------ build_panel

def test_build_panel_hanya_grid_terpilih_dan_tanpa_fillna0_uji_kode_bukan_data():
    panel, _ = build_panel(_grid(), _firms(), _weather(), start=START, end=END, soil_zero_to_nan=False)
    validate_panel(panel, start=START, end=END)
    assert set(panel.grid_id) == {"riau_05_04", "riau_05_05"}       # riau_09_09 tidak terpilih
    assert len(panel) == 2 * len(DATES)
    r = panel.set_index(["grid_id", "date"])
    assert np.isnan(r.loc[("riau_05_04", "2020-01-02"), "rain_mm"])    # hujan NaN tetap NaN
    assert r.loc[("riau_05_04", "2020-01-03"), "hotspot_count"] == 2
    assert r.loc[("riau_05_04", "2020-01-01"), "hotspot_count"] == 0   # hari tanpa hotspot tetap 0
    assert r.loc[("riau_05_04", "2020-01-01"), "kabupaten"] == "KAB_UJI"


def test_build_panel_baris_sumber_hilang_jadi_nan_bukan_0_uji_kode_bukan_data():
    f = _firms()
    f = f[~((f.grid_id == "riau_05_05") & (f.date == "2020-01-04"))]
    panel, stats = build_panel(_grid(), f, _weather(), start=START, end=END)
    r = panel.set_index(["grid_id", "date"])
    assert pd.isna(r.loc[("riau_05_05", "2020-01-04"), "hotspot_count"])
    assert stats["missing_firms_rows"] == 1


def test_build_panel_soil_moisture_nol_jadi_nan_uji_kode_bukan_data():
    panel, stats = build_panel(_grid(), _firms(), _weather(), start=START, end=END, soil_zero_to_nan=True)
    sea = panel[panel.grid_id == "riau_05_05"]
    assert sea[["soil_moisture_0_7", "soil_moisture_7_28"]].isna().all().all()
    land = panel[panel.grid_id == "riau_05_04"]
    assert land["soil_moisture_0_7"].notna().all()
    assert stats["soil_zero_cells"] == ["riau_05_05"]


def test_build_panel_outage_jadi_nan_dan_label_ikut_nan_uji_kode_bukan_data():
    panel, stats = build_panel(_grid(), _firms(), _weather(), start=START, end=END,
                               outage_dates=["2020-01-02"])
    r = panel.set_index(["grid_id", "date"])
    assert pd.isna(r.loc[("riau_05_05", "2020-01-02"), "hotspot_count"])
    assert r.loc[("riau_05_05", "2020-01-03"), "hotspot_count"] == 0
    assert stats["outage_rows"] == 2
    # Dengan horizon 2: target t=01-01 di riau_05_05 memuat 01-02 (NaN) dan 01-03 (0) -> NaN, bukan 0.
    t = add_target(panel, horizon=2).set_index(["grid_id", "date"])["target_7d"]
    assert np.isnan(t.loc[("riau_05_05", "2020-01-01")])
    # riau_05_04 punya hotspot 01-03, jadi target 01-01 tetap 1 walau 01-02 NaN.
    assert t.loc[("riau_05_04", "2020-01-01")] == 1.0


# ------------------------------------------------------------ outage

def test_detect_outage_days_memetakan_lintasan_malam_ke_tanggal_wib_berikutnya_uji_kode_bukan_data(tmp_path):
    rows = []
    for d in pd.date_range("2019-12-31", "2020-01-05").strftime("%Y-%m-%d"):
        if d not in ("2020-01-02",):                        # lintasan siang 01-02 UTC hilang
            rows.append({"acq_date": d, "acq_time": 630, "daynight": "D"})
        if d not in ("2020-01-02", "2020-01-03"):           # lintasan malam 01-02 & 01-03 UTC hilang
            rows.append({"acq_date": d, "acq_time": 1830, "daynight": "N"})
    pd.DataFrame(rows).to_csv(tmp_path / "raw.csv", index=False)

    allm = detect_outage_days(tmp_path, START, END, mode="any").set_index("date")["status"]
    # Malam UTC 01-02 -> WIB 01-03; malam UTC 01-03 -> WIB 01-04. Siang UTC 01-02 -> WIB 01-02.
    assert allm.to_dict() == {"2020-01-02": "siang hilang", "2020-01-03": "malam hilang",
                              "2020-01-04": "malam hilang"}
    assert detect_outage_days(tmp_path, START, END, mode="total").empty
