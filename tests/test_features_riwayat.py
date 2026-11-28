"""Tes src/features_riwayat.py dengan panel sintetis — uji kode, bukan data."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
import pytest

from src.features import add_features
from src.features_riwayat import HISTORY_FEATURES, add_history_features

DATES = pd.date_range("2020-01-01", "2021-03-31").strftime("%Y-%m-%d")
GRIDS = ["riau_05_05", "riau_05_06", "riau_09_09"]   # dua sel bertetangga + satu sel jauh


def _panel(seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    for g in GRIDS:
        hs = rng.binomial(1, 0.15, len(DATES)) * rng.integers(1, 4, len(DATES))
        for d, h in zip(DATES, hs):
            rows.append({"grid_id": g, "date": d, "hotspot_count": float(h), "rain_mm": 2.0,
                         "soil_moisture_0_7": 0.4, "tmax_c": 31.0, "humidity_pct": 80.0, "wind_kmh": 5.0,
                         "soil_moisture_7_28": 0.4, "lat_center": 0.0, "lon_center": 101.0})
    return pd.DataFrame(rows)


def _feat(panel):
    return add_history_features(add_features(panel)).set_index(["grid_id", "date"])


def test_fitur_hari_t_tidak_berubah_bila_masa_depan_diubah_uji_kode_bukan_data():
    p = _panel()
    cut = "2020-09-15"
    q = p.copy()
    future = q["date"] > cut
    q.loc[future, "hotspot_count"] = 9.0 - q.loc[future, "hotspot_count"]   # ubah semua masa depan
    a, b = _feat(p), _feat(q)
    past = a.index.get_level_values("date") <= cut
    pd.testing.assert_frame_equal(a.loc[past, HISTORY_FEATURES], b.loc[past, HISTORY_FEATURES])


def test_nan_tidak_dianggap_nol_uji_kode_bukan_data():
    p = _panel()
    p.loc[(p.grid_id == "riau_05_05") & p.date.between("2020-03-01", "2020-03-10"), "hotspot_count"] = np.nan
    f = _feat(p).loc["riau_05_05"]
    assert np.isnan(f.loc["2020-03-05", "hs_today"])
    # laju 30 hari = rata-rata hari terekam saja
    win = p[(p.grid_id == "riau_05_05") & p.date.between("2020-02-11", "2020-03-11")]["hotspot_count"]
    assert f.loc["2020-03-11", "hs_rate_30d"] == pytest.approx((win.dropna() > 0).mean())


def test_days_since_melompati_nan_uji_kode_bukan_data():
    p = _panel()
    m = p.grid_id == "riau_05_05"
    p.loc[m, "hotspot_count"] = 0.0
    p.loc[m & (p.date == "2020-05-01"), "hotspot_count"] = 2.0
    p.loc[m & p.date.between("2020-05-02", "2020-05-04"), "hotspot_count"] = np.nan
    f = _feat(p).loc["riau_05_05"]
    assert np.isnan(f.loc["2020-04-30", "days_since_hs"])        # belum pernah ada hotspot
    assert f.loc["2020-05-01", "days_since_hs"] == 0
    assert f.loc["2020-05-06", "days_since_hs"] == 5


def test_month_rate_hanya_tahun_sebelumnya_uji_kode_bukan_data():
    p = _panel()
    f = _feat(p).loc["riau_05_05"]
    assert np.isnan(f.loc["2020-01-15", "month_rate_prev_years"])  # tahun pertama: belum ada tahun sebelumnya
    jan20 = p[(p.grid_id == "riau_05_05") & p.date.str.startswith("2020-01")]["hotspot_count"]
    assert f.loc["2021-01-20", "month_rate_prev_years"] == pytest.approx((jan20 > 0).mean())
    # Januari 2021 sendiri tidak ikut: nilainya sama sepanjang bulan
    assert f.loc["2021-01-01", "month_rate_prev_years"] == f.loc["2021-01-31", "month_rate_prev_years"]


def test_tetangga_hanya_sel_bertetangga_di_panel_uji_kode_bukan_data():
    f = _feat(_panel())
    a = f.loc[("riau_05_05", "2020-06-01")]
    b = f.loc[("riau_05_06", "2020-06-01")]
    assert a["nb_hotspot_days_prev7"] == b["hotspot_days_prev7"]   # satu-satunya tetangga riau_05_05
    assert np.isnan(f.loc[("riau_09_09", "2020-06-01"), "nb_hotspot_days_prev7"])  # tanpa tetangga


def test_region_hs_today_rata_rata_sel_terekam_uji_kode_bukan_data():
    p = _panel()
    f = _feat(p)
    day = p[p.date == "2020-07-07"]
    assert f.loc[("riau_09_09", "2020-07-07"), "region_hs_today"] == pytest.approx((day.hotspot_count > 0).mean())
