"""Uji src/features.py. Semua nilai harapan dihitung tangan pada deret kecil buatan sendiri."""
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src import features
from src.features import (DERIVED_FEATURE_COLS, DRY_MM, add_features, add_target,
                          build_model_table)

NAN = np.nan
FIXTURE = Path(__file__).parent / "fixtures" / "panel_mini.csv"


def make_panel(grid_id, rain, soil=None, hotspot=None, start="2023-01-01"):
    n = len(rain)
    return pd.DataFrame({
        "grid_id": grid_id,
        "date": pd.date_range(start, periods=n, freq="D"),
        "hotspot_count": hotspot if hotspot is not None else [0] * n,
        "rain_mm": rain,
        "soil_moisture_0_7": soil if soil is not None else [0.3] * n,
    })


def full(panel):
    return add_target(add_features(panel))


def close(actual, expected):
    np.testing.assert_allclose(np.asarray(actual, dtype=float), np.asarray(expected, dtype=float),
                               equal_nan=True, atol=1e-9)


# Deret 14 hari. Hari basah (>= 1,0 mm): indeks 2, 5, 8, 12.
RAIN = [0.0, 0.5, 3.0, 0.0, 0.0, 1.0, 0.2, 0.0, 4.0, 0.0, 0.0, 0.0, 2.0, 0.5]
SOIL = [0.30, 0.32, 0.34, 0.36, 0.38, 0.40, 0.42, 0.44, 0.46, 0.48, 0.50, 0.52, 0.54, 0.56]
HOT = [0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 3, 0, 0]


@pytest.fixture
def small():
    return full(make_panel("g1", RAIN, SOIL, HOT))


def test_dry_threshold_constant():
    assert DRY_MM == 1.0


def test_rain_sums(small):
    # rain_7d = jumlah idx t-6..t ; NaN untuk 6 hari pertama (jendela belum lengkap)
    # idx6 = 0+0.5+3+0+0+1+0.2 = 4.7      idx7 = 0.5+3+0+0+1+0.2+0 = 4.7
    # idx8 = 3+0+0+1+0.2+0+4 = 8.2        idx9 = 0+0+1+0.2+0+4+0 = 5.2
    # idx10 = 0+1+0.2+0+4+0+0 = 5.2       idx11 = 1+0.2+0+4+0+0+0 = 5.2
    # idx12 = 0.2+0+4+0+0+0+2 = 6.2       idx13 = 0+4+0+0+0+2+0.5 = 6.5
    close(small["rain_7d"], [NAN] * 6 + [4.7, 4.7, 8.2, 5.2, 5.2, 5.2, 6.2, 6.5])
    # rain_14d: hanya hari terakhir yang lengkap = jumlah seluruh deret = 11,2
    close(small["rain_14d"], [NAN] * 13 + [11.2])


def test_soil_moisture_7d(small):
    assert small["soil_moisture_7d"].iloc[:6].isna().all()
    assert small["soil_moisture_7d"].iloc[6] == pytest.approx(0.36)   # mean idx0..6
    assert small["soil_moisture_7d"].iloc[7] == pytest.approx(0.38)   # mean idx1..7
    assert small["soil_moisture_7d"].iloc[13] == pytest.approx(0.50)  # mean idx7..13


def test_cdd(small):
    close(small["cdd"], [1, 2, 0, 1, 2, 0, 1, 2, 0, 1, 2, 3, 0, 1])


def test_hotspot_days_prev7(small):
    # Hari hotspot: idx2 (1) dan idx11 (3). Hitung HARI, bukan jumlah hotspot.
    expected = [NAN] * 6 + [1, 1, 1, 0, 0, 1, 1, 1]
    # idx6: idx0..6 -> 1 ; idx7: 1..7 -> 1 ; idx8: 2..8 -> 1 ; idx9: 3..9 -> 0 ;
    # idx10: 4..10 -> 0 ; idx11: 5..11 -> 1 ; idx12: 6..12 -> 1 ; idx13: 7..13 -> 1
    close(small["hotspot_days_prev7"], expected)


def test_target_7d(small):
    # t=0: idx1..7 memuat idx2 -> 1 ; t=1: 2..8 -> 1 ; t=2: 3..9 -> 0 ; t=3: 4..10 -> 0 ;
    # t=4: 5..11 memuat idx11 -> 1 ; t=5: 6..12 -> 1 ; t=6: 7..13 -> 1 ; t>=7 jendela belum lengkap
    close(small["target_7d"], [1, 1, 0, 0, 1, 1, 1] + [NAN] * 7)


def test_season_features_bounded(small):
    assert small["season_sin"].between(-1, 1).all() and small["season_cos"].between(-1, 1).all()
    np.testing.assert_allclose(small["season_sin"] ** 2 + small["season_cos"] ** 2, 1.0)


def test_nan_rain_is_not_zero():
    rain = [0, 0, 0, NAN, 0, 0, 2, 0, 0, 0, 1, 0]
    out = add_features(make_panel("g1", rain))
    # rain_7d: jendela yang memuat idx3 (NaN) -> NaN untuk idx3..9 ; idx10 = idx4..10 = 3 ; idx11 = idx5..11 = 3
    close(out["rain_7d"], [NAN] * 10 + [3.0, 3.0])
    assert out["rain_7d"].iloc[6:10].isna().all()       # bukan 0
    # cdd: NaN dari hujan-NaN (idx3) sampai hari basah berikutnya (idx6, 2 mm) ; setelah itu normal
    close(out["cdd"], [1, 2, 3, NAN, NAN, NAN, 0, 1, 2, 3, 0, 1])
    # hari kering tanpa NaN sesudah hari basah tidak ikut NaN
    assert out["cdd"].iloc[9] == 3


def test_nan_soil_makes_window_nan():
    soil = [0.3] * 12
    soil[4] = NAN
    out = add_features(make_panel("g1", [0.0] * 12, soil))
    # idx4 (NaN) ada di jendela idx4..idx10 -> NaN ; idx11 (jendela idx5..11) sudah bersih -> 0,3
    close(out["soil_moisture_7d"], [NAN] * 11 + [0.3])
    assert out["soil_moisture_7d"].iloc[6:11].isna().all()


def test_unknown_hotspot_is_not_zero():
    hot = [0] * 12
    hot[3] = NAN
    out = full(make_panel("g1", [0.0] * 12, hotspot=hot))
    # t=0: jendela idx1..7 memuat NaN dan tidak ada hotspot -> NaN (bukan 0)
    assert np.isnan(out["target_7d"].iloc[0])
    # hotspot_days_prev7 idx6..9 memuat idx3 (NaN) -> NaN
    assert out["hotspot_days_prev7"].iloc[6:10].isna().all()
    # Ada hotspot pasti di jendela walau ada NaN lain -> 1
    hot2 = [0] * 12
    hot2[2], hot2[3] = NAN, 2
    out2 = full(make_panel("g1", [0.0] * 12, hotspot=hot2))
    assert out2["target_7d"].iloc[0] == 1.0


def test_last_seven_days_of_each_grid_have_nan_target():
    panel = pd.concat([make_panel("a", [0.0] * 20), make_panel("b", [0.0] * 15)], ignore_index=True)
    out = full(panel)
    for _, group in out.groupby("grid_id"):
        assert group["target_7d"].iloc[-7:].isna().all()
        assert group["target_7d"].iloc[:-7].notna().all()


def test_grids_do_not_mix():
    # Grid a: kering terus dan hotspot tiap hari. Grid b: hujan 5 mm tiap hari, tanpa hotspot.
    a = make_panel("a", [0.0] * 10, hotspot=[1] * 10)
    b = make_panel("b", [5.0] * 10, hotspot=[0] * 10)
    # Urutan baris sengaja dibalik/diacak: add_features harus mengurutkan sendiri.
    panel = pd.concat([b, a]).sample(frac=1, random_state=0)
    out = full(panel).set_index(["grid_id", "date"])
    ga, gb = out.loc["a"], out.loc["b"]
    close(ga["cdd"], list(range(1, 11)))
    close(gb["cdd"], [0] * 10)
    close(gb["rain_7d"], [NAN] * 6 + [35.0] * 4)          # tidak meminjam ekor grid a
    close(ga["rain_7d"], [NAN] * 6 + [0.0] * 4)
    close(gb["hotspot_days_prev7"], [NAN] * 6 + [0.0] * 4)
    close(ga["hotspot_days_prev7"], [NAN] * 6 + [7.0] * 4)
    # target: a (hotspot terus) -> 1 pada t=0..2 ; b -> 0 pada t=0..2 ; sisanya NaN
    close(ga["target_7d"], [1, 1, 1] + [NAN] * 7)
    close(gb["target_7d"], [0, 0, 0] + [NAN] * 7)


def test_no_future_leak_in_features():
    n, t = 30, 10   # hari t = indeks 10
    rng = np.random.default_rng(1)
    base = pd.concat([
        make_panel("a", rng.gamma(1.0, 3.0, n).round(1), rng.uniform(0.2, 0.5, n).round(3),
                   [0] * n),   # grid a tanpa hotspot: target di hari <= t pasti 0 sebelum diubah
        make_panel("b", rng.gamma(1.0, 3.0, n).round(1), rng.uniform(0.2, 0.5, n).round(3),
                   (rng.random(n) < 0.2).astype(int)),
    ], ignore_index=True)
    changed = base.copy()
    cutoff = pd.Timestamp("2023-01-01") + pd.Timedelta(days=t)
    later_a = (changed["grid_id"] == "a") & (changed["date"] > cutoff)
    changed.loc[later_a, "rain_mm"] = 99.0
    changed.loc[later_a, "soil_moisture_0_7"] = 0.9
    changed.loc[later_a, "hotspot_count"] = 7

    before, after = full(base), full(changed)
    feature_cols = ["rain_mm", "soil_moisture_0_7", "hotspot_count", *DERIVED_FEATURE_COLS]
    upto_t = before["date"] <= cutoff
    pd.testing.assert_frame_equal(before.loc[upto_t, feature_cols], after.loc[upto_t, feature_cols])
    # Grid b tidak disentuh sama sekali (fitur dan target).
    only_b = before["grid_id"] == "b"
    pd.testing.assert_frame_equal(before[only_b], after[only_b])
    # Hanya target yang boleh berubah di hari <= t pada grid a.
    target_changed = (before["target_7d"].fillna(-1) != after["target_7d"].fillna(-1))
    assert target_changed[upto_t].any()


def test_source_has_no_fillna_zero():
    source = Path(features.__file__).read_text(encoding="utf-8")
    assert "fillna(0)" not in source


def test_build_model_table_on_fixture(tmp_path):
    out_path = tmp_path / "nested" / "dir" / "model_table.csv"   # folder belum ada
    table = build_model_table(FIXTURE, out_path)
    assert out_path.exists()
    written = pd.read_csv(out_path)
    assert len(written) == len(table) == 3 * 120
    for col in [*DERIVED_FEATURE_COLS, "target_7d", "grid_id", "date", "lat_center", "lon_center"]:
        assert col in written.columns
    for _, group in table.groupby("grid_id"):
        assert group["target_7d"].iloc[-7:].isna().all()
        assert group["target_7d"].iloc[:-7].notna().all()
        assert group["rain_7d"].iloc[:6].isna().all()
    # Hari hujan NaN di fixture tidak menjadi 0: rain_mm tetap NaN di keluaran.
    assert table["rain_mm"].isna().sum() == 3
    assert table["soil_moisture_0_7"].isna().sum() == 1
