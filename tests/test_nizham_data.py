import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

"""Unit test untuk alur data N2, N3, dan N4 — uji kode, bukan data."""
import pandas as pd
from src.audit_data import generate_audit_report
from src.fetch_firms import aggregate_firms_daily
from src.fetch_weather import WEATHER_COLS, run as run_weather


def test_firms_aggregation_uji_kode_bukan_data():
    cells = [
        {"grid_id": "riau_05_04", "lat_center": 0.125, "lon_center": 101.125},
        {"grid_id": "riau_05_05", "lat_center": 0.125, "lon_center": 101.375},
    ]
    raw = pd.DataFrame(
        [
            {
                "latitude": 0.10,
                "longitude": 101.10,
                "acq_date": "2020-01-01",
                "acq_time": "2200",
                "confidence": "n",
                "type": 0,
                "satellite": "N",
            },
            {
                "latitude": 0.10,
                "longitude": 101.10,
                "acq_date": "2020-01-01",
                "acq_time": "0600",
                "confidence": "l",
                "type": 0,
                "satellite": "N",
            },
        ]
    )
    panel, stats = aggregate_firms_daily(
        raw, cells=cells, start="2020-01-01", end="2020-01-03"
    )
    assert len(panel) == 6
    assert not panel.duplicated(subset=["grid_id", "date"]).any()
    assert stats["total_hotspots"] == 1
    row_jan2 = panel[(panel["grid_id"] == "riau_05_04") & (panel["date"] == "2020-01-02")]
    assert int(row_jan2["hotspot_count"].iloc[0]) == 1
    assert (panel["hotspot_count"] >= 0).all()


def test_weather_preserves_nan_uji_kode_bukan_data(tmp_path):
    cells = [{"grid_id": "riau_05_04", "lat_center": 0.125, "lon_center": 101.125}]

    def fake_fetcher(cell, start, end):
        return pd.DataFrame(
            [
                {
                    "date": "2020-01-01",
                    "tmax_c": 32.5,
                    "rain_mm": None,
                    "humidity_pct": 80.0,
                    "wind_kmh": 7.2,
                    "soil_moisture_0_7": 0.35,
                    "soil_moisture_7_28": 0.38,
                },
                {
                    "date": "2020-01-02",
                    "tmax_c": 31.0,
                    "rain_mm": 0.0,
                    "humidity_pct": 85.0,
                    "wind_kmh": 6.5,
                    "soil_moisture_0_7": 0.37,
                    "soil_moisture_7_28": 0.39,
                },
            ]
        )

    out_csv = tmp_path / "weather_grid_daily.csv"
    df = run_weather(
        cells=cells,
        weather_dir=tmp_path / "cache",
        out_path=out_csv,
        start="2020-01-01",
        end="2020-01-02",
        fetcher=fake_fetcher,
        sleep_sec=0,
    )
    assert len(df) == 2
    assert pd.isna(df.loc[df["date"] == "2020-01-01", "rain_mm"].iloc[0])
    assert df.loc[df["date"] == "2020-01-02", "rain_mm"].iloc[0] == 0.0
    assert set(WEATHER_COLS).issubset(df.columns)


def test_audit_report_generation_uji_kode_bukan_data(tmp_path):
    firms_dir = tmp_path / "raw_firms"
    firms_dir.mkdir()
    pd.DataFrame(
        [
            {
                "latitude": 0.10,
                "longitude": 101.10,
                "acq_date": "2020-01-01",
                "acq_time": "0500",
                "confidence": "h",
                "type": 0,
                "satellite": "N",
            }
        ]
    ).to_csv(firms_dir / "sample.csv", index=False)

    firms_daily = tmp_path / "firms_grid_daily.csv"
    pd.DataFrame(
        [{"grid_id": "riau_05_04", "date": "2020-01-01", "hotspot_count": 1}]
    ).to_csv(firms_daily, index=False)

    weather_daily = tmp_path / "weather_grid_daily.csv"
    pd.DataFrame(
        [
            {
                "grid_id": "riau_05_04",
                "date": "2020-01-01",
                "lat_center": 0.125,
                "lon_center": 101.125,
                "tmax_c": 32.0,
                "rain_mm": None,
                "humidity_pct": 80.0,
                "wind_kmh": 5.0,
                "soil_moisture_0_7": 0.3,
                "soil_moisture_7_28": 0.35,
            }
        ]
    ).to_csv(weather_daily, index=False)

    out_md = tmp_path / "audit_data.md"
    text = generate_audit_report(firms_dir, firms_daily, weather_daily, out_md)
    assert out_md.exists()
    assert "Rasio confidence mentah" in text
    assert "Audit Nilai Kosong (NaN) per Kolom" in text
    assert "Audit Persentase NaN per Tahun" in text
    assert "Audit NaN per Sel Grid" in text
