"""Tes src/train_p10.py dan penjaga src/open_test_p10.py — uji kode, bukan data."""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from lightgbm import LGBMRanker

from src import open_test_p10, train_p10
from src.train_p10 import Candidate, ranking_metrics, select_model


def _panel(path):
    rng = np.random.default_rng(1)
    dates = pd.date_range("2023-06-01", "2025-02-28").strftime("%Y-%m-%d")
    rows = []
    for i, g in enumerate(["riau_05_05", "riau_05_06", "riau_06_05", "riau_06_06"]):
        hs = rng.binomial(1, 0.1 + 0.08 * i, len(dates))
        for d, h in zip(dates, hs):
            rows.append({"grid_id": g, "date": d, "lat_center": 0.1, "lon_center": 101.0, "hotspot_count": h,
                         "tmax_c": 31 + rng.normal(), "rain_mm": rng.gamma(1, 5), "humidity_pct": 80.0,
                         "wind_kmh": 5.0, "soil_moisture_0_7": 0.4, "soil_moisture_7_28": 0.4})
    pd.DataFrame(rows).to_csv(path, index=False)
    return path


def test_select_model_tertinggi_dan_seri_ke_yang_sederhana_uji_kode_bukan_data():
    rows = [{"model": "lightgbm", "p10_lengkap": 0.30}, {"model": "logreg", "p10_lengkap": 0.30},
            {"model": "xgboost", "p10_lengkap": 0.29}]
    assert select_model(rows) == "logreg"
    rows[0]["p10_lengkap"] = 0.31
    assert select_model(rows) == "lightgbm"


def test_ranking_metrics_skor_sempurna_sama_dengan_batas_atas_uji_kode_bukan_data():
    f = pd.DataFrame({"date": np.repeat(pd.to_datetime(["2024-01-01", "2024-01-02"]), 12),
                      "target_7d": [1] * 3 + [0] * 9 + [1] * 12})
    m = ranking_metrics(f, f["target_7d"].to_numpy(float), n_cells=12)
    assert m["p10_lengkap"] == pytest.approx((0.3 + 1.0) / 2)
    assert m["p5_lengkap"] == pytest.approx(0.8)          # (3/5 + 5/5) / 2


def test_run_kecil_tanpa_baris_2025_dan_model_dibekukan_uji_kode_bukan_data(tmp_path):
    cands = [Candidate("logreg", make_pipeline(SimpleImputer(strategy="median"),
                                               LogisticRegression(max_iter=500)), {}),
             Candidate("lgbm_ranker", LGBMRanker(n_estimators=10, min_child_samples=5, verbose=-1), {},
                       ranker=True)]
    result, bench = train_p10.run(panel_path=_panel(tmp_path / "panel.csv"), model_dir=tmp_path / "m",
                                  val_json=tmp_path / "v.json", val_csv=tmp_path / "v.csv", candidates=cands)
    assert result["data"]["val"]["date_max"] < "2025-01-01"
    assert result["data"]["train"]["date_max"] < result["data"]["val"]["date_min"]
    assert result["selected_model"] in {"logreg", "lgbm_ranker"}
    assert (tmp_path / "m" / f"{result['selected_model']}.joblib").exists()
    assert set(bench["jenis"]) == {"model", "baseline"} and bench["terpilih"].sum() == 1
    assert json.loads((tmp_path / "v.json").read_text(encoding="utf-8"))["n_features"] == len(train_p10.FEATURES)


def test_load_model_table_membuang_2025_sebelum_fitur_uji_kode_bukan_data(tmp_path):
    t = train_p10.load_model_table(_panel(tmp_path / "panel.csv"), include_test=False)
    assert t["date"].max() < pd.Timestamp("2025-01-01")


def test_open_test_p10_menolak_bila_penjaga_sudah_ada_uji_kode_bukan_data(tmp_path, monkeypatch):
    guard = tmp_path / "TEST_OPENED_P10.json"
    guard.write_text("{}", encoding="utf-8")
    monkeypatch.setattr(open_test_p10, "GUARD", guard)
    with pytest.raises(SystemExit, match="sudah dibuka"):
        open_test_p10.run()


def test_open_test_p10_lanjut_hanya_sekali_setelah_gagal_sebelum_metrik_uji_kode_bukan_data(tmp_path, monkeypatch):
    guard = tmp_path / "g.json"
    monkeypatch.setattr(open_test_p10, "GUARD", guard)
    monkeypatch.setattr(open_test_p10, "TEST_JSON", tmp_path / "t.json")
    monkeypatch.setattr(open_test_p10, "TEST_CSV", tmp_path / "t.csv")
    guard.write_text(json.dumps({"status": "percobaan_1_gagal_sebelum_metrik"}), encoding="utf-8")
    assert open_test_p10._resume_allowed()
    guard.write_text(json.dumps({"status": "percobaan_1_gagal_sebelum_metrik", "dilanjutkan": {"at": "x"}}),
                     encoding="utf-8")
    assert not open_test_p10._resume_allowed()                 # sudah pernah dilanjutkan
    guard.write_text(json.dumps({"status": "percobaan_1_gagal_sebelum_metrik"}), encoding="utf-8")
    (tmp_path / "t.json").write_text("{}", encoding="utf-8")
    assert not open_test_p10._resume_allowed()                 # keluaran test sudah ada
