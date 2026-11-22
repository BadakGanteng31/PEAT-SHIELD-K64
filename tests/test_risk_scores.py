"""Uji src/risk_scores.py (D7). Data dan model kecil buatan; tidak memakai data asli."""
import hashlib
import json
import re
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.pipeline import Pipeline

from src import open_test, risk_scores, train
from src.risk_scores import KonsistensiSkorError, BelumDibukaError
from test_train import make_table

N_GRIDS = 12


# ---------------------------------------------------------------- lingkungan buatan

@pytest.fixture(scope="module")
def base_env(tmp_path_factory):
    """Proyek mini: model_table.csv, model beku, val_predictions.csv (BELUM ada guard)."""
    root = tmp_path_factory.mktemp("proyek")
    table = make_table(seed=2, n_grids=N_GRIDS)
    csv = root / "data" / "processed" / "model_table.csv"
    csv.parent.mkdir(parents=True)
    table.to_csv(csv, index=False)
    fitted = train.fit_and_evaluate(train.load_train_val_table(csv), n_estimators=10, n_jobs=1)
    train.write_outputs(fitted, out_root=root)
    return root


@pytest.fixture(scope="module")
def opened_env(base_env, tmp_path_factory):
    """Sama, tetapi test sudah 'dibuka' lewat open_test.run (guard + test_predictions.csv, pada data buatan)."""
    root = tmp_path_factory.mktemp("terbuka") / "proyek"
    shutil.copytree(base_env, root)
    open_test.run(root / "data" / "processed" / "model_table.csv", root, dry_run=False, n_boot=20)
    return root


@pytest.fixture()
def env(opened_env, tmp_path):
    root = tmp_path / "proyek"
    shutil.copytree(opened_env, root)
    return root


@pytest.fixture()
def env_no_guard(base_env, tmp_path):
    root = tmp_path / "proyek"
    shutil.copytree(base_env, root)
    return root


@pytest.fixture(scope="module")
def produced(opened_env, tmp_path_factory):
    """Satu kali jalan penuh (hasil dipakai banyak tes pembacaan)."""
    root = tmp_path_factory.mktemp("hasil") / "proyek"
    shutil.copytree(opened_env, root)
    result, info, checks, paths = risk_scores.run(root)
    return root, result, info, checks, paths


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


# ---------------------------------------------------------------- (a) guard

def test_refuses_without_test_opened_guard_and_reads_nothing(env_no_guard, monkeypatch):
    def boom(*args, **kwargs):
        raise AssertionError("tabel dibaca padahal test belum dibuka")

    monkeypatch.setattr(risk_scores, "read_score_window", boom)
    monkeypatch.setattr(open_test, "load_frozen", boom)
    with pytest.raises(BelumDibukaError, match="belum dibuka"):
        risk_scores.run(env_no_guard)
    assert not (env_no_guard / "outputs" / "TEST_OPENED.json").exists()
    assert not (env_no_guard / "outputs" / "risk_scores.csv").exists()
    assert not (env_no_guard / "outputs" / "risk_scores_catatan.md").exists()


def test_main_stops_with_clear_message_without_guard(monkeypatch, capsys):
    def refuse(*args, **kwargs):
        raise BelumDibukaError("TEST_OPENED.json belum ada: test 2025 belum dibuka.")

    monkeypatch.setattr(risk_scores, "run", refuse)
    with pytest.raises(SystemExit) as info:
        risk_scores.main([])
    assert info.value.code == 1
    assert "belum dibuka" in capsys.readouterr().err


def test_guard_with_changed_model_hash_is_rejected(env):
    guard_path = env / "outputs" / "TEST_OPENED.json"
    guard = json.loads(guard_path.read_text(encoding="utf-8"))
    guard["model_sha256"] = "0" * 64
    guard_path.write_text(json.dumps(guard), encoding="utf-8")
    with pytest.raises(BelumDibukaError, match="berbeda dari saat test dibuka"):
        risk_scores.run(env)
    assert not (env / "outputs" / "risk_scores.csv").exists()


def test_run_never_invokes_open_test_run(env, monkeypatch):
    def boom(*args, **kwargs):
        raise AssertionError("open_test.run terpanggil dari risk_scores")

    monkeypatch.setattr(open_test, "run", boom)
    risk_scores.run(env)


# ---------------------------------------------------------------- (b) tiap tanggal memuat semua sel, peringkat 1..N

def test_every_date_has_all_cells_and_ranks_1_to_n(produced):
    root, result, info, checks, paths = produced
    table = pd.read_csv(root / "data" / "processed" / "model_table.csv", parse_dates=["date"])
    window = table[(table["date"] >= "2024-01-01") & (table["date"] <= "2025-12-31")]
    assert len(result) == len(window)
    assert result["date"].nunique() == 731                       # 366 (2024 kabisat) + 365
    per_date = result.groupby("date")["grid_id"].agg(["size", "nunique"])
    assert (per_date["size"] == N_GRIDS).all() and (per_date["nunique"] == N_GRIDS).all()
    assert not result.duplicated(["grid_id", "date"]).any()
    for _, day in result.groupby("date"):
        assert sorted(day["peringkat"]) == list(range(1, N_GRIDS + 1))
    # peringkat mengikuti skor: tidak naik bila peringkat naik
    ordered = result.sort_values(["date", "peringkat"])
    drop = ordered.groupby("date")["risk_score"].diff().dropna()
    assert (drop <= 0).all()
    # baris tanpa label (7 hari terakhir tiap tahun, dst.) ikut, dan targetnya tetap NaN
    assert result["target_7d"].isna().sum() == window["target_7d"].isna().sum() > 0
    assert set(result.loc[result["date"] == "2025-12-31", "grid_id"]) == set(table["grid_id"])


def test_ties_are_resolved_deterministically_by_grid_id():
    frame = pd.DataFrame({
        "grid_id": ["c", "a", "b", "d"], "date": pd.Timestamp("2025-03-01"),
        "lat_center": 0.0, "lon_center": 100.0, "risk_score": [0.5, 0.5, 0.9, 0.5],
        "split": "test", "target_7d": np.nan})
    out = risk_scores.add_rank_and_category(frame)
    assert list(out["grid_id"]) == ["b", "a", "c", "d"]
    assert list(out["peringkat"]) == [1, 2, 3, 4]
    shuffled = risk_scores.add_rank_and_category(frame.sample(frac=1, random_state=3))
    assert list(shuffled["grid_id"]) == list(out["grid_id"])


def test_incomplete_grid_or_missing_dates_are_rejected(env):
    csv = env / "data" / "processed" / "model_table.csv"
    table = pd.read_csv(csv, parse_dates=["date"])
    window = table[(table["date"] >= "2024-01-01") & (table["date"] <= "2025-12-31")]
    cell = window["grid_id"].iloc[0]
    dropped = window[~((window["grid_id"] == cell) & (window["date"] == "2024-06-01"))]
    with pytest.raises(ValueError, match="tidak memuat seluruh"):
        risk_scores.check_complete_grid(dropped)
    with pytest.raises(ValueError, match="tanggal hilang"):
        risk_scores.check_complete_grid(window[window["date"] != "2024-06-01"])
    with pytest.raises(ValueError, match="ganda"):
        risk_scores.check_complete_grid(pd.concat([window, window.iloc[:1]]))


# ---------------------------------------------------------------- (c) kategori 10/30

def test_category_rule_boundaries():
    assert (risk_scores.RANK_HIGH_MAX, risk_scores.RANK_MEDIUM_MAX) == (10, 30)
    got = risk_scores.category_for_rank([1, 10, 11, 30, 31, 109])
    assert list(got) == ["tinggi", "tinggi", "sedang", "sedang", "rendah", "rendah"]


def test_categories_by_hand_for_35_cells_and_in_output(produced):
    frame = pd.DataFrame({
        "grid_id": [f"riau_{i:02d}_01" for i in range(35)], "date": pd.Timestamp("2025-01-01"),
        "lat_center": 0.0, "lon_center": 100.0, "risk_score": np.linspace(0.99, 0.01, 35),
        "split": "test", "target_7d": 0.0})
    out = risk_scores.add_rank_and_category(frame)
    assert out["kategori"].value_counts().to_dict() == {"tinggi": 10, "sedang": 20, "rendah": 5}
    assert (out.loc[out["peringkat"] <= 10, "kategori"] == "tinggi").all()
    assert (out.loc[out["peringkat"].between(11, 30), "kategori"] == "sedang").all()
    assert (out.loc[out["peringkat"] > 30, "kategori"] == "rendah").all()
    # keluaran model kecil (12 sel): tiap tanggal 10 tinggi + 2 sedang, kategori selalu mengikuti peringkat
    _, result, _, _, _ = produced
    assert set(result["kategori"]) <= set(risk_scores.CATEGORIES)
    expected = np.where(result["peringkat"] <= 10, "tinggi", np.where(result["peringkat"] <= 30, "sedang", "rendah"))
    assert (result["kategori"].to_numpy() == expected).all()
    assert result.groupby("date")["kategori"].apply(lambda s: (s == "tinggi").sum()).eq(10).all()


# ---------------------------------------------------------------- (d) split menurut tahun

def test_split_follows_calendar_year(produced):
    _, result, info, _, _ = produced
    assert (result.loc[result["date"].dt.year == 2024, "split"] == "val").all()
    assert (result.loc[result["date"].dt.year == 2025, "split"] == "test").all()
    assert set(result["split"]) == {"val", "test"}
    assert list(risk_scores.assign_split(pd.to_datetime(["2024-12-31", "2025-01-01"]))) == ["val", "test"]
    assert info["val"]["n_dates"] == 366 and info["test"]["n_dates"] == 365
    assert info["val"]["n_rows"] == 366 * N_GRIDS and info["test"]["n_rows"] == 365 * N_GRIDS
    assert info["val"]["date_min"] == "2024-01-01" and info["test"]["date_max"] == "2025-12-31"


# ---------------------------------------------------------------- (e) model tidak dilatih ulang

def test_model_is_not_refit_and_frozen_files_unchanged(env, monkeypatch):
    def boom(*args, **kwargs):
        raise AssertionError("pelatihan terpanggil")

    monkeypatch.setattr(train, "_fit", boom)
    monkeypatch.setattr(Pipeline, "fit", boom)
    threshold_calls = []
    monkeypatch.setattr(open_test.evaluate, "choose_threshold", lambda *a, **k: threshold_calls.append(1))
    model_hash = sha(env / "models" / "selected_model.joblib")
    run_hash = sha(env / "outputs" / "validation_run.json")
    guard_hash = sha(env / "outputs" / "TEST_OPENED.json")

    risk_scores.run(env)

    assert threshold_calls == []                                  # threshold tidak dihitung ulang
    assert sha(env / "models" / "selected_model.joblib") == model_hash
    assert sha(env / "outputs" / "validation_run.json") == run_hash
    assert sha(env / "outputs" / "TEST_OPENED.json") == guard_hash


# ---------------------------------------------------------------- (f) cek konsistensi

def test_consistency_passes_and_reports_comparison(produced):
    _, _, _, checks, _ = produced
    assert checks["val"]["selisih_maksimum"] <= 1e-9 and checks["test"]["selisih_maksimum"] <= 1e-9
    assert checks["val"]["n_baris_dibandingkan"] > 0 and checks["test"]["n_baris_dibandingkan"] > 0


@pytest.mark.parametrize("name, label", [("val_predictions.csv", "val"), ("test_predictions.csv", "test")])
def test_consistency_detects_a_different_score(env, name, label):
    path = env / "data" / "processed" / name
    saved = pd.read_csv(path)
    saved.loc[5, "risk_score"] += 1e-3
    saved.to_csv(path, index=False)
    with pytest.raises(KonsistensiSkorError, match=f"{label}: skor ulang berbeda"):
        risk_scores.run(env)
    assert not (env / "outputs" / "risk_scores.csv").exists()          # tidak menulis bila tidak konsisten


def test_consistency_detects_tiny_difference_above_tolerance_and_missing_rows(env):
    scored = pd.DataFrame({"grid_id": ["a", "b"], "date": pd.to_datetime(["2025-01-01"] * 2),
                           "risk_score": np.array([0.25, 0.75])})
    ref = env / "ref.csv"
    pd.DataFrame({"grid_id": ["a", "b"], "date": ["2025-01-01"] * 2, "risk_score": [0.25, 0.75 + 1e-8]}
                 ).to_csv(ref, index=False)
    with pytest.raises(KonsistensiSkorError, match="selisih maksimum"):
        risk_scores.check_consistency(scored, ref, "uji")
    pd.DataFrame({"grid_id": ["a", "z"], "date": ["2025-01-01"] * 2, "risk_score": [0.25, 0.1]}
                 ).to_csv(ref, index=False)
    with pytest.raises(KonsistensiSkorError, match="tidak ada di hasil skor ulang"):
        risk_scores.check_consistency(scored, ref, "uji")
    with pytest.raises(KonsistensiSkorError, match="tidak ada"):
        risk_scores.check_consistency(scored, env / "tidak_ada.csv", "uji")


def test_consistency_float32_storage_roundtrip_is_exact(tmp_path):
    # val_predictions.csv menyimpan skor float32 (~8 digit); skor ulang float32 harus lolos dengan selisih 0.
    score32 = np.array([0.15719618, 0.4221174418926239, 0.99999994], dtype=np.float32)
    dates = pd.to_datetime(["2024-01-01"] * 3)
    scored = pd.DataFrame({"grid_id": list("abc"), "date": dates, "risk_score": score32})
    ref = tmp_path / "ref.csv"
    scored.assign(date="2024-01-01").to_csv(ref, index=False)
    assert scored["risk_score"].dtype == np.float32
    got = risk_scores.check_consistency(scored, ref, "uji")
    assert got["selisih_maksimum"] == 0.0 and got["n_baris_dibandingkan"] == 3


# ---------------------------------------------------------------- (g) kolom sesuai kontrak

def test_columns_follow_claude_md_contract_6(produced):
    root, result, _, _, paths = produced
    header = pd.read_csv(paths["risk_scores"], nrows=0).columns.tolist()
    assert header == risk_scores.OUTPUT_COLS
    for col in ["grid_id", "date", "lat_center", "lon_center", "risk_score", "split"]:       # wajib
        assert col in header
    for col in ["target_7d", "peringkat", "kategori"]:                                        # opsional
        assert col in header
    assert "skor_risiko" not in header and "probability" not in " ".join(header).lower()
    saved = pd.read_csv(paths["risk_scores"])
    assert saved["date"].map(lambda s: bool(re.fullmatch(r"\d{4}-\d{2}-\d{2}", s))).all()
    assert saved["grid_id"].map(lambda s: bool(re.fullmatch(r"riau_\d{2}_\d{2}", s))).all()
    assert set(saved["split"]) <= {"val", "test"}
    assert not saved.duplicated(["grid_id", "date"]).any()
    assert saved["risk_score"].between(0, 1).all()
    # target kosong ditulis kosong, bukan 0
    raw = Path(paths["risk_scores"]).read_text(encoding="utf-8").splitlines()
    blanks = [line for line in raw[1:] if line.split(",")[6] == ""]
    assert len(blanks) == int(result["target_7d"].isna().sum()) > 0


def test_notes_file_content(produced):
    _, _, info, _, paths = produced
    text = paths["notes"].read_text(encoding="utf-8")
    assert "bukan probabilitas" in text
    assert "0,4" in text and "hanya untuk metrik" in text
    assert "bergeser antar tahun" in text and "peringkat" in text
    assert "RANK_HIGH_MAX" in text and "RANK_MEDIUM_MAX" in text
    assert "tinggi" in text and "sedang" in text and "rendah" in text
    assert "`target_7d`" in text and "tidak diketahui" in text
    assert "NaN" in text


def test_gitignore_has_csv_but_not_notes():
    ignore = (Path(risk_scores.__file__).resolve().parents[1] / ".gitignore").read_text(encoding="utf-8").splitlines()
    assert "outputs/risk_scores.csv" in ignore
    assert not any(line.strip() in ("outputs/risk_scores_catatan.md", "outputs/*.md", "outputs/") for line in ignore)


def test_scores_equal_direct_model_scoring(produced):
    root, result, _, _, _ = produced
    frozen = open_test.load_frozen(open_test.output_paths(root, False))
    table = pd.read_csv(root / "data" / "processed" / "model_table.csv", parse_dates=["date"])
    window = table[(table["date"] >= "2024-01-01") & (table["date"] <= "2025-12-31")]
    direct = window[["grid_id", "date"]].copy()
    direct["direct"] = train._score(frozen["model"], window, frozen["features"])
    merged = result.merge(direct, on=["grid_id", "date"], validate="one_to_one")
    np.testing.assert_array_equal(merged["risk_score"].to_numpy(), merged["direct"].to_numpy())


def test_source_rules():
    source = Path(risk_scores.__file__).read_text(encoding="utf-8")
    assert "fillna(0)" not in source
    assert ".fit(" not in source and "_fit(" not in source
    assert "choose_threshold" not in source.replace("tidak dihitung", "")
    assert "open_test.run(" not in source
    assert "TEST_OPENED" in source
    assert "bukan probabilitas" in source.lower() and "RANK_HIGH_MAX = 10" in source and "RANK_MEDIUM_MAX = 30" in source
