"""Uji src/open_test.py (D5). Tabel buatan di dalam tes; tidak memakai data asli dan tidak menyentuh test 2025 asli."""
import hashlib
import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.pipeline import Pipeline

from src import baselines, evaluate, open_test, train
from src.open_test import PembukaanGandaError
from src.split import TEST_START, VAL_END, split_by_time
from test_train import make_table

N_BOOT = 30


# ---------------------------------------------------------------- lingkungan buatan (model beku di tmp)

@pytest.fixture(scope="module")
def base_env(tmp_path_factory):
    """Folder proyek mini: model_table.csv + hasil src.train (validation_run.json, joblib)."""
    root = tmp_path_factory.mktemp("proyek")
    table = make_table(seed=1, n_grids=12)
    csv = root / "data" / "processed" / "model_table.csv"
    csv.parent.mkdir(parents=True)
    table.to_csv(csv, index=False)
    fitted = train.fit_and_evaluate(train.load_train_val_table(csv), n_estimators=10, n_jobs=1)
    train.write_outputs(fitted, out_root=root)
    return root


@pytest.fixture()
def env(base_env, tmp_path):
    root = tmp_path / "proyek"
    shutil.copytree(base_env, root)
    return root


def table_path(root):
    return root / "data" / "processed" / "model_table.csv"


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


# ---------------------------------------------------------------- dry-run

def test_dry_run_uses_validation_and_prefixes_all_outputs(env):
    result, bench, preds, paths = open_test.run(table_path(env), env, dry_run=True, n_boot=N_BOOT)

    for key in ("run_json", "benchmark_csv", "predictions"):
        assert paths[key].exists() and paths[key].name.startswith("dryrun_")
    assert not (env / "outputs" / "test_run.json").exists()
    assert not (env / "outputs" / "test_benchmark.csv").exists()
    assert not (env / "data" / "processed" / "test_predictions.csv").exists()
    assert not (env / "outputs" / "TEST_OPENED.json").exists()

    assert result["dry_run"] and result["phase"] == "dry_run_validation_as_stand_in"
    assert pd.to_datetime(preds["date"]).max() <= VAL_END                     # val, bukan 2025
    assert result["summary"]["date_max"] <= str(VAL_END.date())
    val_rows = len(split_by_time(pd.read_csv(table_path(env), parse_dates=["date"]))["val"])
    assert len(preds) == val_rows == result["summary"]["n_rows"]
    assert list(pd.read_csv(paths["predictions"]).columns) == open_test.PREDICTION_COLS


def test_dry_run_never_reads_test_rows_and_ignores_guard(env, monkeypatch):
    def boom(*args, **kwargs):
        raise AssertionError("baris test dibaca saat --dry-run")

    monkeypatch.setattr(open_test, "read_test_rows", boom)
    guard = env / "outputs" / "TEST_OPENED.json"
    guard.write_text('{"opened_at": "dulu"}', encoding="utf-8")
    open_test.run(table_path(env), env, dry_run=True, n_boot=N_BOOT)             # guard tidak menghalangi
    assert guard.read_text(encoding="utf-8") == '{"opened_at": "dulu"}'          # guard tidak disentuh


def test_assert_eval_dates_blocks_test_rows_in_dry_run():
    frame = pd.DataFrame({"date": pd.to_datetime(["2024-12-01", "2025-01-02"])})
    with pytest.raises(AssertionError):
        open_test.assert_eval_dates(frame, dry_run=True)
    with pytest.raises(AssertionError):
        open_test.assert_eval_dates(frame, dry_run=False)         # 2024 bukan test


# ---------------------------------------------------------------- mode sungguhan (pada tabel buatan)

def test_normal_mode_writes_guard_before_test_labels_are_read(env, monkeypatch):
    seen = {}
    original = open_test.read_test_rows

    def checking_read(path):
        guard = env / "outputs" / "TEST_OPENED.json"
        seen["guard_existed"] = guard.exists()
        seen["guard"] = json.loads(guard.read_text(encoding="utf-8")) if guard.exists() else None
        return original(path)

    monkeypatch.setattr(open_test, "read_test_rows", checking_read)
    monkeypatch.setattr(open_test, "git_state", lambda root: {"commit": "abc123", "working_tree_clean": False,
                                                              "n_changed_files": 2, "changed_files_first_20": []})
    result, bench, preds, paths = open_test.run(table_path(env), env, dry_run=False, n_boot=N_BOOT)

    assert seen["guard_existed"] is True
    guard = seen["guard"]
    assert guard["git"]["commit"] == "abc123" and guard["git"]["working_tree_clean"] is False
    assert guard["model_sha256"] == sha(env / "models" / "selected_model.joblib")
    assert guard["validation_run_sha256"] == sha(env / "outputs" / "validation_run.json")
    frozen_run = json.loads((env / "outputs" / "validation_run.json").read_text(encoding="utf-8"))
    assert guard["threshold"] == frozen_run["threshold"]
    assert guard["opened_at"]

    # keluaran sungguhan: tanpa awalan, hanya 2025, kolom sesuai kontrak
    assert paths["run_json"].name == "test_run.json" and paths["run_json"].exists()
    assert paths["benchmark_csv"].name == "test_benchmark.csv" and paths["benchmark_csv"].exists()
    assert paths["predictions"].name == "test_predictions.csv" and paths["predictions"].exists()
    assert not any(p.name.startswith("dryrun_") for p in (env / "outputs").iterdir())
    assert pd.to_datetime(preds["date"]).min() >= TEST_START
    expected_rows = len(split_by_time(pd.read_csv(table_path(env), parse_dates=["date"]))["test"])
    assert len(preds) == result["summary"]["n_rows"] == expected_rows
    assert list(pd.read_csv(paths["predictions"]).columns) == open_test.PREDICTION_COLS
    assert result["phase"] == "test_2025" and result["guard_file"] == "outputs/TEST_OPENED.json"


def test_second_normal_run_is_refused_and_test_not_read_again(env, monkeypatch):
    open_test.run(table_path(env), env, dry_run=False, n_boot=N_BOOT)
    first_output = (env / "outputs" / "test_run.json").read_text(encoding="utf-8")
    calls = []
    monkeypatch.setattr(open_test, "read_test_rows", lambda path: calls.append(path))
    with pytest.raises(PembukaanGandaError, match="sudah dibuka"):
        open_test.run(table_path(env), env, dry_run=False, n_boot=N_BOOT)
    assert calls == []
    assert (env / "outputs" / "test_run.json").read_text(encoding="utf-8") == first_output


def test_write_guard_is_exclusive(tmp_path):
    guard = tmp_path / "outputs" / "TEST_OPENED.json"
    open_test.write_guard(guard, {"opened_at": "sekarang"})
    with pytest.raises(PembukaanGandaError):
        open_test.write_guard(guard, {"opened_at": "lagi"})
    assert json.loads(guard.read_text(encoding="utf-8"))["opened_at"] == "sekarang"


def test_frozen_model_and_threshold_are_used_without_refit_or_rethreshold(env, monkeypatch):
    def boom(*args, **kwargs):
        raise AssertionError("pelatihan terpanggil")

    monkeypatch.setattr(train, "_fit", boom)
    monkeypatch.setattr(Pipeline, "fit", boom)
    threshold_calls = []
    original_choose = evaluate.choose_threshold

    def spy_choose(y, score):
        threshold_calls.append(len(np.asarray(y)))
        return original_choose(y, score)

    monkeypatch.setattr(evaluate, "choose_threshold", spy_choose)
    model_hash, run_hash = sha(env / "models" / "selected_model.joblib"), sha(env / "outputs" / "validation_run.json")

    result, bench, preds, paths = open_test.run(table_path(env), env, dry_run=False, n_boot=N_BOOT)

    frozen_run = json.loads((env / "outputs" / "validation_run.json").read_text(encoding="utf-8"))
    n_val = frozen_run["data"]["val"]["n_rows"]
    assert result["threshold"]["value"] == frozen_run["threshold"]
    assert result["metrics"][frozen_run["selected_model"]]["threshold"] == frozen_run["threshold"]
    # choose_threshold hanya dipanggil pada data VALIDASI (untuk baseline), tidak pada baris test
    assert threshold_calls and all(n == n_val for n in threshold_calls)
    assert n_val != result["summary"]["n_rows"]
    # artefak beku tidak berubah
    assert sha(env / "models" / "selected_model.joblib") == model_hash
    assert sha(env / "outputs" / "validation_run.json") == run_hash


def test_model_row_matches_recomputation_from_saved_predictions(env):
    result, bench, preds, paths = open_test.run(table_path(env), env, dry_run=False, n_boot=N_BOOT)
    saved = pd.read_csv(paths["predictions"])
    threshold = result["threshold"]["value"]
    again = evaluate.compute_metrics(saved["target_7d"], saved["risk_score"], threshold)
    row = pd.read_csv(paths["benchmark_csv"]).set_index("model").loc[result["selected_model"]]
    assert row["ap"] == pytest.approx(again["average_precision"], abs=1e-9)
    for key in ("recall", "precision", "f2"):
        assert row[key] == pytest.approx(again[key], abs=1e-9)
    for key in ("tn", "fp", "fn", "tp"):
        assert row[key] == again[key]
    assert row["ap_ci_low"] <= row["ap_ci_high"]
    assert list(pd.read_csv(paths["benchmark_csv"])["model"]) == [result["selected_model"], *open_test.BASELINE_ORDER]
    assert not any("accuracy" in c.lower() for c in pd.read_csv(paths["benchmark_csv"]).columns)
    # JSON sah (tanpa NaN mentah) dan memuat hash
    text = paths["run_json"].read_text(encoding="utf-8")
    def no_constant(token):
        raise AssertionError(f"JSON memuat konstanta tidak sah: {token}")

    assert json.loads(text, parse_constant=no_constant)["hashes"]["selected_model.joblib"] == sha(env / "models" / "selected_model.joblib")


def test_mismatched_model_blocks_before_guard_is_written(env):
    run_path = env / "outputs" / "validation_run.json"
    run = json.loads(run_path.read_text(encoding="utf-8"))
    selected = run["selected_model"]
    run["candidates"][selected]["metrics"]["average_precision"] += 0.01
    run_path.write_text(json.dumps(run), encoding="utf-8")
    with pytest.raises(ValueError, match="tidak cocok"):
        open_test.run(table_path(env), env, dry_run=False, n_boot=N_BOOT)
    assert not (env / "outputs" / "TEST_OPENED.json").exists()


def test_inconsistent_threshold_in_validation_run_is_rejected(env):
    run_path = env / "outputs" / "validation_run.json"
    run = json.loads(run_path.read_text(encoding="utf-8"))
    run["threshold"] = run["threshold"] + 0.05
    run_path.write_text(json.dumps(run), encoding="utf-8")
    with pytest.raises(ValueError, match="tidak konsisten"):
        open_test.run(table_path(env), env, dry_run=True, n_boot=N_BOOT)


# ---------------------------------------------------------------- baseline: parameter dari train saja

def test_baseline_scores_do_not_read_eval_labels(env):
    table = pd.read_csv(table_path(env), parse_dates=["date"])
    parts = split_by_time(table)
    train_frame, val_frame = parts["train"], parts["val"]
    flipped = val_frame.assign(target_7d=1.0 - val_frame["target_7d"])
    a = open_test.score_baselines(train_frame, val_frame)
    b = open_test.score_baselines(train_frame, flipped)
    assert list(a) == open_test.BASELINE_ORDER
    for name in a:
        np.testing.assert_allclose(a[name], b[name])
    prior = train_frame["target_7d"].mean()
    np.testing.assert_allclose(a["dummy"], prior)
    # parameter berubah bila LABEL TRAIN berubah (artinya benar-benar dipelajari dari train)
    first_cell = train_frame["grid_id"].iloc[0]
    changed = open_test.score_baselines(
        train_frame.assign(target_7d=np.where(train_frame["grid_id"] == first_cell, 1.0, 0.0)), val_frame)
    assert not np.allclose(changed["cell_frequency"], a["cell_frequency"])


def test_baselines_agree_with_baselines_module(env):
    table = pd.read_csv(table_path(env), parse_dates=["date"])
    parts = split_by_time(table)
    train_frame, val_frame = parts["train"], parts["val"]
    got = open_test.score_baselines(train_frame, val_frame)
    np.testing.assert_allclose(got["persistence"], baselines.persistence_scores(train_frame, val_frame)[1])
    np.testing.assert_allclose(got["cell_frequency"], baselines.cell_frequency_scores(train_frame, val_frame)[1])
    np.testing.assert_allclose(got["cell_frequency_plus_persistence"],
                               baselines.rank_average_scores(train_frame, val_frame)[1])


# ---------------------------------------------------------------- precision@k / recall@k per tanggal

def test_topk_expected_hits_by_hand_with_ties():
    # skor [.9,.5,.5,.5,.1], y [0,1,0,0,1], k=2: .9 (y=0) lalu satu dari tiga seri .5 (1 positif dari 3) -> 1/3
    hits, k = open_test.topk_expected_hits([0.9, 0.5, 0.5, 0.5, 0.1], [0, 1, 0, 0, 1], 2)
    assert k == 2 and hits == pytest.approx(1 / 3)
    # tanpa seri di batas
    hits, k = open_test.topk_expected_hits([0.9, 0.8, 0.1], [1, 0, 1], 2)
    assert hits == pytest.approx(1.0) and k == 2
    # k lebih besar dari jumlah sel -> k efektif = jumlah sel
    hits, k = open_test.topk_expected_hits([0.2, 0.7], [1, 0], 10)
    assert k == 2 and hits == pytest.approx(1.0)


def test_topk_is_independent_of_row_order():
    rng = np.random.default_rng(0)
    score = np.round(rng.random(30), 1)                 # banyak seri
    y = (rng.random(30) < 0.3).astype(int)
    base = open_test.topk_expected_hits(score, y, 10)
    perm = rng.permutation(30)
    assert open_test.topk_expected_hits(score[perm], y[perm], 10) == pytest.approx(base)


def test_precision_recall_at_k_by_hand_and_dates_without_positives():
    dates = pd.to_datetime(["2025-01-01"] * 4 + ["2025-01-02"] * 4 + ["2025-01-03"] * 4)
    score = [0.9, 0.7, 0.3, 0.1,   0.8, 0.6, 0.5, 0.2,   0.9, 0.8, 0.7, 0.6]
    y = [1, 0, 1, 0,               0, 1, 0, 0,             0, 0, 0, 0]
    got = open_test.precision_recall_at_k(dates, score, y, k=2)
    # tanggal 1: top2 = {.9(y1), .7(y0)} -> hits 1 ; positif 2 -> p=.5, r=.5
    # tanggal 2: top2 = {.8(y0), .6(y1)} -> hits 1 ; positif 1 -> p=.5, r=1
    # tanggal 3: tanpa positif -> p=0, recall tidak dihitung
    assert got["precision_at_2"] == pytest.approx((0.5 + 0.5 + 0.0) / 3)
    assert got["recall_at_2"] == pytest.approx((0.5 + 1.0) / 2)
    assert got["n_dates"] == 3 and got["n_dates_with_positive"] == 2


def test_partial_dates_excluded_from_main_value_but_kept_in_all_dates():
    # 2 tanggal lengkap (4 sel) + 1 tanggal sebagian (2 sel, semuanya positif: efek label t+1..t+7 menyentuh hari FIRMS kosong)
    dates = pd.to_datetime(["2025-01-01"] * 4 + ["2025-01-02"] * 4 + ["2025-01-03"] * 2)
    score = [0.9, 0.7, 0.3, 0.1,   0.8, 0.6, 0.5, 0.2,   0.5, 0.4]
    y = [1, 0, 1, 0,               0, 1, 0, 0,             1, 1]
    full = open_test.precision_recall_at_k(dates, score, y, k=2, min_cells=4)
    everyone = open_test.precision_recall_at_k(dates, score, y, k=2)
    assert full["precision_at_2"] == pytest.approx(0.5) and full["recall_at_2"] == pytest.approx(0.75)
    assert full["n_dates"] == 2 and full["n_dates_skipped_partial"] == 1
    assert everyone["precision_at_2"] == pytest.approx((0.5 + 0.5 + 1.0) / 3)
    assert everyone["n_dates"] == 3 and everyone["n_dates_skipped_partial"] == 0


def test_constant_score_gives_prevalence_on_full_dates_even_with_partial_positive_only_dates():
    # Skor konstan (dummy) harus ~ prevalensi tanggal lengkap; tanggal parsial semua-positif tidak boleh menaikkannya.
    n_cells = 20
    full_dates = pd.date_range("2025-01-01", periods=30)
    rng = np.random.default_rng(0)
    rows = [(d, c, int(rng.random() < 0.1)) for d in full_dates for c in range(n_cells)]
    rows += [(pd.Timestamp("2025-03-01") + pd.Timedelta(days=i), c, 1) for i in range(10) for c in range(2)]
    frame = pd.DataFrame(rows, columns=["date", "cell", "y"])
    flat = np.full(len(frame), 0.3)
    main = open_test.precision_recall_at_k(frame["date"], flat, frame["y"], k=10, min_cells=n_cells)
    inflated = open_test.precision_recall_at_k(frame["date"], flat, frame["y"], k=10)
    full_rate = frame[frame["date"] < pd.Timestamp("2025-03-01")]["y"].mean()
    assert main["precision_at_10"] == pytest.approx(full_rate)
    assert inflated["precision_at_10"] > main["precision_at_10"] + 0.1


# Data kecil dipakai bersama untuk poin kurva k, AP tanggal lengkap, dan cakupan label:
# d1 (4 sel lengkap), d2 (4 sel lengkap), d3 (2 sel saja; sisanya NaN dan dibuang; semuanya positif)
CURVE_DATES = pd.to_datetime(["2025-01-01"] * 4 + ["2025-01-02"] * 4 + ["2025-01-03"] * 2)
CURVE_SCORE = [0.9, 0.7, 0.3, 0.1,   0.8, 0.6, 0.5, 0.2,   0.5, 0.4]
CURVE_Y = [1, 0, 1, 0,               0, 1, 0, 0,             1, 1]


@pytest.mark.parametrize("k, p_full, r_full, p_all, r_all", [
    # k=1: d1 hits 1 (p 1, r .5); d2 hits 0; d3 hits 1 (p 1, r .5)
    (1, 0.5, 0.25, 2 / 3, 1 / 3),
    # k=2: d1 hits 1 (p .5, r .5); d2 hits 1 (p .5, r 1); d3 hits 2 (p 1, r 1)
    (2, 0.5, 0.75, 2 / 3, 5 / 6),
    # k=3: d1 hits 2 (p 2/3, r 1); d2 hits 1 (p 1/3, r 1); d3 k efektif 2, hits 2 (p 1, r 1)
    (3, 0.5, 1.0, 2 / 3, 1.0),
])
def test_curve_values_by_hand_complete_and_all_dates(k, p_full, r_full, p_all, r_all):
    full = open_test.precision_recall_at_k(CURVE_DATES, CURVE_SCORE, CURVE_Y, k=k, min_cells=4)
    every = open_test.precision_recall_at_k(CURVE_DATES, CURVE_SCORE, CURVE_Y, k=k)
    assert full[f"precision_at_{k}"] == pytest.approx(p_full)
    assert full[f"recall_at_{k}"] == pytest.approx(r_full)
    assert every[f"precision_at_{k}"] == pytest.approx(p_all)
    assert every[f"recall_at_{k}"] == pytest.approx(r_all)
    assert full["n_dates"] == 2 and every["n_dates"] == 3


def test_k_values_are_fixed_and_k10_is_primary():
    assert open_test.K_VALUES == (5, 10, 20, 30)
    assert open_test.TOP_K == 10


def test_ap_on_complete_dates_by_hand():
    # tanggal lengkap = d1 dan d2 (4 sel); d3 hanya 2 sel.
    dates = CURVE_DATES
    mask = open_test.complete_date_mask(dates, 4)
    assert mask.tolist() == [True] * 8 + [False] * 2
    # urut skor turun, hanya d1+d2: .9(1) .8(0) .7(0) .6(1) .5(0) .3(1) .2(0) .1(0)
    # AP = (1/1 + 2/4 + 3/6) / 3 = 2/3
    assert open_test.ap_on_mask(CURVE_Y, CURVE_SCORE, mask) == pytest.approx(2 / 3)
    # AP semua baris (ada seri skor .5 antara d2 dan d3) berbeda dari AP subset tanggal lengkap
    from sklearn.metrics import average_precision_score
    assert average_precision_score(CURVE_Y, CURVE_SCORE) != pytest.approx(2 / 3)
    # tanpa positif / subset kosong -> NaN
    assert np.isnan(open_test.ap_on_mask([0, 0, 0], [0.1, 0.2, 0.3], [True, True, True]))
    assert np.isnan(open_test.ap_on_mask([1, 0], [0.1, 0.2], [False, False]))


def test_ap_on_mask_with_all_true_equals_plain_ap():
    from sklearn.metrics import average_precision_score
    mask = np.ones(len(CURVE_Y), dtype=bool)
    assert open_test.ap_on_mask(CURVE_Y, CURVE_SCORE, mask) == pytest.approx(average_precision_score(CURVE_Y, CURVE_SCORE))


def test_label_coverage_by_hand():
    cov = open_test.label_coverage(CURVE_DATES, CURVE_Y, n_cells=4)
    assert cov["n_dates"] == 3 and cov["n_dates_complete"] == 2 and cov["n_dates_incomplete"] == 1
    assert cov["n_rows"] == 10 and cov["n_rows_in_incomplete_dates"] == 2
    assert cov["pct_rows_in_incomplete_dates"] == pytest.approx(20.0)
    assert cov["n_positive"] == 5 and cov["n_positive_in_incomplete_dates"] == 2
    assert cov["pct_positive_in_incomplete_dates"] == pytest.approx(40.0)
    assert cov["positive_rate_complete_dates"] == pytest.approx(3 / 8)
    assert cov["positive_rate_incomplete_dates"] == pytest.approx(1.0)


def test_label_coverage_when_all_dates_complete_or_no_positive():
    dates = pd.to_datetime(["2025-01-01"] * 2 + ["2025-01-02"] * 2)
    cov = open_test.label_coverage(dates, [1, 0, 0, 0], n_cells=2)
    assert cov["n_dates_incomplete"] == 0 and cov["n_positive_in_incomplete_dates"] == 0
    assert cov["pct_positive_in_incomplete_dates"] == 0.0 and np.isnan(cov["positive_rate_incomplete_dates"])
    none = open_test.label_coverage(dates, [0, 0, 0, 0], n_cells=2)
    assert np.isnan(none["pct_positive_in_incomplete_dates"])


def test_curve_ap_complete_and_coverage_in_outputs(env):
    # Buat tanggal test tidak lengkap: buang (NaN) label NEGATIF tiga sel pada 5 tanggal Maret 2025.
    csv = table_path(env)
    table = pd.read_csv(csv, parse_dates=["date"])
    cells = sorted(table["grid_id"].unique())[:3]
    hit = (table["date"].between("2025-03-01", "2025-03-05") & table["grid_id"].isin(cells)
           & (table["target_7d"] == 0))
    assert hit.sum() > 0
    table.loc[hit, "target_7d"] = np.nan
    table.to_csv(csv, index=False)

    result, bench, preds, paths = open_test.run(csv, env, dry_run=False, n_boot=N_BOOT)

    # cakupan label dihitung ulang dari berkas prediksi tersimpan
    saved = pd.read_csv(paths["predictions"], parse_dates=["date"])
    n_cells = saved["grid_id"].nunique()
    per_date = saved.groupby("date")["grid_id"].transform("size")
    incomplete = per_date < n_cells
    cov = result["label_coverage"]
    assert cov["n_dates_incomplete"] == saved.loc[incomplete, "date"].nunique() > 0
    assert cov["n_rows_in_incomplete_dates"] == int(incomplete.sum())
    assert cov["n_positive_in_incomplete_dates"] == int(saved.loc[incomplete, "target_7d"].sum())
    assert cov["pct_positive_in_incomplete_dates"] == pytest.approx(
        100 * saved.loc[incomplete, "target_7d"].sum() / saved["target_7d"].sum())

    # kolom benchmark: AP tanggal lengkap + kurva k, untuk model dan semua baseline
    assert list(bench["model"]) == [result["selected_model"], *open_test.BASELINE_ORDER]
    for k in open_test.K_VALUES:
        for kind in ("precision", "recall"):
            for suffix in ("", "_all_dates"):
                assert f"{kind}_at_{k}{suffix}" in bench.columns
    assert bench["ap_tanggal_lengkap"].notna().all()
    from sklearn.metrics import average_precision_score
    complete = saved[~incomplete]
    model_row = bench.set_index("model").loc[result["selected_model"]]
    assert model_row["ap_tanggal_lengkap"] == pytest.approx(
        average_precision_score(complete["target_7d"], complete["risk_score"]), abs=1e-9)
    assert model_row["ap"] == pytest.approx(average_precision_score(saved["target_7d"], saved["risk_score"]), abs=1e-9)
    # metrik utama = ap_tanggal_lengkap, dengan CI bootstrap antar-tanggal pada subset tanggal lengkap
    main = result["metrik_utama"]
    assert open_test.MAIN_METRIC == main["nama"] == "ap_tanggal_lengkap"
    assert main["model"] == result["selected_model"]
    assert main["nilai"] == pytest.approx(model_row["ap_tanggal_lengkap"])
    expected_ci = open_test.bootstrap_ap_ci(complete["date"].to_numpy(), complete["target_7d"].to_numpy(),
                                            complete["risk_score"].to_numpy(), n_boot=N_BOOT, seed=42)
    assert main["ci95_low"] == pytest.approx(expected_ci["ap_ci_low"], abs=1e-9)
    assert main["ci95_high"] == pytest.approx(expected_ci["ap_ci_high"], abs=1e-9)
    assert model_row["ap_tanggal_lengkap_ci_low"] == pytest.approx(main["ci95_low"])
    assert model_row["ap_tanggal_lengkap_ci_high"] == pytest.approx(main["ci95_high"])
    assert main["bootstrap"]["n_dates"] == complete["date"].nunique() and main["bootstrap"]["seed"] == 42
    assert (main["ci95_low"], main["ci95_high"]) != (result["bootstrap"]["ap_ci_low"], result["bootstrap"]["ap_ci_high"])
    # AP semua baris tetap ada sebagai pendukung, dengan catatan optimis
    support = main["pendukung_ap_semua_baris"]
    assert support["nilai"] == pytest.approx(model_row["ap"])
    assert "optimis" in support["catatan"] and "tidak merekam" in support["catatan"]
    assert result["bootstrap"]["ap_ci_low"] == pytest.approx(model_row["ap_ci_low"])
    # baseline tidak punya CI; kolom CI utama hanya terisi di baris model
    assert bench.loc[bench["model"] != result["selected_model"], "ap_tanggal_lengkap_ci_low"].isna().all()
    # JSON ditulis ke berkas dan memuat kunci metrik_utama
    saved_json = json.loads(paths["run_json"].read_text(encoding="utf-8"))
    assert saved_json["metrik_utama"]["nama"] == "ap_tanggal_lengkap"
    assert saved_json["metrik_utama"]["ci95_low"] == pytest.approx(main["ci95_low"])
    assert "23 November 2026" in saved_json["metrics_note"]
    # ringkasan terminal: metrik utama paling atas (setelah spanduk mode), AP semua baris sebagai pendukung
    lines = open_test.format_summary(result, bench, paths).splitlines()
    assert lines[1].startswith("METRIK UTAMA - ap_tanggal_lengkap")
    assert lines[2].startswith("Pendukung - AP semua baris")
    # k = 10 utama konsisten antara JSON dan CSV; JSON memuat semua k
    by_k = result["metrics"][result["selected_model"]]["by_k"]
    assert sorted(by_k, key=int) == ["5", "10", "20", "30"]
    assert by_k["10"]["precision"] == pytest.approx(model_row["precision_at_10"])
    assert by_k["10"]["recall_all_dates"] == pytest.approx(model_row["recall_at_10_all_dates"])
    # tanggal semua > tanggal lengkap pada hitungan tanggal
    assert by_k["10"]["n_dates_all"] == by_k["10"]["n_dates"] + cov["n_dates_incomplete"]


def test_no_full_dates_gives_nan_not_error():
    got = open_test.precision_recall_at_k(pd.to_datetime(["2025-01-01"] * 2), [0.1, 0.2], [1, 1], k=2, min_cells=5)
    assert np.isnan(got["precision_at_2"]) and got["n_dates"] == 0


def test_recall_at_k_is_nan_when_no_positive_dates():
    got = open_test.precision_recall_at_k(pd.to_datetime(["2025-01-01"] * 3), [0.1, 0.2, 0.3], [0, 0, 0], k=2)
    assert np.isnan(got["recall_at_2"]) and got["precision_at_2"] == 0.0


# ---------------------------------------------------------------- bootstrap antar-tanggal

def make_blocks(n_dates=40, per_date=10, seed=0):
    rng = np.random.default_rng(seed)
    dates = np.repeat(pd.date_range("2025-01-01", periods=n_dates), per_date)
    y = (rng.random(len(dates)) < 0.3).astype(int)
    score = np.clip(0.5 * y + rng.random(len(dates)) * 0.7, 0, 1)
    return dates, y, score


def test_bootstrap_is_reproducible_and_seed_dependent():
    dates, y, score = make_blocks()
    a = open_test.bootstrap_ap_ci(dates, y, score, n_boot=60, seed=42)
    b = open_test.bootstrap_ap_ci(dates, y, score, n_boot=60, seed=42)
    c = open_test.bootstrap_ap_ci(dates, y, score, n_boot=60, seed=7)
    assert a == b
    assert (a["ap_ci_low"], a["ap_ci_high"]) != (c["ap_ci_low"], c["ap_ci_high"])
    assert 0 <= a["ap_ci_low"] <= a["ap_ci_high"] <= 1
    assert a["n_boot"] == 60 and a["seed"] == 42 and a["level"] == 0.95
    assert open_test.N_BOOT == 1000 and open_test.BOOT_SEED == 42


def test_bootstrap_resamples_whole_dates(monkeypatch):
    n_dates, per_date = 25, 8
    dates, y, score = make_blocks(n_dates, per_date)
    marker = np.repeat(np.arange(n_dates), per_date).astype(float)       # skor = indeks tanggal
    y[::per_date] = 1                                                      # tiap tanggal punya positif
    seen = []

    def spy_ap(y_boot, s_boot):
        seen.append(np.asarray(s_boot).copy())
        return 0.5

    monkeypatch.setattr(open_test, "average_precision_score", spy_ap)
    open_test.bootstrap_ap_ci(dates, y, marker, n_boot=20, seed=1)
    assert len(seen) == 20
    for s in seen:
        assert len(s) == n_dates * per_date
        counts = np.bincount(s.astype(int), minlength=n_dates)
        assert (counts % per_date == 0).all()                              # blok tanggal utuh, bukan baris acak
    assert any((np.bincount(s.astype(int), minlength=n_dates) > per_date).any() for s in seen)


def test_bootstrap_skips_replicates_without_positives():
    dates = np.repeat(pd.date_range("2025-01-01", periods=5), 2)
    y = np.array([1, 0] + [0] * 8)
    score = np.linspace(0.1, 0.9, 10)
    got = open_test.bootstrap_ap_ci(dates, y, score, n_boot=200, seed=3)
    assert 0 < got["n_boot_valid"] < 200 and not np.isnan(got["ap_ci_low"])


# ---------------------------------------------------------------- aturan sumber dan CLI

def test_cli_has_only_dry_run_and_no_force():
    parser = open_test.build_parser()
    assert parser.parse_args([]).dry_run is False
    assert parser.parse_args(["--dry-run"]).dry_run is True
    for bad in (["--force"], ["--table", "x"], ["--out-root", "x"]):
        with pytest.raises(SystemExit):
            parser.parse_args(bad)


def test_main_exits_with_message_when_already_opened(tmp_path, monkeypatch, capsys):
    def refuse(**kwargs):
        raise PembukaanGandaError("Test 2025 sudah dibuka (uji).")

    monkeypatch.setattr(open_test, "run", refuse)
    with pytest.raises(SystemExit) as info:
        open_test.main([])
    assert info.value.code == 1
    assert "sudah dibuka" in capsys.readouterr().err


def test_source_rules():
    source = Path(open_test.__file__).read_text(encoding="utf-8")
    assert "fillna(0)" not in source
    assert "accuracy" not in source.lower()
    assert 'add_argument("--force"' not in source
    assert ".fit(" not in source and "_fit(" not in source                 # tidak ada pelatihan
    assert "GUARD_NAME" in source and "TEST_OPENED.json" in source
    assert "load_train_val_table" in source
    assert "choose_threshold(" in source
    # choose_threshold hanya dipakai pada data validasi
    assert source.count("choose_threshold(") == 1 and "choose_threshold(y_val" in source
