"""Uji src/split.py. Data buatan kecil, bukan data asli."""
import numpy as np
import pandas as pd
import pytest

from src import split
from src.split import assert_no_leakage, split_by_time


def day_range(start, end):
    return pd.date_range(start, end, freq="D")


def make_table():
    """2 grid; tanggal 2023-12-01..2025-01-15 harian, ditambah baris di 2018, 2025 tengah, dan akhir 2025."""
    dates = list(day_range("2023-12-01", "2025-01-15"))
    dates += list(day_range("2025-03-01", "2025-03-10"))
    dates += list(day_range("2025-12-25", "2025-12-31"))
    dates += [pd.Timestamp("2018-12-31")]                  # sebelum train, harus dibuang
    rows = []
    for grid_id in ("a", "b"):
        for d in dates:
            rows.append({"date": d, "grid_id": grid_id, "target_7d": float(d.day % 2)})
    table = pd.DataFrame(rows)
    # Target NaN di tiap periode (harus terbuang) dan 7 hari terakhir 2025 tanpa label.
    nan_dates = ["2023-12-10", "2024-06-15", "2025-01-05"] + [str(d.date()) for d in day_range("2025-12-25", "2025-12-31")]
    table.loc[table["date"].isin(pd.to_datetime(nan_dates)), "target_7d"] = np.nan
    return table


@pytest.fixture
def parts():
    return split_by_time(make_table())


def test_date_bounds_of_each_part(parts):
    train, val, test = parts["train"], parts["val"], parts["test"]
    assert set(parts) == {"train", "val", "test"}
    assert train["date"].min() == pd.Timestamp("2023-12-01")   # data mulai 2023-12-01; 2018 terbuang
    assert train["date"].max() == pd.Timestamp("2023-12-24")
    assert val["date"].min() == pd.Timestamp("2024-01-01")
    assert val["date"].max() == pd.Timestamp("2024-12-24")
    assert test["date"].min() == pd.Timestamp("2025-01-01")
    assert test["date"].max() == pd.Timestamp("2025-03-10")    # akhir 2025 semuanya NaN -> terbuang


def test_embargo_rows_in_neither_train_nor_val(parts):
    embargo = pd.concat([day_range("2023-12-25", "2023-12-31").to_series(),
                         day_range("2024-12-25", "2024-12-31").to_series()])
    for name in ("train", "val", "test"):
        assert not parts[name]["date"].isin(embargo).any(), name


def test_rows_with_nan_target_dropped_everywhere(parts):
    for name, frame in parts.items():
        assert frame["target_7d"].notna().all(), name
    assert not parts["train"]["date"].eq(pd.Timestamp("2023-12-10")).any()
    assert not parts["val"]["date"].eq(pd.Timestamp("2024-06-15")).any()
    assert not parts["test"]["date"].eq(pd.Timestamp("2025-01-05")).any()
    # 7 hari terakhir 2025 (target NaN) tidak ada di test
    assert not parts["test"]["date"].ge(pd.Timestamp("2025-12-25")).any()


def test_row_counts_by_hand(parts):
    # train: 2023-12-01..24 = 24 hari, minus 12-10 (NaN) = 23 hari x 2 grid
    assert len(parts["train"]) == 23 * 2
    # val: 2024-01-01..12-24 = 366 - 7 = 359 hari (2024 kabisat), minus 06-15 = 358 x 2 grid
    assert len(parts["val"]) == 358 * 2
    # test: 2025-01-01..01-15 = 15 hari minus 01-05 = 14, ditambah 2025-03-01..10 = 10 -> 24 x 2 grid
    assert len(parts["test"]) == 24 * 2


def test_no_date_in_two_parts(parts):
    d = {name: set(frame["date"]) for name, frame in parts.items()}
    assert not d["train"] & d["val"]
    assert not d["val"] & d["test"]
    assert not d["train"] & d["test"]


def test_input_table_not_modified():
    table = make_table()
    before = table.copy()
    split_by_time(table)
    pd.testing.assert_frame_equal(table, before)


def test_date_must_be_datetime():
    table = make_table()
    table["date"] = table["date"].dt.strftime("%Y-%m-%d")
    with pytest.raises(TypeError, match="datetime"):
        split_by_time(table)


def test_missing_columns_raise():
    with pytest.raises(ValueError, match="target_7d"):
        split_by_time(make_table().drop(columns="target_7d"))


def frames(train_end, val_start, val_end="2024-06-01", test_start="2025-01-01"):
    return {
        "train": pd.DataFrame({"date": day_range("2023-12-01", train_end)}),
        "val": pd.DataFrame({"date": day_range(val_start, val_end)}),
        "test": pd.DataFrame({"date": day_range(test_start, "2025-01-10")}),
    }


def test_assert_no_leakage_passes_with_enough_embargo():
    assert_no_leakage(frames("2023-12-24", "2024-01-01"))   # 12-24 + 7 = 12-31 < 01-01


def test_assert_no_leakage_raises_when_embargo_too_short():
    with pytest.raises(ValueError, match="Embargo kurang"):
        assert_no_leakage(frames("2023-12-25", "2024-01-01"))   # 12-25 + 7 = 01-01, tidak < 01-01
    with pytest.raises(ValueError, match="Embargo kurang"):
        assert_no_leakage(frames("2023-12-31", "2024-01-01"))   # tanpa embargo sama sekali
    with pytest.raises(ValueError, match="Embargo kurang"):
        assert_no_leakage(frames("2023-12-24", "2024-01-01"), embargo_days=8)  # batas tepat


def test_assert_no_leakage_raises_on_overlap():
    with pytest.raises(ValueError, match="Tumpang tindih"):
        assert_no_leakage(frames("2023-12-31", "2023-12-31"))


def test_assert_no_leakage_checks_val_to_test_pair():
    bad = frames("2023-12-24", "2024-01-01", val_end="2024-12-28", test_start="2025-01-01")
    with pytest.raises(ValueError, match="val"):
        assert_no_leakage(bad)


def test_assert_no_leakage_skips_empty_part():
    parts = frames("2023-12-24", "2024-01-01")
    parts["val"] = parts["val"].iloc[0:0]
    assert_no_leakage(parts)


def test_split_by_time_calls_leakage_check(monkeypatch):
    called = []
    monkeypatch.setattr(split, "assert_no_leakage", lambda parts, *a, **k: called.append(parts))
    split_by_time(make_table())
    assert len(called) == 1
