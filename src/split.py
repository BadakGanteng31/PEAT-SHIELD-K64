"""Pembagian data berdasarkan waktu, dengan embargo 7 hari.

Label target_7d pada tanggal t memakai hotspot pada t+1..t+7. Karena itu baris train pada
25-31 Desember 2023 memuat "jawaban" dari periode validasi; baris itu dibuang (embargo).
Hal yang sama berlaku di batas validasi -> test.

Periode (tanggal observasi t):
    train : 2019-01-01 .. 2023-12-24   (2023-12-25..31 tidak dipakai)
    val   : 2024-01-01 .. 2024-12-24   (2024-12-25..31 tidak dipakai)
    test  : 2025-01-01 .. 2025-12-31   (7 hari terakhir otomatis terbuang: target_7d NaN)

Fitur boleh memakai data masa lalu lintas-periode (misalnya hujan 7 hari terakhir pada
2 Januari 2024 memakai data akhir Desember 2023): itu data yang sudah ada pada hari t,
bukan kebocoran.

Modul ini hanya membagi tabel. Test 2025 hanya boleh dibuka sekali (aturan proyek).
"""
import pandas as pd

TRAIN_START = pd.Timestamp("2019-01-01")
TRAIN_END = pd.Timestamp("2023-12-24")
VAL_START = pd.Timestamp("2024-01-01")
VAL_END = pd.Timestamp("2024-12-24")
TEST_START = pd.Timestamp("2025-01-01")
TEST_END = pd.Timestamp("2025-12-31")
EMBARGO_DAYS = 7

PERIODS = {
    "train": (TRAIN_START, TRAIN_END),
    "val": (VAL_START, VAL_END),
    "test": (TEST_START, TEST_END),
}
TARGET_COL = "target_7d"


def split_by_time(model_table):
    """Bagi model_table menjadi {"train", "val", "test"} (DataFrame).

    Baris dengan target_7d NaN dibuang di semua bagian. Kolom `date` harus bertipe datetime.
    Memanggil assert_no_leakage sebelum mengembalikan hasil.
    """
    missing = [c for c in ("date", TARGET_COL) if c not in model_table.columns]
    if missing:
        raise ValueError(f"Kolom wajib hilang: {missing}")
    if not pd.api.types.is_datetime64_any_dtype(model_table["date"]):
        raise TypeError(
            f"Kolom date harus bertipe datetime, bukan {model_table['date'].dtype}. "
            "Ubah dengan pd.to_datetime sebelum split."
        )

    known = model_table[model_table[TARGET_COL].notna()]
    parts = {}
    for name, (start, end) in PERIODS.items():
        in_period = (known["date"] >= start) & (known["date"] <= end)
        parts[name] = known[in_period].copy()
    assert_no_leakage(parts)
    return parts


def assert_no_leakage(parts, embargo_days=EMBARGO_DAYS):
    """Gagal keras (ValueError) bila periode tumpang tindih atau embargo kurang.

    `parts`: dict nama -> DataFrame berkolom `date`, dalam urutan waktu (train, val, test).
    Untuk setiap pasangan berurutan harus berlaku
        max(date periode awal) + embargo_days < min(date periode berikutnya).
    Tidak boleh ada tanggal yang sama di dua periode mana pun. Periode kosong dilewati.
    """
    names = [name for name, frame in parts.items() if len(frame) > 0]
    dates = {name: pd.to_datetime(parts[name]["date"]) for name in names}

    for i, left in enumerate(names):
        for right in names[i + 1:]:
            shared = set(dates[left].unique()) & set(dates[right].unique())
            if shared:
                raise ValueError(
                    f"Tumpang tindih tanggal antara {left} dan {right}: "
                    f"{len(shared)} tanggal sama, mulai {min(shared).date()}."
                )

    for left, right in zip(names, names[1:]):
        left_end = dates[left].max()
        right_start = dates[right].min()
        if left_end + pd.Timedelta(days=embargo_days) >= right_start:
            raise ValueError(
                f"Embargo kurang: {left} berakhir {left_end.date()} dan {right} mulai "
                f"{right_start.date()}; jaraknya harus lebih dari {embargo_days} hari "
                f"(label t+1..t+7 {left} menyentuh {right})."
            )
