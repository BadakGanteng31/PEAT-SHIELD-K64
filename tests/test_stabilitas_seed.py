"""Uji src/stabilitas_seed.py (D13). Data buatan kecil; tidak memakai data asli dan tidak menyentuh test 2025."""
import numpy as np
import pandas as pd
import pytest

from src import stabilitas_seed as ss
from src import train
from src.split import TEST_START, VAL_END
from test_train import make_table


def frame_mini(n_sel=12, n_tanggal=2):
    tanggal = pd.date_range("2024-03-01", periods=n_tanggal)
    return pd.DataFrame({"date": np.repeat(tanggal, n_sel),
                         "grid_id": [f"riau_{i:02d}_01" for i in range(n_sel)] * n_tanggal})


def test_peringkat_harian_dan_seri_dengan_grid_id():
    f = frame_mini(4, 1)
    skor = [0.5, 0.9, 0.5, 0.5]
    assert list(ss.peringkat_harian(f, skor)) == [2, 1, 3, 4]       # seri .5 diurutkan menurut grid_id


def test_kategori_dari_peringkat_batas_10_dan_30():
    assert list(ss.kategori_dari_peringkat([1, 10, 11, 30, 31])) == ["tinggi", "tinggi", "sedang", "sedang", "rendah"]


def test_bandingkan_dua_skor_dengan_tangan():
    f = frame_mini(12, 2)
    a = np.tile(np.arange(12, 0, -1.0), 2)                 # tanggal 1 dan 2: peringkat = 1..12
    b = a.copy()
    b[:12] = np.array([12, 11, 10, 9, 8, 7, 6, 5, 4, 3, 1, 2], dtype=float)   # tanggal 1: peringkat 11 dan 12 ditukar
    top10, sama_peringkat, sama_kategori = ss.bandingkan_dua_skor(f, a, b)
    assert top10 == pytest.approx(1.0)                      # top-10 tetap sama di kedua tanggal
    assert sama_peringkat == pytest.approx(100 * 22 / 24)   # 2 dari 24 sel-hari berbeda peringkat
    assert sama_kategori == pytest.approx(100.0)            # keduanya tetap 'sedang'
    c = a.copy()
    c[:12] = np.array([1, 12, 11, 10, 9, 8, 7, 6, 5, 4, 3, 2], dtype=float)   # tanggal 1: sel peringkat-1 jatuh ke 12
    top10, sama_peringkat, sama_kategori = ss.bandingkan_dua_skor(f, a, c)
    assert top10 == pytest.approx((0.9 + 1.0) / 2)          # satu sel top-10 diganti di tanggal 1
    assert sama_kategori < 100.0


def test_eksperimen_hanya_memakai_train_dan_val_serta_reproduktibel(tmp_path, monkeypatch):
    tabel = make_table(seed=3, n_grids=12)
    csv = tmp_path / "model_table.csv"
    tabel.to_csv(csv, index=False)
    tanggal_terbesar = []
    asli = train._score

    def spy(pipeline, frame, features):
        tanggal_terbesar.append(frame["date"].max())
        return asli(pipeline, frame, features)

    monkeypatch.setattr(train, "_score", spy)
    hasil = ss.jalankan(csv, seeds=(42, 7, 123), n_estimators=10, n_jobs=1)
    assert all(t <= VAL_END and t < TEST_START for t in tanggal_terbesar)          # tidak ada baris 2025
    assert list(hasil.columns) == ss.COLUMNS
    assert (hasil["jenis"] == "seed").sum() == 3 and (hasil["jenis"] == "pasangan").sum() == 3
    assert hasil.loc[hasil["jenis"] == "seed", "seed_a"].tolist() == [42, 7, 123]
    pas = hasil[hasil["jenis"] == "pasangan"]
    assert pas["tumpang_tindih_top10_rata2"].between(0, 1).all()
    assert pas["persen_peringkat_sama"].between(0, 100).all() and pas["persen_kategori_sama"].between(0, 100).all()
    ulang = ss.jalankan(csv, seeds=(42, 7, 123), n_estimators=10, n_jobs=1)
    pd.testing.assert_frame_equal(hasil, ulang)                                    # seed tetap -> hasil sama


def test_ringkas_dan_aturan_sumber():
    hasil = pd.DataFrame([
        {"jenis": "seed", "seed_a": 1, "ap_val_semua_baris": 0.3, "ap_val_tanggal_lengkap": 0.2},
        {"jenis": "seed", "seed_a": 2, "ap_val_semua_baris": 0.4, "ap_val_tanggal_lengkap": 0.3},
        {"jenis": "pasangan", "seed_a": 1, "seed_b": 2, "tumpang_tindih_top10_rata2": 0.8,
         "persen_peringkat_sama": 10.0, "persen_kategori_sama": 90.0}], columns=ss.COLUMNS)
    r = ss.ringkas(hasil)
    assert r["n_seed"] == 2 and r["n_pasangan"] == 1 and r["ap_semua_min_max"] == (0.3, 0.4)
    from pathlib import Path
    sumber = Path(ss.__file__).read_text(encoding="utf-8")
    assert "fillna(0)" not in sumber and "load_train_val_table" in sumber and 'parts["test"]' not in sumber
