"""Eksperimen stabilitas skor antar seed model (D13). HANYA train 2019-2023 dan validasi 2024.

Melatih xgb_d5 (konfigurasi src/train.py) dengan beberapa seed (termasuk 42), lalu mengukur:
- AP validasi (semua baris dan tanggal berlabel lengkap) per seed;
- untuk tiap pasangan seed, pada tanggal validasi berlabel lengkap: rata-rata tumpang tindih top-10 harian,
  persentase peringkat sel-hari yang sama, dan persentase kategori (tinggi/sedang/rendah) yang sama.

Test 2025 TIDAK dibaca: tabel dibaca dengan train.load_train_val_table (baris >= 2025-01-01 dibuang sejak chunk
pertama) dan hanya parts["train"] dan parts["val"] yang dipakai. Skor adalah skor risiko, bukan probabilitas.

Keluaran: outputs/stabilitas_seed.csv

Pemakaian:  python -m src.stabilitas_seed
"""
import itertools
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

from src import train
from src.config import ROOT
from src.split import split_by_time

SEEDS = (42, 7, 123, 2024, 31337)
TOP_N = 10
BATAS_SEDANG = 30
OUT_PATH = ROOT / "outputs" / "stabilitas_seed.csv"
COLUMNS = ["jenis", "seed_a", "seed_b", "ap_val_semua_baris", "ap_val_tanggal_lengkap",
           "tumpang_tindih_top10_rata2", "persen_peringkat_sama", "persen_kategori_sama"]


def tanggal_lengkap(frame):
    """Baris pada tanggal yang seluruh selnya berlabel (jumlah sel = sel terbanyak per tanggal)."""
    per_tanggal = frame.groupby("date")["grid_id"].transform("size")
    return per_tanggal >= frame["grid_id"].nunique()


def peringkat_harian(frame, skor):
    """Peringkat per tanggal (1 = skor tertinggi; seri -> grid_id menaik) sebagai Series sejajar dengan frame."""
    data = pd.DataFrame({"date": frame["date"].to_numpy(), "grid_id": frame["grid_id"].to_numpy(),
                         "skor": np.asarray(skor, dtype=float)}, index=frame.index)
    urut = data.sort_values(["date", "skor", "grid_id"], ascending=[True, False, True], kind="stable")
    peringkat = urut.groupby("date", sort=False).cumcount() + 1
    return peringkat.reindex(frame.index)


def kategori_dari_peringkat(peringkat):
    p = np.asarray(peringkat)
    return np.where(p <= TOP_N, "tinggi", np.where(p <= BATAS_SEDANG, "sedang", "rendah"))


def bandingkan_dua_skor(frame, skor_a, skor_b):
    """(tumpang tindih top-10 rata-rata per tanggal, % peringkat sama, % kategori sama) pada baris `frame`."""
    pa, pb = peringkat_harian(frame, skor_a), peringkat_harian(frame, skor_b)
    kedua = ((pa <= TOP_N) & (pb <= TOP_N)).groupby(frame["date"]).sum() / TOP_N
    return (float(kedua.mean()), float(100 * (pa == pb).mean()),
            float(100 * (kategori_dari_peringkat(pa) == kategori_dari_peringkat(pb)).mean()))


def jalankan(table_path=train.TABLE_PATH, seeds=SEEDS, n_estimators=None, n_jobs=-1):
    """Latih xgb_d5 per seed di train, nilai di validasi; mengembalikan DataFrame hasil (kolom COLUMNS)."""
    parts = split_by_time(train.load_train_val_table(table_path))
    train_df, val_df = parts["train"], parts["val"]
    del parts                                              # bagian test tidak dipakai
    y_train = train_df[train.TARGET_COL].astype(int).to_numpy()
    spw = train.compute_scale_pos_weight(y_train)
    features = list(train.MODEL_FEATURES)
    y_val = val_df[train.TARGET_COL].astype(int).to_numpy()
    lengkap = tanggal_lengkap(val_df).to_numpy()

    skor, baris = {}, []
    for seed in seeds:
        kandidat = next(c for c in train.make_candidates(spw, n_estimators=n_estimators, n_jobs=n_jobs)
                        if c.name == "xgb_d5")
        kandidat.pipeline.set_params(model__random_state=int(seed))
        train._fit(kandidat.pipeline, train_df, features)
        skor[seed] = train._score(kandidat.pipeline, val_df, features)
        baris.append({"jenis": "seed", "seed_a": seed,
                      "ap_val_semua_baris": float(average_precision_score(y_val, skor[seed])),
                      "ap_val_tanggal_lengkap": float(average_precision_score(y_val[lengkap], skor[seed][lengkap]))})

    val_lengkap = val_df[lengkap]
    for a, b in itertools.combinations(seeds, 2):
        top10, peringkat, kategori = bandingkan_dua_skor(val_lengkap, skor[a][lengkap], skor[b][lengkap])
        baris.append({"jenis": "pasangan", "seed_a": a, "seed_b": b, "tumpang_tindih_top10_rata2": top10,
                      "persen_peringkat_sama": peringkat, "persen_kategori_sama": kategori})
    hasil = pd.DataFrame(baris, columns=COLUMNS)
    hasil[["seed_a", "seed_b"]] = hasil[["seed_a", "seed_b"]].astype("Int64")      # bilangan bulat, kosong tetap kosong
    return hasil


def ringkas(hasil):
    seed = hasil[hasil["jenis"] == "seed"]
    pas = hasil[hasil["jenis"] == "pasangan"]
    return {
        "n_seed": len(seed), "n_pasangan": len(pas),
        "ap_semua_min_max": (seed["ap_val_semua_baris"].min(), seed["ap_val_semua_baris"].max()),
        "ap_lengkap_min_max": (seed["ap_val_tanggal_lengkap"].min(), seed["ap_val_tanggal_lengkap"].max()),
        "top10_rata2_min_max": (pas["tumpang_tindih_top10_rata2"].mean(), pas["tumpang_tindih_top10_rata2"].min(),
                                pas["tumpang_tindih_top10_rata2"].max()),
        "peringkat_sama_rata2_min_max": (pas["persen_peringkat_sama"].mean(), pas["persen_peringkat_sama"].min(),
                                         pas["persen_peringkat_sama"].max()),
        "kategori_sama_rata2_min_max": (pas["persen_kategori_sama"].mean(), pas["persen_kategori_sama"].min(),
                                        pas["persen_kategori_sama"].max()),
    }


def main():
    hasil = jalankan()
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    hasil.to_csv(OUT_PATH, index=False)
    pd.set_option("display.width", 200)
    print(hasil.round(4).to_string(index=False))
    print(ringkas(hasil))
    print(f"Ditulis: {OUT_PATH}")


if __name__ == "__main__":
    main()
