"""Fitur riwayat hotspot (revisi P@10, 28 Nov 2026). Semua fitur di hari t hanya memakai data hari <= t.

Alasan: baseline persistensi dan frekuensi sel hampir menyamai model lama (P@10 test 0,285 vs 0,270),
artinya riwayat hotspot per sel adalah sinyal terkuat dan perlu diberikan ke model dengan lebih lengkap.
Di validasi 2024, menambah 11 fitur ini menaikkan P@10 (tanggal lengkap) LightGBM dari 0,249 ke ~0,30.

Aturan NaN: hari ketika satelit tidak merekam (hotspot_count NaN) TIDAK dianggap 0. Laju (rate) dihitung
sebagai rata-rata hari yang terekam dalam jendela (min_periods = separuh jendela); hari sejak hotspot terakhir
melompati hari NaN.

Fitur yang ditambahkan (nama kolom):
  hs_today               1/0 ada hotspot di hari t (NaN bila tidak terekam)
  hs_count_today_log     log(1 + hotspot_count hari t)
  hs_count_7d_log        log(1 + jumlah deteksi t-6..t), minimal 4 hari terekam
  hs_rate_30d/90d/365d   porsi hari terekam ber-hotspot dalam 30/90/365 hari terakhir
  days_since_hs          hari sejak hotspot terakhir di sel (dibatasi 400; NaN bila belum pernah)
  month_rate_prev_years  porsi hari ber-hotspot di sel pada bulan kalender yang sama, HANYA tahun-tahun sebelumnya
  nb_hotspot_days_prev7  rata-rata hotspot_days_prev7 di 8 sel tetangga (yang ada di panel)
  nb_hs_rate_30d         rata-rata hs_rate_30d di 8 sel tetangga
  region_hs_today        porsi sel panel yang ber-hotspot di hari t
"""
import numpy as np
import pandas as pd

HISTORY_FEATURES = [
    "hs_today", "hs_count_today_log", "hs_count_7d_log", "hs_rate_30d", "hs_rate_90d", "hs_rate_365d",
    "days_since_hs", "month_rate_prev_years", "nb_hotspot_days_prev7", "nb_hs_rate_30d", "region_hs_today",
]
DAYS_SINCE_CAP = 400


def _days_since_last(flag: pd.Series) -> pd.Series:
    """Hari sejak flag terakhir bernilai 1 (termasuk hari t); NaN dilewati; NaN bila belum pernah."""
    out = np.full(len(flag), np.nan)
    last = None
    for i, v in enumerate(flag.to_numpy()):
        if v == 1:
            last = i
        if last is not None:
            out[i] = min(i - last, DAYS_SINCE_CAP)
    return pd.Series(out, index=flag.index)


def add_history_features(table: pd.DataFrame) -> pd.DataFrame:
    """Tambahkan HISTORY_FEATURES. Butuh grid_id, date, hotspot_count, hotspot_days_prev7.

    Tiap grid harus deret harian tanpa celah (dijamin validate_panel). Mengembalikan salinan terurut
    (grid_id, date) dengan urutan kolom asli + fitur baru.
    """
    data = table.sort_values(["grid_id", "date"], kind="stable").reset_index(drop=True)
    count = pd.to_numeric(data["hotspot_count"], errors="coerce").astype(float)
    flag = (count > 0).astype(float).where(count.notna())
    by_grid = flag.groupby(data["grid_id"], sort=False)

    data["hs_today"] = flag
    data["hs_count_today_log"] = np.log1p(count)
    data["hs_count_7d_log"] = np.log1p(count.groupby(data["grid_id"], sort=False).transform(
        lambda s: s.rolling(7, min_periods=4).sum()))
    for w in (30, 90, 365):
        data[f"hs_rate_{w}d"] = by_grid.transform(lambda s, w=w: s.rolling(w, min_periods=w // 2).mean())
    data["days_since_hs"] = by_grid.transform(_days_since_last)

    # Bulan kalender yang sama, hanya tahun-tahun SEBELUM tahun baris itu.
    d = pd.to_datetime(data["date"])
    ym = (pd.DataFrame({"grid_id": data["grid_id"], "m": d.dt.month, "y": d.dt.year, "f": flag})
          .groupby(["grid_id", "m", "y"])["f"].agg(["sum", "count"]).reset_index()
          .sort_values(["grid_id", "m", "y"]))
    prev_sum = ym.groupby(["grid_id", "m"])["sum"].cumsum() - ym["sum"]
    prev_n = ym.groupby(["grid_id", "m"])["count"].cumsum() - ym["count"]
    ym["month_rate_prev_years"] = (prev_sum / prev_n).where(prev_n > 0)
    key = pd.DataFrame({"grid_id": data["grid_id"], "m": d.dt.month, "y": d.dt.year})
    data["month_rate_prev_years"] = key.merge(ym[["grid_id", "m", "y", "month_rate_prev_years"]],
                                              on=["grid_id", "m", "y"], how="left")["month_rate_prev_years"].to_numpy()

    # 8 tetangga: grid_id = riau_{iy:02d}_{ix:02d}; tetangga di luar panel tidak ikut rata-rata.
    iy = data["grid_id"].str[5:7].astype(int)
    ix = data["grid_id"].str[8:10].astype(int)
    base = pd.DataFrame({"iy": iy, "ix": ix, "date": data["date"],
                         "nb_hotspot_days_prev7": data["hotspot_days_prev7"], "nb_hs_rate_30d": data["hs_rate_30d"]})
    shifted = []
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            if dy or dx:
                s = base.copy()
                s["iy"] -= dy
                s["ix"] -= dx
                shifted.append(s)
    nb = pd.concat(shifted).groupby(["iy", "ix", "date"])[["nb_hotspot_days_prev7", "nb_hs_rate_30d"]].mean()
    joined = pd.DataFrame({"iy": iy, "ix": ix, "date": data["date"]}).join(nb, on=["iy", "ix", "date"])
    data["nb_hotspot_days_prev7"] = joined["nb_hotspot_days_prev7"].to_numpy()
    data["nb_hs_rate_30d"] = joined["nb_hs_rate_30d"].to_numpy()

    data["region_hs_today"] = flag.groupby(data["date"]).transform("mean")
    return data
