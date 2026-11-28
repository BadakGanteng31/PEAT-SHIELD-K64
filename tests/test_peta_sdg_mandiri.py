"""Uji notebooks/peta_sdg_mandiri.py (peta prioritas 8b dan paparan SDG 9) dan berkas dataset/ terkait (D10).

Data buatan kecil untuk uji kode. Tes yang memeriksa berkas nyata di dataset/ dilewati bila berkasnya tidak ada
(dataset/*.csv dan *.geojson tidak ikut git).
"""
import functools
import hashlib
import importlib.util
import json
import re
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import numpy as np
import pandas as pd
import pytest
from matplotlib.collections import PathCollection

ROOT = Path(__file__).resolve().parents[1]
SUMBER = ROOT / "notebooks" / "peta_sdg_mandiri.py"
NOTEBOOK = ROOT / "notebooks" / "hasil_akhir.ipynb"
DATASET = ROOT / "dataset"
PENANDA_SDG = "# ===== BAGIAN 9: PAPARAN SDG INDIKATIF ====="

spec = importlib.util.spec_from_file_location("peta_sdg_mandiri", SUMBER)
pm = importlib.util.module_from_spec(spec)
sys.modules["peta_sdg_mandiri"] = pm
spec.loader.exec_module(pm)

def butuh(*nama):
    """Lewati tes (pytest.skip) dengan alasan jelas bila berkas di dataset/ tidak ada."""
    hilang = [n for n in nama if not (DATASET / n).exists()]
    if hilang:
        pytest.skip("dataset/ tidak punya " + ", ".join(hilang) +
                    " (dataset/*.csv dan *.geojson tidak ikut git; salin dari paket dataset)")


def butuh_dataset(*nama):
    """Penghias: tes dilewati dengan alasan jelas bila berkas dataset/ yang dibutuhkan tidak ada."""
    nama = nama or tuple(pm.FILE_DATASET.values())

    def dekorator(fungsi):
        @functools.wraps(fungsi)
        def terbungkus(*args, **kwargs):
            butuh(*nama)
            return fungsi(*args, **kwargs)
        return terbungkus
    return dekorator


# ---------------------------------------------------------------- data mini

def skor_mini(n_sel=35, tanggal="2025-03-01", skor=None, target=None):
    skor = np.linspace(0.99, 0.01, n_sel) if skor is None else np.asarray(skor, dtype=float)
    df = pd.DataFrame({
        "grid_id": [f"riau_{i // 16 + 1:02d}_{i % 16 + 1:02d}" for i in range(n_sel)], "date": tanggal,
        "lat_center": [-1.125 + 0.25 * (i // 16) for i in range(n_sel)],
        "lon_center": [100.125 + 0.25 * (i % 16) for i in range(n_sel)], "risk_score": skor})
    if target is not None:
        df["target_7d"] = target
    return df


def batas_mini():
    persegi = [[100.0, -1.25], [101.0, -1.25], [101.0, 0.0], [100.0, 0.0], [100.0, -1.25]]
    return [{"kabupaten": "Uji A", "poligon": [[np.asarray(persegi)]]}]


# ---------------------------------------------------------------- peringkat dan kategori

def test_peringkat_dan_kategori_benar_pada_data_mini():
    hari = pm.peringkat_harian(skor_mini(), "2025-03-01")
    assert list(hari["peringkat"]) == list(range(1, 36))                       # skor menurun -> peringkat 1..35
    kat = hari.set_index("peringkat")["kategori"]
    assert kat[1] == kat[10] == "tinggi" and kat[11] == kat[30] == "sedang" and kat[31] == kat[35] == "rendah"
    assert hari["kategori"].value_counts().to_dict() == {"sedang": 20, "rendah": 5, "tinggi": 10}
    assert (pm.BATAS_TINGGI_MAKS, pm.BATAS_SEDANG_MAKS) == (10, 30)


def test_seri_skor_diselesaikan_dengan_grid_id_dan_tidak_bergantung_urutan_baris():
    df = skor_mini(4, skor=[0.5, 0.9, 0.5, 0.5])
    hari = pm.peringkat_harian(df, "2025-03-01")
    assert list(hari["grid_id"]) == [df.grid_id[1], df.grid_id[0], df.grid_id[2], df.grid_id[3]]
    acak = pm.peringkat_harian(df.sample(frac=1, random_state=1), "2025-03-01")
    assert list(acak["grid_id"]) == list(hari["grid_id"])


def test_peringkat_dihitung_per_tanggal():
    dua = pd.concat([skor_mini(12, "2025-03-01", skor=np.linspace(0.9, 0.1, 12)),
                     skor_mini(12, "2025-03-02", skor=np.linspace(0.1, 0.9, 12))], ignore_index=True)
    a, b = pm.peringkat_harian(dua, "2025-03-01"), pm.peringkat_harian(dua, "2025-03-02")
    assert a.loc[a["peringkat"] == 1, "grid_id"].iloc[0] == dua.grid_id[0]
    assert b.loc[b["peringkat"] == 1, "grid_id"].iloc[0] == dua.grid_id[11]


def test_skor_nan_tidak_diberi_peringkat_dan_tidak_dianggap_nol():
    skor = [0.9, np.nan, 0.5, 0.0]
    hari = pm.peringkat_harian(skor_mini(4, skor=skor), "2025-03-01")
    baris_nan = hari[hari["risk_score"].isna()]
    assert len(baris_nan) == 1 and baris_nan["peringkat"].isna().all() and baris_nan["kategori"].isna().all()
    assert list(hari["peringkat"].dropna().astype(int)) == [1, 2, 3]            # NaN tidak mengambil peringkat
    assert hari.loc[hari["risk_score"] == 0.0, "peringkat"].iloc[0] == 3        # skor 0 sungguhan tetap diberi peringkat
    fig = pm.peta_prioritas(skor_mini(4, skor=skor), "2025-03-01", batas_mini())
    legenda = [t.get_text() for t in fig.axes[0].get_legend().get_texts()]
    assert "tanpa skor (kosong)" in legenda


# ---------------------------------------------------------------- tanggal tidak ada, masukan salah

def test_tanggal_tidak_ada_memberi_error_yang_jelas():
    with pytest.raises(ValueError, match=r"2025-12-31 tidak ada di data skor risiko .*2025-03-01 s\.d\. 2025-03-01"):
        pm.peta_prioritas(skor_mini(), "2025-12-31", batas_mini())
    with pytest.raises(ValueError, match="tidak ada di data skor risiko"):
        pm.peringkat_harian(skor_mini(), "2019-01-01")
    with pytest.raises(ValueError, match="tidak bisa dibaca"):
        pm.peringkat_harian(skor_mini(), "bukan-tanggal")


def test_masukan_skor_yang_rusak_ditolak():
    with pytest.raises(ValueError, match="kehilangan kolom wajib"):
        pm.muat_skor_risiko(skor_mini().drop(columns="lat_center"))
    with pytest.raises(ValueError, match="ganda"):
        pm.muat_skor_risiko(pd.concat([skor_mini(3), skor_mini(3)]))
    with pytest.raises(ValueError, match="bukan angka"):
        pm.muat_skor_risiko(skor_mini(3).assign(risk_score=["a", "0.1", "0.2"]))


# ---------------------------------------------------------------- target: NaN bukan 0

def test_target_nan_tidak_dianggap_0_dan_hanya_target_1_ditandai():
    target = [1.0, 0.0, np.nan, 1.0, np.nan, 0.0]
    skor = skor_mini(6, skor=np.linspace(0.9, 0.4, 6), target=target)
    fig = pm.peta_prioritas(skor, "2025-03-01", batas_mini(), tampilkan_target=True)
    ax = fig.axes[0]
    titik = [c for c in ax.collections if isinstance(c, PathCollection)]
    assert len(titik) == 1 and len(titik[0].get_offsets()) == 2              # hanya 2 sel target = 1
    arsir = [c for c in ax.collections if c.get_hatch()]
    assert len(arsir) == 1 and len(arsir[0].get_paths()) == 2                # 2 sel target kosong diarsir
    legenda = [t.get_text() for t in ax.get_legend().get_texts()]
    assert any("kosong, bukan 0" in t for t in legenda) and any("target_7d = 1" in t for t in legenda)


def test_tampilkan_target_false_tidak_menandai_apa_pun_dan_true_butuh_kolom():
    skor = skor_mini(6, target=[1, 0, 1, 0, 1, 0])
    fig = pm.peta_prioritas(skor, "2025-03-01", batas_mini(), tampilkan_target=False)
    assert not [c for c in fig.axes[0].collections if isinstance(c, PathCollection)]
    with pytest.raises(ValueError, match="memerlukan kolom target_7d"):
        pm.peta_prioritas(skor_mini(6), "2025-03-01", batas_mini(), tampilkan_target=True)


def test_semua_target_diketahui_tanpa_arsiran():
    fig = pm.peta_prioritas(skor_mini(6, target=[1, 0, 1, 0, 1, 0]), "2025-03-01", batas_mini(), tampilkan_target=True)
    assert not [c for c in fig.axes[0].collections if c.get_hatch()]


# ---------------------------------------------------------------- isi peta

def test_peta_memuat_judul_legenda_catatan_kaki_dan_sel_persegi_025():
    fig = pm.peta_prioritas(skor_mini(), "2025-03-01", batas_mini())
    ax = fig.axes[0]
    judul = ax.get_title()
    assert "skor risiko" in judul and "2025-03-01" in judul
    assert any(t.get_text() == pm.CATATAN_KAKI_PETA for t in fig.texts)
    assert pm.CATATAN_KAKI_PETA == "Hotspot bukan kebakaran pasti; peringkat harian, bukan probabilitas."
    legenda = [t.get_text() for t in ax.get_legend().get_texts()]
    assert legenda[0].startswith("tinggi") and legenda[1].startswith("sedang") and legenda[2].startswith("rendah")
    kotak = [c for c in ax.collections if hasattr(c, "get_facecolor") and len(c.get_paths()) == 35][0]
    ekstensi = kotak.get_paths()[0].get_extents()
    assert ekstensi.width == pytest.approx(0.25) and ekstensi.height == pytest.approx(0.25)
    assert ekstensi.x0 == pytest.approx(100.0) and ekstensi.y0 == pytest.approx(-1.25)   # pusat 100,125 / -1,125
    angka = sorted(int(t.get_text()) for t in ax.texts if t.get_text().isdigit())
    assert angka == list(range(1, 11))                                         # hanya 10 sel teratas bernomor
    semua_teks = " ".join([judul, *[t.get_text() for t in ax.texts], *[t.get_text() for t in fig.texts], *legenda])
    assert "%" not in semua_teks and "peluang" not in semua_teks.lower().replace("bukan peluang", "")


def test_peta_tidak_menampilkan_nilai_skor():
    fig = pm.peta_prioritas(skor_mini(), "2025-03-01", batas_mini())
    teks = [t.get_text() for t in fig.axes[0].texts]
    assert not any(re.fullmatch(r"0[.,]\d+", t) for t in teks)


# ---------------------------------------------------------------- SDG: semantik sama dengan modul Y6 (pakai data mini)

def panel_mini():
    baris = []
    for tgl in ("2023-08-01", "2023-08-02", "2024-08-01", "2024-08-02"):
        for gid, hs, hujan in (("riau_05_04", 2, 0.0), ("riau_05_05", 0, 5.0), ("riau_06_04", 1, 1.0)):
            baris.append({"grid_id": gid, "date": tgl, "hotspot_count": hs, "rain_mm": hujan})
    panel = pd.DataFrame(baris)
    panel.loc[(panel.date == "2024-08-02") & (panel.grid_id == "riau_05_04"), "hotspot_count"] = np.nan
    return panel


def sel_mini():
    return pd.DataFrame({"grid_id": ["riau_05_04", "riau_05_05", "riau_06_04"],
                         "lat_center": [0.125, 0.125, 0.375], "lon_center": [101.125, 101.375, 101.125],
                         "kabupaten": ["KAB_A", "KAB_A", "KAB_B"], "peat_fraction_riau": [0.9, 0.1, 0.6]})


def test_hari_hotspot_nan_tidak_dihitung_sebagai_0():
    per_sel = pm.hotspot_per_sel(panel_mini()).set_index("grid_id")
    assert per_sel.loc["riau_05_04", "hari_nan"] == 1 and per_sel.loc["riau_05_04", "hari_hotspot"] == 3
    assert per_sel.loc["riau_05_04", "total_deteksi"] == 6                      # 2 + 2 + 2, hari NaN dilewati
    rk = pm.ringkasan_kabupaten(panel_mini(), sel_mini()).set_index("kabupaten")
    assert rk.loc["KAB_A", "hari_sel_hotspot"] == 3 and rk.loc["KAB_B", "hari_sel_hotspot"] == 4
    assert rk["pangsa_hari_sel_hotspot"].sum() == pytest.approx(1.0)


def test_ringkasan_tahunan_dan_kelompok_overlay_data_mini():
    rt = pm.ringkasan_tahunan(panel_mini()).set_index("tahun")
    assert rt.loc["2024", "hari_sel_nan"] == 1 and rt.loc["2023", "hari_sel_nan"] == 0
    ko = pm.kelompok_overlay(sel_mini(), panel_mini())
    assert set(ko["kelompok"]) <= set(pm.WARNA_KELOMPOK)
    assert ko.attrs["batas_gambut"] == pytest.approx(0.6)
    fig = pm.peta_overlay_sdg(sel_mini(), panel_mini(), batas_mini())
    assert "Indikatif" in " ".join(t.get_text() for t in fig.axes[0].texts)


def test_kode_sdg_sama_dengan_modul_y6():
    sdg = pytest.importorskip("src.sdg")
    assert pm.KAITAN_SDG == sdg.KAITAN_SDG
    assert pm.POLA_KLAIM == sdg.POLA_KLAIM
    assert pm.WARNA_KELOMPOK == sdg.WARNA_KELOMPOK
    pd.testing.assert_frame_equal(pm.ringkasan_kabupaten(panel_mini(), sel_mini()),
                                  sdg.ringkasan_kabupaten(panel_mini(), sel_mini()))
    pd.testing.assert_frame_equal(pm.ringkasan_tahunan(panel_mini()), sdg.ringkasan_tahunan(panel_mini()))
    pd.testing.assert_frame_equal(pm.kelompok_overlay(sel_mini(), panel_mini()),
                                  sdg.kelompok_overlay(sel_mini(), panel_mini()))


@butuh_dataset()
def test_hasil_sdg_pada_data_asli_sama_dengan_modul_y6_dan_notebook_y6():
    sdg = pytest.importorskip("src.sdg")
    d = pm.muat_dataset(DATASET)
    pd.testing.assert_frame_equal(pm.ringkasan_kabupaten(d["panel"], d["sel"]),
                                  sdg.ringkasan_kabupaten(d["panel"], d["sel"]))
    pd.testing.assert_frame_equal(pm.ringkasan_tahunan(d["panel"]), sdg.ringkasan_tahunan(d["panel"]))
    ko = pm.kelompok_overlay(d["sel"], d["panel"])
    assert ko.attrs["batas_hotspot"] == 71 and round(ko.attrs["batas_gambut"], 2) == 0.53   # angka di notebook Y6
    ringkas = ko.groupby("kelompok").agg(sel=("grid_id", "size"), hari=("hari_hotspot", "sum"))
    assert ringkas.loc["gambut rendah, hotspot jarang"].tolist() == [28, 821]
    assert ringkas.loc["gambut rendah, hotspot sering"].tolist() == [26, 3093]
    assert ringkas.loc["gambut tinggi, hotspot jarang"].tolist() == [25, 898]
    assert ringkas.loc["gambut tinggi, hotspot sering"].tolist() == [30, 3405]


def test_tabel_kaitan_sdg_dan_teks_tanpa_klaim():
    assert not pm.cek_tanpa_klaim(pm.tabel_kaitan_sdg().to_string())
    assert pm.cek_tanpa_klaim("kerugian Rp 5 miliar")                           # pemeriksa memang menangkap klaim
    assert pm.cek_tanpa_klaim("emisi 3 ton CO2")
    assert pm.cek_tanpa_klaim("120 ha terbakar")
    assert pm.cek_tanpa_klaim("15 korban")


# ---------------------------------------------------------------- berkas dataset/

@butuh_dataset()
def test_geojson_di_bawah_2_mb_dan_memuat_12_kabupaten_riau():
    ukuran = (DATASET / "batas_kabupaten_riau.geojson").stat().st_size
    assert ukuran < 2_000_000
    batas = pm.muat_batas_kabupaten(DATASET / "batas_kabupaten_riau.geojson")
    nama = sorted(b["kabupaten"] for b in batas)
    assert nama == sorted(["Bengkalis", "Indragiri Hilir", "Indragiri Hulu", "Kampar", "Kepulauan Meranti",
                           "Kota Dumai", "Kota Pekanbaru", "Kuantan Singingi", "Pelalawan", "Rokan Hilir",
                           "Rokan Hulu", "Siak"])
    semua = np.vstack([c for b in batas for p in b["poligon"] for c in p])
    assert semua[:, 0].min() > 99.5 and semua[:, 0].max() < 104.5 and semua[:, 1].min() > -1.5 and semua[:, 1].max() < 3.5


def test_pembuat_batas_ringan_menyederhanakan_mempertahankan_nama_dan_membatasi_ukuran(tmp_path):
    gpd = pytest.importorskip("geopandas")
    from shapely.geometry import Polygon

    from src import batas_ringan
    from src.fetch_geo import RIAU_KABUPATEN

    rng = np.random.default_rng(0)
    baris = []
    for i, nama in enumerate([*RIAU_KABUPATEN, "Kota Lain"]):            # satu kabupaten non-Riau harus dibuang
        sudut = np.linspace(0, 2 * np.pi, 400, endpoint=False)
        r = 0.3 + 0.0005 * rng.standard_normal(400)                      # tepi bergerigi halus
        baris.append({"shapeName": nama, "geometry": Polygon(np.c_[101 + i * 0.7 + r * np.cos(sudut),
                                                                    0.5 + r * np.sin(sudut)])})
    adm2 = tmp_path / "adm2.geojson"
    gpd.GeoDataFrame(baris, crs="EPSG:4326").to_file(adm2, driver="GeoJSON")
    keluar = tmp_path / "batas.geojson"
    hasil = batas_ringan.buat_batas_ringan(adm2, keluar)
    assert sorted(hasil["kabupaten"]) == sorted(RIAU_KABUPATEN) and len(hasil) == 12
    asli = gpd.read_file(adm2)
    asli = asli[asli["shapeName"].isin(RIAU_KABUPATEN)]
    titik = lambda gdf: sum(len(g.exterior.coords) for g in gdf.geometry)    # noqa: E731
    assert titik(hasil) < titik(asli) / 2
    assert keluar.stat().st_size < batas_ringan.MAX_BYTES
    assert gpd.read_file(keluar).is_valid.all()
    assert list(gpd.read_file(keluar).columns) == ["kabupaten", "geometry"]
    assert 0.003 <= batas_ringan.TOLERANCE_DEG <= 0.01


@butuh_dataset("MANIFEST.csv")
def test_manifest_cocok_dengan_isi_dataset():
    manifest = pd.read_csv(DATASET / "MANIFEST.csv", dtype={"file": str})
    assert list(manifest.columns) == ["file", "rows", "columns", "size_mb", "sha256"]       # format pack_dataset
    for baris in manifest.itertuples():
        path = DATASET / baris.file
        assert path.exists(), baris.file
        assert hashlib.sha256(path.read_bytes()).hexdigest() == baris.sha256, baris.file
        assert baris.size_mb == pytest.approx(round(path.stat().st_size / 1e6, 2))
        if path.suffix == ".csv":
            assert baris.rows == sum(1 for _ in open(path, "rb")) - 1
    data_di_folder = {p.name for p in DATASET.iterdir() if p.suffix in (".csv", ".geojson") and p.name != "MANIFEST.csv"}
    assert data_di_folder == set(manifest["file"])                              # tidak ada file data yang tak tercatat
    assert {"risk_scores.csv", "batas_kabupaten_riau.geojson"} <= set(manifest["file"])
    assert "model_table.csv" not in set(manifest["file"]) and not (DATASET / "model_table.csv").exists()


@butuh_dataset()
def test_risk_scores_di_dataset_sesuai_kontrak():
    skor = pd.read_csv(DATASET / "risk_scores.csv", dtype={"grid_id": str, "date": str})
    assert len(skor) == 79679 and skor["date"].nunique() == 731 and skor["grid_id"].nunique() == 109
    assert list(skor.columns) == ["grid_id", "date", "lat_center", "lon_center", "risk_score", "split",
                                  "target_7d", "peringkat", "kategori"]
    assert skor["risk_score"].notna().all() and not skor.duplicated(["grid_id", "date"]).any()
    assert set(skor["split"]) == {"val", "test"}
    assert (skor.loc[skor.date < "2025-01-01", "split"] == "val").all()
    assert skor["target_7d"].isna().sum() > 0                                   # target kosong tetap kosong
    salinan = ROOT / "outputs" / "risk_scores.csv"
    if salinan.exists():
        assert salinan.read_bytes() == (DATASET / "risk_scores.csv").read_bytes()


@butuh_dataset()
def test_peringkat_dan_kategori_fungsi_sama_dengan_berkas_pada_data_asli():
    d = pm.muat_dataset(DATASET)
    for tgl in ("2024-08-07", "2025-08-07", "2024-01-01", "2025-12-31"):
        hitung = pm.peringkat_harian(d["skor"], tgl).set_index("grid_id")
        berkas = d["skor"][d["skor"]["date"] == tgl].set_index("grid_id").loc[hitung.index]
        assert (hitung["peringkat"].astype(int) == berkas["peringkat"]).all()
        assert (hitung["kategori"] == berkas["kategori"]).all()
        assert len(hitung) == 109
    # peta untuk dua tanggal contoh dapat digambar dari data asli
    for tgl in ("2024-08-07", "2025-08-07"):
        fig = pm.peta_prioritas(d["skor"], tgl, d["batas"], tampilkan_target=True)
        assert tgl in fig.axes[0].get_title()


# ---------------------------------------------------------------- aturan sumber dan notebook

def test_sumber_mandiri_tanpa_import_proyek_path_absolut_atau_fillna_nol():
    teks = SUMBER.read_text(encoding="utf-8")
    assert not re.search(r"^\s*(from|import)\s+src\b", teks, re.M) and "from ." not in teks
    assert "geopandas" not in teks and "shapely" not in teks                    # hanya pandas, numpy, matplotlib
    assert "fillna(0)" not in teks
    for terlarang in ("C:\\", "C:/", "/home", "Users", "data/raw", "data/processed", "outputs/"):
        assert terlarang not in teks
    diimpor = set(re.findall(r"^(?:from|import)\s+([\w.]+)", teks, re.M))
    assert diimpor <= {"json", "re", "pathlib", "numpy", "pandas", "matplotlib.collections", "matplotlib.figure",
                       "matplotlib.lines", "matplotlib.patches"}


def _sel_kode_notebook():
    nb = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
    return [("".join(c["source"]) if isinstance(c["source"], list) else c["source"]).strip()
            for c in nb["cells"] if c["cell_type"] == "code"]


def _sel_markdown_notebook():
    nb = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
    return ["".join(c["source"]) if isinstance(c["source"], list) else c["source"]
            for c in nb["cells"] if c["cell_type"] == "markdown"]


def test_kode_di_sel_notebook_sama_dengan_file_sumber():
    teks = SUMBER.read_text(encoding="utf-8")
    bagian_peta, bagian_sdg = teks.split(PENANDA_SDG)
    kode = _sel_kode_notebook()
    assert bagian_peta.strip() in kode, "sel 8b di notebook tidak sama dengan file sumber"
    assert (PENANDA_SDG + bagian_sdg).strip() in kode, "sel 9 di notebook tidak sama dengan file sumber"
    # kedua sel berurutan: peta dulu, lalu SDG
    assert kode.index(bagian_peta.strip()) < kode.index((PENANDA_SDG + bagian_sdg).strip())


def test_notebook_tanpa_import_src_path_absolut_dan_placeholder():
    nb = NOTEBOOK.read_text(encoding="utf-8")
    kode = "\n".join(_sel_kode_notebook())
    assert not re.search(r"^\s*(from|import)\s+src\b", kode, re.M)
    assert "fillna(0)" not in kode and "geopandas" not in kode
    assert "C:\\\\" not in nb and "C:/" not in nb and "/home" not in nb
    md = "\n".join(_sel_markdown_notebook())
    assert "menyusul" not in md.lower()                                         # placeholder 8b dan 9 sudah diisi
    assert "## 8b." in md and "## 9." in md and "## 10." in md


def test_markdown_notebook_tanpa_klaim_rupiah_emisi_luas_atau_korban():
    teks = "\n".join(_sel_markdown_notebook())
    assert pm.cek_tanpa_klaim(teks) == []


def test_judul_notebook_memuat_daftar_bagian_berurutan_0_sampai_12():
    pertama = _sel_markdown_notebook()[0]
    urutan = re.findall(r"^- \*\*Bagian (\d+[ab]?)\*\*", pertama, re.M)
    # 6b = komparasi model dan keputusan (revisi P@10, 28 Nov 2026)
    assert urutan == ["0", "1", "2", "3", "4", "5", "6", "6b", "7", "8a", "8b", "9", "10", "11", "12"]
