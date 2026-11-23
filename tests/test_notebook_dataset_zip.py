"""Uji sel 0.2 notebooks/hasil_akhir.ipynb: pencari folder dataset/ dan cadangan dataset.zip (D14).

Kode sel dibaca dari notebook lalu dijalankan di folder sementara dengan zip kecil buatan; notebook tidak dieksekusi.
"""
import json
import zipfile
from pathlib import Path

import pytest

NOTEBOOK = Path(__file__).resolve().parents[1] / "notebooks" / "hasil_akhir.ipynb"


def sel_02():
    nb = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
    for c in nb["cells"]:
        if c["cell_type"] == "code":
            teks = "".join(c["source"]) if isinstance(c["source"], list) else c["source"]
            if teks.startswith("# 0.2 Lokasi dataset"):
                return teks
    raise AssertionError("sel 0.2 tidak ditemukan")


def jalankan_sel(folder, monkeypatch):
    monkeypatch.chdir(folder)
    ruang = {"Path": Path}
    exec(compile(sel_02(), "sel_0.2", "exec"), ruang)
    return ruang


def buat_zip(tujuan, nama_di_zip):
    with zipfile.ZipFile(tujuan, "w") as z:
        for nama in nama_di_zip:
            z.writestr(nama, "grid_id,date\nriau_01_01,2019-01-01\n" if nama.endswith("panel.csv") else "x")


def test_dataset_berdampingan_tanpa_zip_tidak_perlu_apa_apa(tmp_path, monkeypatch, capsys):
    (tmp_path / "dataset").mkdir()
    (tmp_path / "dataset" / "panel.csv").write_text("a", encoding="utf-8")
    ruang = jalankan_sel(tmp_path, monkeypatch)
    assert ruang["DATASET_DIR"] == tmp_path.resolve() / "dataset"
    assert "diekstrak" not in capsys.readouterr().out


def test_dataset_di_folder_induk_ditemukan(tmp_path, monkeypatch):
    (tmp_path / "dataset").mkdir()
    (tmp_path / "dataset" / "panel.csv").write_text("a", encoding="utf-8")
    (tmp_path / "notebooks").mkdir()
    ruang = jalankan_sel(tmp_path / "notebooks", monkeypatch)
    assert ruang["DATASET_DIR"] == tmp_path.resolve() / "dataset"


@pytest.mark.parametrize("pembungkus", [False, True])
def test_hanya_zip_diekstrak_otomatis_tanpa_dataset_ganda(tmp_path, monkeypatch, capsys, pembungkus):
    awalan = "dataset/" if pembungkus else ""
    buat_zip(tmp_path / "dataset.zip", [awalan + "panel.csv", awalan + "risk_scores.csv", awalan + "README.md"])
    ruang = jalankan_sel(tmp_path, monkeypatch)
    assert ruang["DATASET_DIR"] == tmp_path.resolve() / "dataset"
    assert (tmp_path / "dataset" / "panel.csv").exists() and (tmp_path / "dataset" / "risk_scores.csv").exists()
    assert not (tmp_path / "dataset" / "dataset").exists()                    # bukan dataset/dataset/
    assert "diekstrak otomatis" in capsys.readouterr().out


def test_zip_menimpa_tanpa_bertanya_dan_entri_folder_dan_macosx_diabaikan(tmp_path, monkeypatch):
    (tmp_path / "dataset").mkdir()                                         # ada, tetapi tanpa panel.csv
    (tmp_path / "dataset" / "sisa.txt").write_text("tetap", encoding="utf-8")
    (tmp_path / "dataset" / "risk_scores.csv").write_text("lama", encoding="utf-8")
    with zipfile.ZipFile(tmp_path / "dataset.zip", "w") as z:
        z.writestr("dataset/", "")
        z.writestr("dataset/panel.csv", "baru")
        z.writestr("dataset/risk_scores.csv", "baru")
        z.writestr("__MACOSX/dataset/._panel.csv", "sampah")
    ruang = jalankan_sel(tmp_path, monkeypatch)
    assert (ruang["DATASET_DIR"] / "risk_scores.csv").read_text(encoding="utf-8") == "baru"     # ditimpa
    assert (ruang["DATASET_DIR"] / "sisa.txt").exists()                                          # berkas lain dibiarkan
    assert not (tmp_path / "__MACOSX").exists() and not (tmp_path / "dataset" / "__MACOSX").exists()


def test_zip_dengan_garis_miring_terbalik_dari_windows(tmp_path, monkeypatch):
    with zipfile.ZipFile(tmp_path / "dataset.zip", "w") as z:
        info = zipfile.ZipInfo("dataset\\panel.csv")
        z.writestr(info, "a")
    ruang = jalankan_sel(tmp_path, monkeypatch)
    assert (ruang["DATASET_DIR"] / "panel.csv").exists()


def test_entri_zip_tidak_aman_ditolak(tmp_path, monkeypatch):
    with zipfile.ZipFile(tmp_path / "dataset.zip", "w") as z:
        z.writestr("../keluar.csv", "x")
    with pytest.raises(ValueError, match="tidak aman"):
        jalankan_sel(tmp_path, monkeypatch)
    assert not (tmp_path.parent / "keluar.csv").exists()


def test_tidak_ada_dataset_maupun_zip_pesan_error_lama_dipertahankan(tmp_path, monkeypatch):
    with pytest.raises(FileNotFoundError, match=r"dataset/panel\.csv tidak ditemukan\. Letakkan folder 'dataset'"):
        jalankan_sel(tmp_path, monkeypatch)


def test_zip_tanpa_panel_csv_tetap_error_lama(tmp_path, monkeypatch):
    buat_zip(tmp_path / "dataset.zip", ["risk_scores.csv"])
    with pytest.raises(FileNotFoundError, match="dataset/panel.csv tidak ditemukan"):
        jalankan_sel(tmp_path, monkeypatch)


def test_teks_colab_di_notebook_sesuai_readme():
    nb = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
    md = "\n".join("".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "markdown")
    assert "Unggah folder `dataset/` ke `/content/dataset`" not in md
    assert "`!unzip -qo dataset.zip -d dataset`" in md and "tidak perlu apa-apa" in md
