"""Peta prioritas patroli (8b) dan paparan SDG indikatif (9): kode mandiri untuk notebook hasil akhir.

File ini sumber tunggal kode bagian 8b dan 9 di notebooks/hasil_akhir.ipynb. Isinya disalin apa adanya ke sel
notebook (tes tests/test_peta_sdg_mandiri.py memeriksa kesamaannya). Hanya memakai pandas, numpy, dan
matplotlib; hanya membaca file di folder dataset/ (panel.csv, grid_cells_attr.csv, risk_scores.csv,
batas_kabupaten_riau.geojson). Tanpa path absolut dan tanpa modul proyek lain.

Aturan:
- risk_score adalah SKOR RISIKO untuk mengurutkan sel, bukan probabilitas. Peta menampilkan peringkat harian
  dan kategori (peringkat <= 10 tinggi, 11-30 sedang, selebihnya rendah), bukan nilai skor.
- Hotspot bukan kebakaran pasti; label 0 berarti tidak terdeteksi.
- NaN bukan 0: skor kosong tidak diberi peringkat, target_7d kosong tidak digambar sebagai 0, dan hari tanpa
  rekaman satelit tidak dihitung.
- Bagian SDG bersifat indikatif dan tidak menghitung atau mengklaim rupiah, emisi (CO2/PM2,5), luas terbakar,
  atau korban/kasus penyakit.
"""
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.collections import LineCollection, PatchCollection
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle

SISI_SEL = 0.25                        # derajat; sel digambar sebagai persegi dari titik pusat
BATAS_PETA = (100.0, 104.0, -1.25, 3.0)    # barat, timur, selatan, utara (kotak grid Riau)
BATAS_TINGGI_MAKS = 10                 # peringkat 1..10 -> tinggi
BATAS_SEDANG_MAKS = 30                 # peringkat 11..30 -> sedang; selebihnya rendah
WARNA_KATEGORI = {"tinggi": "#b2182b", "sedang": "#ef8a62", "rendah": "#fddbc7"}
WARNA_TANPA_SKOR = "#d9d9d9"
CATATAN_KAKI_PETA = "Hotspot bukan kebakaran pasti; peringkat harian, bukan probabilitas."
FILE_DATASET = {"panel": "panel.csv", "sel": "grid_cells_attr.csv", "skor": "risk_scores.csv",
                "batas": "batas_kabupaten_riau.geojson"}


# ---------------------------------------------------------------- membaca data (hanya dari folder dataset/)

def muat_batas_kabupaten(path):
    """Baca GeoJSON batas kabupaten -> daftar {"kabupaten": nama, "poligon": [[cincin luar, lubang...], ...]}.

    Tiap cincin adalah array (n, 2) berisi (bujur, lintang). Mendukung Polygon dan MultiPolygon.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"{path.name} tidak ditemukan di folder dataset.")
    data = json.loads(path.read_text(encoding="utf-8"))
    hasil = []
    for fitur in data["features"]:
        geom = fitur["geometry"]
        if geom["type"] == "Polygon":
            poligon = [geom["coordinates"]]
        elif geom["type"] == "MultiPolygon":
            poligon = geom["coordinates"]
        else:
            raise ValueError(f"Tipe geometri tidak didukung: {geom['type']}")
        hasil.append({"kabupaten": fitur["properties"]["kabupaten"],
                      "poligon": [[np.asarray(cincin, dtype=float) for cincin in p] for p in poligon]})
    if not hasil:
        raise ValueError("GeoJSON batas kabupaten tidak berisi fitur.")
    return hasil


def muat_skor_risiko(sumber):
    """Baca dan periksa risk_scores.csv (path atau DataFrame). Mengembalikan DataFrame dengan date 'YYYY-MM-DD'.

    Wajib: grid_id, date, lat_center, lon_center, risk_score. Menolak duplikat (grid_id, date) dan risk_score
    yang bukan angka. risk_score kosong tetap NaN (tidak diubah menjadi 0).
    """
    if isinstance(sumber, pd.DataFrame):
        df = sumber.copy()
    else:
        df = pd.read_csv(sumber, dtype={"grid_id": str, "date": str})
    hilang = [c for c in ("grid_id", "date", "lat_center", "lon_center", "risk_score") if c not in df.columns]
    if hilang:
        raise ValueError(f"Data skor risiko kehilangan kolom wajib: {hilang}")
    df["date"] = pd.to_datetime(df["date"]).dt.strftime("%Y-%m-%d")
    if df.duplicated(["grid_id", "date"]).any():
        raise ValueError("Data skor risiko punya pasangan (grid_id, date) ganda.")
    skor = pd.to_numeric(df["risk_score"], errors="coerce")
    if (skor.isna() & df["risk_score"].notna()).any():
        raise ValueError("risk_score berisi nilai yang bukan angka.")
    df["risk_score"] = skor
    return df


def muat_dataset(dataset_dir):
    """Baca semua file yang dibutuhkan bagian 8b dan 9 dari folder dataset/.

    Mengembalikan dict: panel (DataFrame), sel (109 sel gambut terpilih dengan kabupaten dan peat_fraction_riau),
    skor (DataFrame skor risiko), batas (daftar batas kabupaten). Pesan galat menyebut file yang hilang.
    """
    dataset_dir = Path(dataset_dir)
    hilang = [nama for nama in FILE_DATASET.values() if not (dataset_dir / nama).exists()]
    if hilang:
        raise FileNotFoundError("File berikut tidak ada di folder dataset: " + ", ".join(hilang))
    panel = pd.read_csv(dataset_dir / FILE_DATASET["panel"], dtype={"grid_id": str, "date": str})
    atribut = pd.read_csv(dataset_dir / FILE_DATASET["sel"], dtype={"grid_id": str})
    sel = atribut[atribut["is_selected"].astype(str).str.lower() == "true"].reset_index(drop=True)
    if set(sel["grid_id"]) != set(panel["grid_id"]):
        raise ValueError("Sel terpilih di grid_cells_attr.csv tidak sama dengan sel di panel.csv.")
    return {"panel": panel, "sel": sel, "skor": muat_skor_risiko(dataset_dir / FILE_DATASET["skor"]),
            "batas": muat_batas_kabupaten(dataset_dir / FILE_DATASET["batas"])}


# ---------------------------------------------------------------- peta prioritas patroli (8b)

def _titik_tengah_poligon(cincin):
    """Titik tengah (centroid) satu cincin dengan rumus luas Gauss; cadangan: rata-rata titik."""
    x, y = cincin[:, 0], cincin[:, 1]
    x1, y1 = np.roll(x, -1), np.roll(y, -1)
    silang = x * y1 - x1 * y
    luas = silang.sum() / 2
    if abs(luas) < 1e-12:
        return float(x.mean()), float(y.mean())
    return float(((x + x1) * silang).sum() / (6 * luas)), float(((y + y1) * silang).sum() / (6 * luas))


def _kanvas(judul, batas, figsize=(8, 8), label_kabupaten=False):
    """Figure kosong dengan garis batas kabupaten, batas sumbu Riau, dan skala sama."""
    fig = Figure(figsize=figsize)
    ax = fig.add_subplot()
    garis = [cincin for kab in batas for poligon in kab["poligon"] for cincin in poligon]
    ax.add_collection(LineCollection(garis, colors="#555555", linewidths=0.6, zorder=3))
    if label_kabupaten:
        for kab in batas:
            terbesar = max(kab["poligon"], key=lambda p: len(p[0]))[0]
            x, y = _titik_tengah_poligon(terbesar)
            ax.text(x, y, kab["kabupaten"], fontsize=6, ha="center", color="#333333", zorder=4)
    ax.set_xlim(*BATAS_PETA[:2])
    ax.set_ylim(*BATAS_PETA[2:])
    ax.set_aspect("equal")
    ax.set_xlabel("Bujur (°BT)")
    ax.set_ylabel("Lintang (°)")
    ax.set_title(judul, fontsize=11)
    return fig, ax


def _normalisasi_tanggal(tanggal):
    try:
        return pd.Timestamp(tanggal).strftime("%Y-%m-%d")
    except (ValueError, TypeError) as galat:
        raise ValueError(f"Tanggal {tanggal!r} tidak bisa dibaca; pakai format YYYY-MM-DD.") from galat


def peringkat_harian(skor, tanggal):
    """Peringkat dan kategori semua sel pada satu tanggal. 1 = skor tertinggi; seri -> grid_id menaik.

    Kategori: peringkat <= 10 tinggi, 11-30 sedang, selebihnya rendah. Sel dengan risk_score kosong (NaN)
    tidak diberi peringkat dan kategorinya kosong (tidak dianggap skor 0). Tanggal yang tidak ada ->
    ValueError dengan rentang tanggal yang tersedia.
    """
    data = muat_skor_risiko(skor)
    tgl = _normalisasi_tanggal(tanggal)
    hari = data[data["date"] == tgl]
    if hari.empty:
        raise ValueError(f"Tanggal {tgl} tidak ada di data skor risiko (tersedia {data['date'].min()} s.d. "
                         f"{data['date'].max()}, {data['date'].nunique()} tanggal).")
    hari = hari.sort_values(["risk_score", "grid_id"], ascending=[False, True], na_position="last",
                            kind="stable").reset_index(drop=True)
    punya_skor = hari["risk_score"].notna().to_numpy()
    peringkat = pd.array([pd.NA] * len(hari), dtype="Int64")
    peringkat[punya_skor] = np.arange(1, int(punya_skor.sum()) + 1)
    hari["peringkat"] = peringkat
    kategori = pd.Series(pd.NA, index=hari.index, dtype="object")
    kategori[punya_skor] = np.where(
        hari.loc[punya_skor, "peringkat"].astype(int) <= BATAS_TINGGI_MAKS, "tinggi",
        np.where(hari.loc[punya_skor, "peringkat"].astype(int) <= BATAS_SEDANG_MAKS, "sedang", "rendah"))
    hari["kategori"] = kategori
    return hari


def peta_prioritas(skor, tanggal, batas, tampilkan_target=False, top_n=BATAS_TINGGI_MAKS, label_kabupaten=True):
    """Peta prioritas patroli untuk satu tanggal; mengembalikan matplotlib Figure.

    skor: DataFrame atau path risk_scores.csv (grid_id, date, lat_center, lon_center, risk_score, opsional target_7d).
    tanggal: 'YYYY-MM-DD'. batas: hasil muat_batas_kabupaten. Sel digambar sebagai persegi 0,25 derajat dari titik
    pusat dan diwarnai menurut kategori peringkat harian; top_n sel teratas diberi nomor peringkat. Nilai skor
    tidak ditampilkan. tampilkan_target=True menandai (titik hitam) sel yang benar-benar punya hotspot pada
    t+1..t+7 (target_7d = 1); sel dengan target_7d kosong diarsir dan TIDAK dianggap 0.
    """
    hari = peringkat_harian(skor, tanggal)
    tgl = hari["date"].iloc[0]
    if tampilkan_target and "target_7d" not in hari.columns:
        raise ValueError("tampilkan_target=True memerlukan kolom target_7d di data skor risiko.")

    fig, ax = _kanvas(f"Prioritas patroli berdasarkan skor risiko, {tgl}\n(peringkat 1 = paling prioritas)",
                      batas, label_kabupaten=label_kabupaten)
    setengah = SISI_SEL / 2
    kotak = [Rectangle((r.lon_center - setengah, r.lat_center - setengah), SISI_SEL, SISI_SEL)
             for r in hari.itertuples()]
    warna = [WARNA_KATEGORI.get(k, WARNA_TANPA_SKOR) if isinstance(k, str) else WARNA_TANPA_SKOR
             for k in hari["kategori"]]
    ax.add_collection(PatchCollection(kotak, facecolors=warna, edgecolors="#999999", linewidths=0.3, zorder=2))

    teratas = (hari["peringkat"] <= top_n).fillna(False).to_numpy(dtype=bool)
    for r in hari[teratas].itertuples():
        ax.add_patch(Rectangle((r.lon_center - setengah, r.lat_center - setengah), SISI_SEL, SISI_SEL,
                               fill=False, edgecolor="black", linewidth=1.0, zorder=5))
        ax.text(r.lon_center, r.lat_center, str(int(r.peringkat)), ha="center", va="center", fontsize=7,
                fontweight="bold", zorder=6)

    legenda = [Patch(facecolor=WARNA_KATEGORI["tinggi"], edgecolor="#999999",
                     label=f"tinggi (peringkat 1-{BATAS_TINGGI_MAKS})"),
               Patch(facecolor=WARNA_KATEGORI["sedang"], edgecolor="#999999",
                     label=f"sedang ({BATAS_TINGGI_MAKS + 1}-{BATAS_SEDANG_MAKS})"),
               Patch(facecolor=WARNA_KATEGORI["rendah"], edgecolor="#999999",
                     label=f"rendah (> {BATAS_SEDANG_MAKS})")]
    if hari["risk_score"].isna().any():
        legenda.append(Patch(facecolor=WARNA_TANPA_SKOR, edgecolor="#999999", label="tanpa skor (kosong)"))
    if tampilkan_target:
        target = pd.to_numeric(hari["target_7d"], errors="coerce")
        positif = hari[target == 1]
        ax.scatter(positif["lon_center"] + 0.07, positif["lat_center"] - 0.07, s=22, color="black", zorder=7)
        tak_diketahui = hari[target.isna()]
        if len(tak_diketahui):
            kotak_nan = [Rectangle((r.lon_center - setengah, r.lat_center - setengah), SISI_SEL, SISI_SEL)
                         for r in tak_diketahui.itertuples()]
            ax.add_collection(PatchCollection(kotak_nan, facecolor="none", edgecolor="#666666", hatch="////",
                                              linewidths=0, zorder=4))
            legenda.append(Patch(facecolor="none", edgecolor="#666666", hatch="////",
                                 label="label belum diketahui (kosong, bukan 0)"))
        legenda.append(Line2D([0], [0], marker="o", color="none", markerfacecolor="black", markeredgecolor="black",
                              markersize=5, label="hotspot terdeteksi pada t+1...t+7 (target_7d = 1)"))
    ax.legend(handles=legenda, title="kategori", loc="lower left", fontsize=7.5, title_fontsize=8, framealpha=0.9)
    fig.text(0.01, 0.0, CATATAN_KAKI_PETA, fontsize=7.5, color="#444444", va="top")
    return fig



# ===== BAGIAN 9: PAPARAN SDG INDIKATIF =====
KAITAN_SDG = [
    {
        "sdg": "SDG 3 Kehidupan sehat",
        "target": "3.9 (penyakit akibat polusi udara)",
        "kaitan indikatif": "Kebakaran gambut menghasilkan asap. Peringkat sel dan ringkasan per kabupaten/kota "
                            "menunjukkan di mana dan kapan hotspot sering terdeteksi, sebagai bahan kesiapsiagaan.",
        "indikator di proyek ini": "hari ber-hotspot per kabupaten/kota dan per bulan",
        "tidak diklaim": "kualitas udara, jumlah kasus ISPA, atau korban",
    },
    {
        "sdg": "SDG 8 Pekerjaan layak dan pertumbuhan ekonomi",
        "target": "8.4 (efisiensi sumber daya)",
        "kaitan indikatif": "Peta prioritas membantu memusatkan patroli yang terbatas ke sel dengan peringkat "
                            "risiko tertinggi.",
        "indikator di proyek ini": "peringkat sel per hari dari risk_scores.csv",
        "tidak diklaim": "kerugian atau penghematan dalam rupiah",
    },
    {
        "sdg": "SDG 13 Penanganan perubahan iklim",
        "target": "13.1 (ketahanan terhadap bahaya terkait iklim)",
        "kaitan indikatif": "Peringatan dini 7 hari sebelum hotspot terdeteksi. Ringkasan tahunan menyandingkan "
                            "hari-sel ber-hotspot dengan curah hujan tiap tahun.",
        "indikator di proyek ini": "hari-sel ber-hotspot dan rata-rata curah hujan per tahun",
        "tidak diklaim": "emisi CO2 atau gas rumah kaca",
    },
    {
        "sdg": "SDG 15 Ekosistem daratan",
        "target": "15.1 dan 15.3 (ekosistem lahan basah, degradasi lahan)",
        "kaitan indikatif": "Sel dengan porsi gambut tinggi yang sering ber-hotspot menandai gambut yang paling "
                            "sering terpapar api.",
        "indikator di proyek ini": "peat_fraction_riau dan hari ber-hotspot per sel",
        "tidak diklaim": "luas lahan terbakar atau kehilangan keanekaragaman hayati",
    },
]

# Pola klaim terukur yang dilarang: angka yang menempel pada rupiah, emisi, luas, atau korban.
_ANGKA = r"\d[\d.,]*"
POLA_KLAIM = [
    rf"\bRp\.?\s*{_ANGKA}",
    rf"{_ANGKA}\s*(juta|miliar|triliun)?\s*rupiah",
    rf"{_ANGKA}\s*(juta|ribu)?\s*(ton|t|kt|Mt|Gt)\b\s*(CO2|CO₂|karbon|emisi)",
    rf"(CO2|CO₂|PM\s?2[.,]?5|emisi)[^\d\n]{{0,25}}{_ANGKA}\s*(ton|t|µg|ug|kg)",
    rf"{_ANGKA}\s*(ha|hektar|hektare)\b",
    rf"{_ANGKA}\s*(orang|jiwa|kasus|korban|pasien)",
    rf"(korban|kasus ISPA|kematian)[^\d\n]{{0,15}}{_ANGKA}",
]

WARNA_KELOMPOK = {
    "gambut tinggi, hotspot sering": "#b2182b",
    "gambut rendah, hotspot sering": "#ef8a62",
    "gambut tinggi, hotspot jarang": "#67a9cf",
    "gambut rendah, hotspot jarang": "#e0e0e0",
}


def cek_tanpa_klaim(teks):
    """Daftar potongan teks yang tampak seperti klaim angka rupiah/emisi/luas/korban (kosong = aman)."""
    temuan = []
    for pola in POLA_KLAIM:
        temuan += [m.group(0) for m in re.finditer(pola, teks, flags=re.IGNORECASE)]
    return temuan


def tabel_kaitan_sdg():
    return pd.DataFrame(KAITAN_SDG)


def hotspot_per_sel(panel, mulai=None, akhir=None):
    """Total deteksi dan banyak hari ber-hotspot per sel dalam rentang tanggal (inklusif).

    Hari dengan hotspot_count NaN (satelit tidak merekam) tidak dihitung, dan banyaknya dilaporkan di
    kolom hari_nan; tidak dianggap 0.
    """
    p = panel
    if mulai is not None:
        p = p[p["date"] >= mulai]
    if akhir is not None:
        p = p[p["date"] <= akhir]
    hs = pd.to_numeric(p["hotspot_count"], errors="coerce")
    return (p.assign(_hs=hs, _aktif=hs.gt(0), _nan=hs.isna())
            .groupby("grid_id")
            .agg(total_deteksi=("_hs", "sum"), hari_hotspot=("_aktif", "sum"), hari_nan=("_nan", "sum"))
            .reset_index())


def ringkasan_kabupaten(panel, sel):
    """Per kabupaten/kota: banyak sel, rata-rata porsi gambut, hari-sel ber-hotspot, dan pangsanya.

    sel: DataFrame sel gambut terpilih (grid_id, kabupaten, peat_fraction_riau). Hari dengan hotspot_count NaN
    tidak dihitung (bukan 0).
    """
    hs = hotspot_per_sel(panel)
    g = pd.DataFrame(sel[["grid_id", "kabupaten", "peat_fraction_riau"]]).merge(hs, on="grid_id", how="left")
    out = (g.groupby("kabupaten")
           .agg(sel=("grid_id", "size"), rata_porsi_gambut=("peat_fraction_riau", "mean"),
                hari_sel_hotspot=("hari_hotspot", "sum"), deteksi_hotspot=("total_deteksi", "sum"))
           .sort_values("hari_sel_hotspot", ascending=False))
    out["pangsa_hari_sel_hotspot"] = out["hari_sel_hotspot"] / out["hari_sel_hotspot"].sum()
    out["rata_porsi_gambut"] = out["rata_porsi_gambut"].round(3)
    return out.reset_index()


def ringkasan_tahunan(panel):
    """Per tahun: hari-sel ber-hotspot, deteksi, hari-sel tanpa rekaman, dan rata-rata hujan tahunan per sel."""
    p = panel.assign(tahun=panel["date"].str[:4])
    hs = pd.to_numeric(p["hotspot_count"], errors="coerce")
    out = (p.assign(_hs=hs, _aktif=hs.gt(0), _nan=hs.isna())
           .groupby("tahun")
           .agg(hari_sel_hotspot=("_aktif", "sum"), deteksi_hotspot=("_hs", "sum"), hari_sel_nan=("_nan", "sum")))
    # rata-rata per sel dari total hujan tahunan; tahun dengan hujan NaN di suatu sel -> sel itu tidak dihitung
    hujan = p.groupby(["tahun", "grid_id"])["rain_mm"].sum(min_count=1)
    lengkap = p.groupby(["tahun", "grid_id"])["rain_mm"].apply(lambda s: s.notna().all())
    out["rata_hujan_tahunan_mm"] = hujan[lengkap].groupby(level=0).mean().round(0)
    return out.reset_index()


def kelompok_overlay(sel, panel, batas_gambut=None, batas_hotspot=None):
    """Kelompok indikatif per sel: porsi gambut (tinggi/rendah) x hari ber-hotspot (sering/jarang).

    Batas bawaan = median di antara sel. "gambut tinggi, hotspot sering" = fokus indikatif SDG 13 dan 15.
    """
    hs = hotspot_per_sel(panel)
    g = pd.DataFrame(sel[["grid_id", "kabupaten", "peat_fraction_riau"]]).merge(hs, on="grid_id", how="left")
    bg = g["peat_fraction_riau"].median() if batas_gambut is None else batas_gambut
    bh = g["hari_hotspot"].median() if batas_hotspot is None else batas_hotspot
    tinggi = g["peat_fraction_riau"] >= bg
    sering = g["hari_hotspot"] >= bh
    g["kelompok"] = (tinggi.map({True: "gambut tinggi", False: "gambut rendah"}) + ", "
                     + sering.map({True: "hotspot sering", False: "hotspot jarang"}))
    g.attrs.update(batas_gambut=float(bg), batas_hotspot=float(bh))
    return g


def peta_overlay_sdg(sel, panel, batas, batas_gambut=None, batas_hotspot=None):
    """Peta kelompok indikatif (gambut x hotspot); sel digambar sebagai persegi 0,25 derajat. Mengembalikan Figure."""
    k = kelompok_overlay(sel, panel, batas_gambut, batas_hotspot)
    g = k[["grid_id", "kelompok"]].merge(sel[["grid_id", "lat_center", "lon_center"]], on="grid_id")
    fig, ax = _kanvas("Overlay indikatif SDG 13 & 15: porsi gambut × hari ber-hotspot", batas, label_kabupaten=True)
    setengah = SISI_SEL / 2
    kotak = [Rectangle((r.lon_center - setengah, r.lat_center - setengah), SISI_SEL, SISI_SEL)
             for r in g.itertuples()]
    ax.add_collection(PatchCollection(kotak, facecolors=[WARNA_KELOMPOK[x] for x in g["kelompok"]],
                                      edgecolors="#999999", linewidths=0.3, zorder=2))
    ax.legend(handles=[Patch(facecolor=c, edgecolor="#999999", label=n) for n, c in WARNA_KELOMPOK.items()],
              loc="lower left", fontsize=7.5,
              title=f"batas: gambut ≥ {k.attrs['batas_gambut']:.2f}, hotspot ≥ {k.attrs['batas_hotspot']:.0f} hari",
              title_fontsize=7.5)
    ax.text(0.01, 0.97, "Indikatif. Tanpa klaim luas terbakar, emisi, rupiah, atau korban.",
            transform=ax.transAxes, fontsize=6.5, color="#444444", va="top")
    return fig
