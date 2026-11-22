"""Overlay indikatif SDG 3, 8, 13, 15 (Y6), hanya dari besaran yang diukur proyek ini.

Kaitan SDG ditunjukkan lewat indikator yang memang ada di data: porsi gambut, hari ber-hotspot,
deteksi hotspot, curah hujan, dan kabupaten. Modul ini TIDAK menghitung atau menulis luas terbakar,
emisi (CO2/PM2.5), kerugian rupiah, atau korban/kasus ISPA; cek_tanpa_klaim() menolak teks seperti itu.

Pemakaian (notebook):
    from src.sdg import tabel_kaitan_sdg, ringkasan_kabupaten, ringkasan_tahunan, peta_overlay_sdg
"""
import re

import geopandas as gpd
import pandas as pd
from matplotlib.figure import Figure
from matplotlib.patches import Patch

from .peta import _kanvas, hotspot_per_sel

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

# Pola klaim terukur yang dilarang (aturan proyek 5): angka yang menempel pada rupiah, emisi, luas, atau korban.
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


def cek_tanpa_klaim(teks: str) -> list[str]:
    """Daftar potongan teks yang tampak seperti klaim angka rupiah/emisi/luas/korban (kosong = aman)."""
    temuan = []
    for pola in POLA_KLAIM:
        temuan += [m.group(0) for m in re.finditer(pola, teks, flags=re.IGNORECASE)]
    return temuan


def tabel_kaitan_sdg() -> pd.DataFrame:
    return pd.DataFrame(KAITAN_SDG)


def ringkasan_kabupaten(panel: pd.DataFrame, grid: pd.DataFrame) -> pd.DataFrame:
    """Per kabupaten/kota: banyak sel, rata-rata porsi gambut, hari-sel ber-hotspot, dan pangsanya.

    Hari dengan hotspot_count NaN tidak dihitung (bukan 0).
    """
    hs = hotspot_per_sel(panel)
    g = pd.DataFrame(grid[["grid_id", "kabupaten", "peat_fraction_riau"]]).merge(hs, on="grid_id", how="left")
    out = (g.groupby("kabupaten")
           .agg(sel=("grid_id", "size"), rata_porsi_gambut=("peat_fraction_riau", "mean"),
                hari_sel_hotspot=("hari_hotspot", "sum"), deteksi_hotspot=("total_deteksi", "sum"))
           .sort_values("hari_sel_hotspot", ascending=False))
    out["pangsa_hari_sel_hotspot"] = out["hari_sel_hotspot"] / out["hari_sel_hotspot"].sum()
    out["rata_porsi_gambut"] = out["rata_porsi_gambut"].round(3)
    return out.reset_index()


def ringkasan_tahunan(panel: pd.DataFrame) -> pd.DataFrame:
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


def kelompok_overlay(grid: pd.DataFrame, panel: pd.DataFrame, batas_gambut: float | None = None,
                     batas_hotspot: float | None = None) -> pd.DataFrame:
    """Kelompok indikatif per sel: porsi gambut (tinggi/rendah) x hari ber-hotspot (sering/jarang).

    Batas bawaan = median di antara sel grid. "gambut tinggi, hotspot sering" = fokus indikatif SDG 13 dan 15.
    """
    hs = hotspot_per_sel(panel)
    g = pd.DataFrame(grid[["grid_id", "kabupaten", "peat_fraction_riau"]]).merge(hs, on="grid_id", how="left")
    bg = g["peat_fraction_riau"].median() if batas_gambut is None else batas_gambut
    bh = g["hari_hotspot"].median() if batas_hotspot is None else batas_hotspot
    tinggi = g["peat_fraction_riau"] >= bg
    sering = g["hari_hotspot"] >= bh
    g["kelompok"] = (tinggi.map({True: "gambut tinggi", False: "gambut rendah"}) + ", "
                     + sering.map({True: "hotspot sering", False: "hotspot jarang"}))
    g.attrs.update(batas_gambut=float(bg), batas_hotspot=float(bh))
    return g


WARNA_KELOMPOK = {
    "gambut tinggi, hotspot sering": "#b2182b",
    "gambut rendah, hotspot sering": "#ef8a62",
    "gambut tinggi, hotspot jarang": "#67a9cf",
    "gambut rendah, hotspot jarang": "#e0e0e0",
}


def peta_overlay_sdg(grid: gpd.GeoDataFrame, panel: pd.DataFrame, kab: gpd.GeoDataFrame | None = None,
                     **batas) -> Figure:
    """Peta kelompok indikatif (gambut x hotspot) untuk bagian SDG di notebook."""
    k = kelompok_overlay(grid, panel, **batas)
    g = grid[["grid_id", "geometry"]].merge(k[["grid_id", "kelompok"]], on="grid_id")
    fig, ax = _kanvas("Overlay indikatif SDG 13 & 15: porsi gambut × hari ber-hotspot", kab)
    g.plot(ax=ax, color=[WARNA_KELOMPOK[x] for x in g["kelompok"]], edgecolor="#999999", linewidth=0.3)
    ax.legend(handles=[Patch(facecolor=c, edgecolor="#999999", label=n) for n, c in WARNA_KELOMPOK.items()],
              loc="lower left", fontsize=7.5,
              title=f"batas: gambut ≥ {k.attrs['batas_gambut']:.2f}, hotspot ≥ {k.attrs['batas_hotspot']:.0f} hari",
              title_fontsize=7.5)
    ax.text(0.01, 0.97, "Indikatif. Tanpa klaim luas terbakar, emisi, rupiah, atau korban.",
            transform=ax.transAxes, fontsize=6.5, color="#444444", va="top")
    return fig
