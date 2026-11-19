# PEAT-SHIELD K64

Sistem peringatan dini berbasis machine learning untuk **risiko terdeteksinya hotspot VIIRS** pada
grid 0,25° di lahan gambut Riau dalam 7 hari ke depan. Keluarannya adalah skor risiko per
grid-hari, peta prioritas patroli, dan penjelasan SHAP. Proyek ini tidak memprediksi luas terbakar,
emisi, atau kerugian.

Proyek tim tiga orang (Nizham, Yosafat, Deftrian). Pembagian peran dan aturan kerja ada di
[CLAUDE.md](CLAUDE.md).

## Clone

```powershell
git clone <URL-repo> "PEAT-SHIELD K64"
cd "PEAT-SHIELD K64"
```

## Menyiapkan .venv (Windows PowerShell)

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python -m ipykernel install --user --name peat-shield-k64
```

Folder `data/` tidak ikut git. Data mentah diserahkan antar anggota tim sesuai kontrak di CLAUDE.md.
