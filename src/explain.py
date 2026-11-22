"""Penjelasan SHAP untuk model terpilih, pada data VALIDASI (2024) saja.

SHAP menjelaskan perilaku model, BUKAN sebab-akibat. Skor adalah "skor risiko" (predict_proba[:, 1]),
bukan probabilitas terkalibrasi. Satuan nilai SHAP: log-odds (margin XGBoost).

Test 2025 tidak dibaca: tabel dibaca dengan train.load_train_val_table (baris 2025 dibuang sejak
chunk pertama) dan fungsi-fungsi di sini hanya bekerja pada baris yang diberikan.

Pemakaian:  python -m src.explain [--table PATH] [--out-root DIR]
"""
import argparse
import json
from pathlib import Path

import joblib
import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import xgboost as xgb  # noqa: E402
from xgboost import XGBClassifier  # noqa: E402

from src import train  # noqa: E402
from src.config import ROOT  # noqa: E402
from src.split import split_by_time  # noqa: E402

SAMPLE_SIZE = 5000
SEED = 42
TOP_FEATURES = 10
ADDITIVITY_TOL = 1e-3
CASE_LABELS = {"tp": "TP (terdeteksi benar)", "fp": "FP (alarm palsu)", "fn": "FN (terlewat)"}
MODEL_NOTE = "SHAP menjelaskan perilaku model, bukan sebab-akibat."


# ------------------------------------------------------------------ memuat

def load_artifacts(out_root=ROOT):
    """Muat models/selected_model.joblib dan outputs/validation_run.json."""
    out_root = Path(out_root)
    pipeline = joblib.load(out_root / "models" / "selected_model.joblib")
    run = json.loads((out_root / "outputs" / "validation_run.json").read_text(encoding="utf-8"))
    return pipeline, run


def get_xgb_model(pipeline):
    """Langkah terakhir pipeline; harus XGBClassifier."""
    model = pipeline.steps[-1][1]
    if not isinstance(model, XGBClassifier):
        raise ValueError(f"Penjelasan ini untuk model XGBoost; model terpilih adalah {type(model).__name__}.")
    return model


def impute_features(pipeline, frame, features):
    """Terapkan imputer pipeline (sudah dilatih di train) ke fitur `frame`. NaN -> median train."""
    imputed = pipeline.named_steps["imputer"].transform(frame[list(features)])
    return pd.DataFrame(imputed, columns=list(features), index=frame.index)


# ------------------------------------------------------------------ nilai SHAP

def _import_shap():
    try:
        import shap
        return shap
    except Exception:       # paket tidak ada / tidak kompatibel -> pakai cadangan xgboost
        return None


def compute_shap(model, X, use_shap=True):
    """Nilai SHAP (n baris x n fitur, log-odds) dan nilai dasar. Mengembalikan (values, base, metode).

    Utama: shap.TreeExplainer. Cadangan (bila shap tidak bisa diimpor atau use_shap=False):
    Booster.predict(pred_contribs=True) dari xgboost; kolom terakhirnya adalah nilai dasar.
    """
    values_in = np.asarray(X, dtype=float)
    shap = _import_shap() if use_shap else None
    if shap is not None:
        explainer = shap.TreeExplainer(model)
        values = np.asarray(explainer.shap_values(values_in), dtype=float)
        base = float(np.ravel(explainer.expected_value)[0])
        return values, base, "shap.TreeExplainer"
    contribs = model.get_booster().predict(xgb.DMatrix(values_in), pred_contribs=True)
    return contribs[:, :-1], float(contribs[0, -1]), "xgboost Booster.predict(pred_contribs=True)"


def check_additivity(model, X, values, base, tol=ADDITIVITY_TOL):
    """Jumlah SHAP + nilai dasar harus sama dengan margin model; kembalikan selisih maksimum."""
    margin = model.predict(np.asarray(X, dtype=float), output_margin=True)
    gap = float(np.max(np.abs(values.sum(axis=1) + base - margin)))
    if gap > tol:
        raise ValueError(f"SHAP tidak aditif terhadap margin model (selisih maksimum {gap:.2e} > {tol}).")
    return gap


def sample_rows(n_rows, n_sample=SAMPLE_SIZE, seed=SEED):
    """Posisi baris acak (terurut) untuk plot ringkasan; seed tetap."""
    rng = np.random.default_rng(seed)
    return np.sort(rng.choice(n_rows, size=min(n_sample, n_rows), replace=False))


def importance_frame(values, features):
    """Rata-rata |SHAP| semua fitur, terurut menurun."""
    table = pd.DataFrame({"fitur": list(features), "mean_abs_shap": np.abs(values).mean(axis=0)})
    return table.sort_values(["mean_abs_shap", "fitur"], ascending=[False, True]).reset_index(drop=True)


# ------------------------------------------------------------------ kasus TP / FP / FN

def select_cases(scored, threshold):
    """Satu kasus deterministik per jenis di val. Mengembalikan {"tp","fp","fn"} -> label indeks atau None.

    TP: skor tertinggi di antara positif yang terdeteksi; FP: skor tertinggi di antara alarm palsu;
    FN: skor terendah di antara positif yang terlewat. Seri diurutkan menurut grid_id lalu date.
    `scored` berkolom grid_id, date, risk_score, target_7d dengan indeks unik.
    """
    predicted = scored["risk_score"] >= threshold
    positive = scored["target_7d"] == 1
    masks = {"tp": (predicted & positive, False), "fp": (predicted & ~positive, False),
             "fn": (~predicted & positive, True)}
    chosen = {}
    for kind, (mask, ascending) in masks.items():
        sub = scored[mask]
        if sub.empty:
            chosen[kind] = None
            continue
        order = sub.sort_values(["risk_score", "grid_id", "date"], ascending=[ascending, True, True],
                                kind="stable")
        chosen[kind] = order.index[0]
    return chosen


def build_case_table(scored, original, values, features, threshold, k=3):
    """Daftar FP dan FN dengan k fitur ber-|SHAP| terbesar (nama, nilai asli, SHAP bertanda).

    `values` sejajar baris dengan `scored` (posisi sama). Urutan: FN lalu FP, skor menurun.
    """
    predicted = (scored["risk_score"] >= threshold).to_numpy()
    positive = (scored["target_7d"] == 1).to_numpy()
    kinds = np.where(predicted & ~positive, "FP", np.where(~predicted & positive, "FN", ""))
    rows = np.flatnonzero(kinds != "")
    abs_vals = np.abs(values[rows])
    top = np.argsort(-abs_vals, axis=1, kind="stable")[:, :k]
    feat = np.asarray(list(features))
    raw = original[list(features)].to_numpy(dtype=float)[rows]

    table = pd.DataFrame({
        "jenis": kinds[rows],
        "grid_id": scored["grid_id"].to_numpy()[rows],
        "date": pd.to_datetime(scored["date"]).dt.strftime("%Y-%m-%d").to_numpy()[rows],
        "risk_score": scored["risk_score"].to_numpy()[rows],
        "target_7d": scored["target_7d"].to_numpy()[rows].astype(int),
    })
    for j in range(k):
        table[f"fitur_{j + 1}"] = feat[top[:, j]]
        table[f"nilai_{j + 1}"] = np.take_along_axis(raw, top[:, [j]], axis=1)[:, 0]
        table[f"shap_{j + 1}"] = np.take_along_axis(values[rows], top[:, [j]], axis=1)[:, 0]
    table["_urut"] = table["jenis"].map({"FN": 0, "FP": 1})
    table = table.sort_values(["_urut", "risk_score", "grid_id", "date"],
                              ascending=[True, False, True, True], kind="stable")
    return table.drop(columns="_urut").reset_index(drop=True)


# ------------------------------------------------------------------ gambar

def _save(fig, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_importance(importance, path, n_rows, top=TOP_FEATURES):
    head = importance.head(top).iloc[::-1]
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.barh(head["fitur"], head["mean_abs_shap"], color="#3b6ea5")
    ax.set_xlabel("rata-rata |SHAP| (log-odds)")
    ax.set_title(f"{top} fitur teratas menurut rata-rata |SHAP| (sampel {n_rows} baris val 2024)", fontsize=10)
    _save(fig, Path(path))


def plot_beeswarm(values, original, features, path, title, use_shap=True, max_display=15):
    """Beeswarm SHAP. Warna = nilai fitur asli (abu-abu = NaN asli, sebelum imputasi)."""
    shap = _import_shap() if use_shap else None
    if shap is not None:
        shap.summary_plot(values, original[list(features)].to_numpy(dtype=float), feature_names=list(features),
                          max_display=max_display, show=False)
        fig = plt.gcf()
        fig.axes[0].set_title(title, fontsize=10)
        _save(fig, Path(path))
        return
    # cadangan tanpa paket shap: strip plot sederhana
    order = np.argsort(-np.abs(values).mean(axis=0))[:max_display][::-1]
    rng = np.random.default_rng(SEED)
    fig, ax = plt.subplots(figsize=(8, 0.4 * len(order) + 1.5))
    raw = original[list(features)].to_numpy(dtype=float)
    for pos, j in enumerate(order):
        col = raw[:, j]
        lo, hi = np.nanmin(col), np.nanmax(col)
        norm = (col - lo) / (hi - lo) if hi > lo else np.zeros_like(col)
        colors = np.where(np.isnan(norm)[:, None], np.array([[0.7, 0.7, 0.7, 1.0]]),
                          plt.cm.coolwarm(np.nan_to_num(norm)))
        ax.scatter(values[:, j], pos + rng.uniform(-0.25, 0.25, len(col)), c=colors, s=4)
    ax.set_yticks(range(len(order)), [list(features)[j] for j in order])
    ax.axvline(0, color="grey", lw=0.8)
    ax.set_xlabel("nilai SHAP (log-odds)")
    ax.set_title(title, fontsize=10)
    _save(fig, Path(path))


def plot_waterfall(row_values, base, row_original, features, title, path, use_shap=True, max_display=10):
    """Waterfall satu baris (log-odds). row_original = nilai fitur asli (boleh NaN)."""
    shap = _import_shap() if use_shap else None
    if shap is not None:
        explanation = shap.Explanation(values=np.asarray(row_values, dtype=float), base_values=base,
                                       data=np.asarray(row_original, dtype=float), feature_names=list(features))
        shap.plots.waterfall(explanation, max_display=max_display, show=False)
        fig = plt.gcf()
        fig.suptitle(title, fontsize=10, y=1.02)
        _save(fig, Path(path))
        return
    order = np.argsort(-np.abs(row_values))[:max_display][::-1]
    fig, ax = plt.subplots(figsize=(8, 0.4 * len(order) + 1.5))
    running = base
    for pos, j in enumerate(order):
        ax.barh(pos, row_values[j], left=running, color="#c0392b" if row_values[j] > 0 else "#2e6fb0")
        running += row_values[j]
    ax.set_yticks(range(len(order)),
                  [f"{list(features)[j]} = {np.asarray(row_original, dtype=float)[j]:.3g}" for j in order])
    ax.axvline(base, color="grey", lw=0.8, ls="--")
    ax.set_xlabel("log-odds (garis putus-putus = nilai dasar)")
    ax.set_title(title, fontsize=10)
    _save(fig, Path(path))


# ------------------------------------------------------------------ catatan

def write_notes(path, info):
    """Tulis shap_catatan.md (cara membaca dan keterbatasan)."""
    top = ", ".join(f"{r.fitur} ({r.mean_abs_shap:.3f})" for r in info["importance"].head(TOP_FEATURES).itertuples())
    cases = "\n".join(
        f"- {CASE_LABELS[k]}: " + (f"`{c['grid_id']}`, {c['date']}, skor risiko {c['risk_score']:.3f}"
                                   if c else "tidak ada kasus")
        for k, c in info["cases"].items())
    text = f"""# Catatan SHAP — validasi 2024

**{MODEL_NOTE}** Nilai SHAP menunjukkan bagaimana model yang sudah dilatih menghitung skornya,
tidak menunjukkan apa yang menyebabkan hotspot. Skor adalah *skor risiko* (`predict_proba[:, 1]`),
bukan probabilitas terkalibrasi.

## Ringkasan
- Model: `{info['model_name']}`; fitur: {info['n_features']}; metode SHAP: {info['method']}.
- Data: validasi 2024 saja, {info['n_val']} baris; sampel acak {info['n_sample']} baris (seed {SEED}) untuk
  `shap_ringkasan.png`, `shap_penting.png`, dan `shap_penting.csv`.
- Ambang (dari `validation_run.json`): {info['threshold']:.4f}. Pada ambang ini di val:
  TP {info['tp']}, FP {info['fp']}, FN {info['fn']}, TN {info['tn']}
  (cocok dengan `validation_run.json`: {'ya' if info['matches_run'] else 'TIDAK — periksa'}).
- Selisih maksimum |jumlah SHAP + nilai dasar - margin model|: {info['additivity_gap']:.2e}.
- 10 fitur teratas (rata-rata |SHAP|, log-odds): {top}.

## Cara membaca
- Satuan: log-odds (margin XGBoost). Untuk satu baris, nilai dasar + jumlah SHAP semua fitur = margin;
  skor risiko = sigmoid(margin). Nilai SHAP positif menaikkan skor baris itu relatif terhadap nilai dasar,
  negatif menurunkannya.
- `shap_ringkasan.png` (beeswarm): satu titik = satu baris; posisi horizontal = nilai SHAP; warna = nilai fitur
  asli (abu-abu = nilai kosong asli sebelum imputasi).
- `shap_penting.png` / `shap_penting.csv`: rata-rata |SHAP| per fitur (urutan pentingnya fitur bagi model, bukan arah).
- `shap_waterfall_tp/fp/fn.png`: satu kasus per jenis, dipilih deterministik: TP skor tertinggi, FP skor
  tertinggi, FN skor terendah (seri: grid_id lalu tanggal).
{cases}
- `kasus_fp_fn.csv`: semua FP dan FN di val dengan tiga fitur ber-|SHAP| terbesar (nama, nilai asli, SHAP).

## Keterbatasan
1. **Bukan sebab-akibat.** SHAP hanya menguraikan perilaku model pada data 2024; fitur yang menaikkan skor
   tidak berarti fitur itu penyebab hotspot, dan tidak boleh dipakai untuk klaim intervensi.
2. **Fitur berkorelasi.** `rain_7d`/`rain_14d`/`rain_mm` dan `soil_moisture_0_7`/`soil_moisture_7d`/
   `soil_moisture_7_28` membawa informasi yang mirip; SHAP membagi kredit di antara mereka sehingga nilai satu
   fitur tidak bisa dibaca terpisah.
3. **lat_center / lon_center** bisa mewakili lokasi sel yang sering terdeteksi hotspot pada 2019-2023
   (identitas sel), bukan sifat fisik tempat itu.
4. **Imputasi median.** NaN diganti median train sebelum masuk model (terutama `hotspot_days_prev7` dan
   kelembapan tanah). SHAP baris-baris itu mencerminkan nilai median, bukan fakta bahwa datanya kosong.
5. **Skor risiko bukan probabilitas.** Model dilatih dengan `scale_pos_weight` dan belum dikalibrasi.
6. **Hanya validasi 2024.** Pola ini tidak otomatis berlaku untuk 2025 atau wilayah lain. Hotspot terdeteksi
   bukan kebakaran pasti; label 0 berarti tidak terdeteksi.
"""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


# ------------------------------------------------------------------ alur utama

def explain_validation(pipeline, run, val, out_dir, n_sample=SAMPLE_SIZE, seed=SEED, use_shap=True):
    """Hitung SHAP untuk baris `val` (hanya baris yang diberikan) dan tulis semua keluaran ke out_dir.

    pipeline: Pipeline terlatih (imputer + XGBClassifier); run: dict validation_run.json
    (kunci "features", "threshold", dst.). Mengembalikan dict ringkasan.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    features = list(run["features"])
    threshold = float(run["threshold"])
    model = get_xgb_model(pipeline)
    if model.n_features_in_ != len(features):
        raise ValueError("Jumlah fitur di validation_run.json tidak sama dengan model.")
    val = val.reset_index(drop=True)

    X = impute_features(pipeline, val, features)
    values, base, method = compute_shap(model, X, use_shap=use_shap)
    if values.shape != (len(val), len(features)):
        raise ValueError(f"Bentuk SHAP {values.shape} tidak sama dengan ({len(val)}, {len(features)}).")
    gap = check_additivity(model, X, values, base)

    scored = val[["grid_id", "date", "target_7d"]].copy()
    scored["risk_score"] = train._score(pipeline, val, features)
    scored["target_7d"] = scored["target_7d"].astype(int)
    predicted = scored["risk_score"] >= threshold
    positive = scored["target_7d"] == 1
    counts = {"tp": int((predicted & positive).sum()), "fp": int((predicted & ~positive).sum()),
              "fn": int((~predicted & positive).sum()), "tn": int((~predicted & ~positive).sum())}
    selected_metrics = run.get("candidates", {}).get(run.get("selected_model"), {}).get("metrics", {})
    matches_run = all(selected_metrics.get(k) == v for k, v in counts.items()) if selected_metrics else False

    sample = sample_rows(len(val), n_sample, seed)
    importance = importance_frame(values[sample], features)
    importance.to_csv(out_dir / "shap_penting.csv", index=False)
    plot_importance(importance, out_dir / "shap_penting.png", len(sample))
    plot_beeswarm(values[sample], val.iloc[sample], features, out_dir / "shap_ringkasan.png",
                  f"Ringkasan SHAP, sampel {len(sample)} baris val 2024 (perilaku model, bukan sebab-akibat)",
                  use_shap=use_shap)

    case_rows = select_cases(scored, threshold)
    cases = {}
    for kind, row_id in case_rows.items():
        if row_id is None:
            cases[kind] = None
            continue
        row = scored.loc[row_id]
        date = pd.Timestamp(row["date"]).strftime("%Y-%m-%d")
        cases[kind] = {"grid_id": row["grid_id"], "date": date, "risk_score": float(row["risk_score"]),
                       "target_7d": int(row["target_7d"])}
        title = (f"{CASE_LABELS[kind]} — {row['grid_id']}, {date} | skor risiko {row['risk_score']:.3f} "
                 f"(ambang {threshold:.3f}) | target_7d={int(row['target_7d'])}")
        plot_waterfall(values[row_id], base, val.loc[row_id, features].to_numpy(dtype=float), features,
                       title, out_dir / f"shap_waterfall_{kind}.png", use_shap=use_shap)

    build_case_table(scored, val, values, features, threshold).to_csv(out_dir / "kasus_fp_fn.csv", index=False)

    info = {"model_name": run.get("selected_model", type(model).__name__), "n_features": len(features),
            "method": method, "n_val": len(val), "n_sample": len(sample), "threshold": threshold,
            **counts, "matches_run": matches_run, "additivity_gap": gap,
            "importance": importance, "cases": cases, "base_value": base}
    write_notes(out_dir / "shap_catatan.md", info)
    return info


def run_explain(table_path=train.TABLE_PATH, out_root=ROOT, use_shap=True):
    """Muat artefak dan data val (tanpa 2025), lalu tulis keluaran ke <out_root>/outputs."""
    out_root = Path(out_root)
    pipeline, run = load_artifacts(out_root)
    parts = split_by_time(train.load_train_val_table(table_path))
    val = parts["val"]
    del parts
    return explain_validation(pipeline, run, val, out_root / "outputs", use_shap=use_shap)


def main(argv=None):
    parser = argparse.ArgumentParser(description="SHAP model terpilih pada validasi 2024.")
    parser.add_argument("--table", default=str(train.TABLE_PATH), help="path model_table.csv")
    parser.add_argument("--out-root", default=str(ROOT), help="folder dasar (models/, outputs/)")
    args = parser.parse_args(argv)

    info = run_explain(args.table, args.out_root)
    print(f"Model {info['model_name']} | metode: {info['method']} | val {info['n_val']} baris, sampel {info['n_sample']}")
    print(info["importance"].head(TOP_FEATURES).round(4).to_string(index=False))
    print(f"Ambang {info['threshold']:.4f}: TP {info['tp']}, FP {info['fp']}, FN {info['fn']}, TN {info['tn']} "
          f"(cocok dengan validation_run.json: {info['matches_run']})")
    for kind, case in info["cases"].items():
        print(f"  {kind.upper()}: {case}")


if __name__ == "__main__":
    main()
