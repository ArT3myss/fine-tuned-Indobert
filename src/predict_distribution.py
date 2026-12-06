"""Tahap I: model terbaik memprediksi komentar tidak berlabel -> distribusi sentimen.

    python src/predict_distribution.py
    -> outputs/predictions/unlabeled_pred.csv, outputs/tables/distribution_{overall,monthly}.csv,
       outputs/figures/distribution_{overall,monthly}.png

Model terbaik = macro-F1 test tertinggi (IndoBERT: rata-rata 5 seed). Bulan = tanggal KOMENTAR
(zona Asia/Jakarta). Hasil menggambarkan diskursus komentator YouTube, bukan opini populasi [11].
"""
from __future__ import annotations

import argparse

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402

from common import FIGURES, ID2LABEL, LABELS, METRICS, MODELS, PREDS, PROCESSED, TABLES, ensure_dirs, load_json  # noqa: E402
from preprocess import clean_for_bert, clean_for_tfidf  # noqa: E402

COLORS = {"positif": "#2e7d32", "netral": "#9e9e9e", "negatif": "#c62828"}


def pick_best(force: str | None) -> str:
    if force:
        return force
    scores = {}
    for k in ("svm", "nb", "knn"):
        p = METRICS / f"baseline_{k}.json"
        if p.exists():
            scores[k] = load_json(p)["macro_f1"]
    p = METRICS / "indobert_seeds.json"
    if p.exists():
        scores["indobert"] = load_json(p)["mean"]["macro_f1"]
    best = max(scores, key=scores.get)
    print("Macro-F1 test: " + ", ".join(f"{k}={v:.4f}" for k, v in scores.items()) + f" -> pakai {best}")
    return best


def predict_indobert(texts: list[str], model_dir) -> np.ndarray:
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(model_dir)
    model = AutoModelForSequenceClassification.from_pretrained(model_dir).to(dev).eval()
    max_len = load_json(METRICS / "indobert_token_stats.json")["max_length"] if (
        METRICS / "indobert_token_stats.json").exists() else 128
    preds = []
    with torch.no_grad():
        for i in range(0, len(texts), 64):
            enc = tok(texts[i:i + 64], truncation=True, max_length=max_len, padding=True, return_tensors="pt").to(dev)
            preds.append(model(**enc).logits.argmax(-1).cpu().numpy())
    return np.concatenate(preds) if preds else np.array([], dtype=int)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=["indobert", "svm", "nb", "knn"], default=None)
    ap.add_argument("--model-dir", default=str(MODELS / "indobert_best"))
    args = ap.parse_args()
    ensure_dirs()
    best = pick_best(args.model)

    df = pd.read_csv(PROCESSED / "unlabeled.csv", dtype={"comment_id": str}, keep_default_na=False)
    df["bert_text"] = df["text"].map(clean_for_bert)
    df = df[df["bert_text"].str.len() > 0].reset_index(drop=True)
    if best == "indobert":
        pred = predict_indobert(df["bert_text"].tolist(), args.model_dir)
    else:
        import joblib
        pred = joblib.load(MODELS / f"baseline_{best}.joblib").predict(df["text"].map(clean_for_tfidf))
    df["pred"] = [ID2LABEL[int(p)] for p in pred]
    df["model"] = best
    ts = pd.to_datetime(df["published_at"], utc=True, errors="coerce").dt.tz_convert("Asia/Jakarta")
    df["bulan"] = ts.dt.strftime("%Y-%m")
    df[["comment_id", "video_id", "is_reply", "published_at", "bulan", "text", "pred", "model"]].to_csv(
        PREDS / "unlabeled_pred.csv", index=False)

    overall = df["pred"].value_counts().reindex(LABELS, fill_value=0).rename_axis("label").reset_index(name="jumlah")
    overall["persen"] = (overall["jumlah"] / overall["jumlah"].sum() * 100).round(2)
    overall.to_csv(TABLES / "distribution_overall.csv", index=False)
    monthly = pd.crosstab(df["bulan"], df["pred"]).reindex(columns=LABELS, fill_value=0)
    monthly_pct = (monthly.div(monthly.sum(axis=1), axis=0) * 100).round(2)
    out_m = monthly.add_suffix("_n").join(monthly_pct.add_suffix("_persen"))
    out_m["total"] = monthly.sum(axis=1)
    out_m.to_csv(TABLES / "distribution_monthly.csv")
    print(f"Prediksi {len(df)} komentar tidak berlabel dengan model {best}")
    print(overall.to_string(index=False))
    print("\nPer bulan (tanggal komentar, %):")
    print(out_m[[f"{l}_persen" for l in LABELS] + ["total"]].to_string())

    fig, ax = plt.subplots(figsize=(4, 3), dpi=200)
    ax.bar(overall["label"], overall["persen"], color=[COLORS[l] for l in overall["label"]])
    for i, v in enumerate(overall["persen"]):
        ax.text(i, v + 0.8, f"{v:.1f}%", ha="center", fontsize=8)
    ax.set_ylabel("Share of comments (%)")
    ax.set_ylim(0, max(overall["persen"].max() * 1.15, 1))
    fig.tight_layout()
    fig.savefig(FIGURES / "distribution_overall.png")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6, 3.2), dpi=200)
    bottom = np.zeros(len(monthly_pct))
    for l in LABELS:
        ax.bar(monthly_pct.index, monthly_pct[l], bottom=bottom, label=l, color=COLORS[l])
        bottom += monthly_pct[l].values
    for i, n in enumerate(monthly.sum(axis=1)):
        ax.text(i, 101, f"n={n}", ha="center", fontsize=7)
    ax.set_ylim(0, 108)
    ax.set_ylabel("Share of comments (%)")
    ax.legend(fontsize=7, ncol=3, loc="lower center", bbox_to_anchor=(0.5, -0.32))
    plt.xticks(rotation=45, fontsize=7)
    fig.tight_layout()
    fig.savefig(FIGURES / "distribution_monthly.png")
    plt.close(fig)
    print("Grafik: outputs/figures/distribution_overall.png, distribution_monthly.png")


if __name__ == "__main__":
    main()
