"""Tahap H: tabel hasil utama, confusion matrix, dan analisis kesalahan untuk BAB 4.

    python src/evaluate.py
    -> outputs/tables/results_main.csv (+ .md), outputs/figures/cm_<model>.png,
       outputs/tables/errors_sample.csv, outputs/tables/subset_negasi_balasan.csv
"""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from common import (FIGURES, LABEL2ID, LABELS, METRICS, PREDS, PROCESSED, TABLES, compute_metrics,  # noqa: E402
                    ensure_dirs, load_json)
from preprocess import has_negation  # noqa: E402

NAMES = {"svm": "TF-IDF + Linear SVM", "nb": "TF-IDF + Complement NB", "knn": "TF-IDF + k-NN",
         "indobert": "IndoBERT (indobert-base-p2)"}
COLS = ["accuracy"] + [f"{l}_{m}" for l in LABELS for m in ("precision", "recall", "f1")] + ["macro_f1"]


def plot_cm(cm, title, path):
    cm = np.array(cm, dtype=float)
    norm = cm / cm.sum(axis=1, keepdims=True).clip(min=1)
    fig, ax = plt.subplots(figsize=(4.2, 3.6), dpi=200)
    ax.imshow(norm, cmap="Blues", vmin=0, vmax=1)
    for i in range(len(LABELS)):
        for j in range(len(LABELS)):
            ax.text(j, i, f"{norm[i, j]:.2f}\n({int(cm[i, j])})", ha="center", va="center", fontsize=8,
                    color="white" if norm[i, j] > 0.6 else "black")
    ax.set_xticks(range(len(LABELS)), LABELS)
    ax.set_yticks(range(len(LABELS)), LABELS)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title(title, fontsize=9)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def main() -> None:
    ensure_dirs()
    rows = []
    for key in ("svm", "nb", "knn"):
        p = METRICS / f"baseline_{key}.json"
        if p.exists():
            m = load_json(p)
            rows.append({"model": NAMES[key], **{c: f"{m[c]:.4f}" for c in COLS}, "_macro": m["macro_f1"]})
            plot_cm(m["confusion_matrix"], NAMES[key], FIGURES / f"cm_{key}.png")

    ib_path = METRICS / "indobert_seeds.json"
    ib = load_json(ib_path) if ib_path.exists() else None
    if ib:
        rows.append({"model": NAMES["indobert"] + f" ({len(ib['seeds'])} seeds)",
                     **{c: f"{ib['mean'][c]:.4f} ± {ib['std'][c]:.4f}" for c in COLS},
                     "_macro": ib["mean"]["macro_f1"]})
        best = next(r for r in ib["per_seed"] if r["seed"] == ib["best_seed_by_val"])
        plot_cm(best["confusion_matrix"], f"IndoBERT (seed {best['seed']})", FIGURES / "cm_indobert.png")

    if not rows:
        raise SystemExit("Belum ada hasil model. Jalankan baseline_tfidf.py / train_indobert.py dulu.")
    res = pd.DataFrame(rows).sort_values("_macro", ascending=False).drop(columns="_macro")
    res.to_csv(TABLES / "results_main.csv", index=False)
    try:
        md = res.to_markdown(index=False)  # butuh paket "tabulate"
    except ImportError:
        md = res.to_string(index=False)
    (TABLES / "results_main.md").write_text(md, encoding="utf-8")
    print("Hasil utama di TEST (urut macro-F1):")
    print(res[["model", "accuracy", "netral_recall", "netral_f1", "macro_f1"]].to_string(index=False))

    # Analisis negasi & balasan + contoh kesalahan: SVM vs IndoBERT (seed terbaik di validation)
    svm_p = PREDS / "test_svm.csv"
    if ib and svm_p.exists():
        test = pd.read_csv(PROCESSED / "test.csv", dtype={"comment_id": str}, keep_default_na=False)
        svm = pd.read_csv(svm_p, dtype={"comment_id": str})[["comment_id", "pred"]].rename(columns={"pred": "pred_svm"})
        bert = pd.read_csv(PREDS / f"test_indobert_seed{ib['best_seed_by_val']}.csv", dtype={"comment_id": str})[
            ["comment_id", "pred"]].rename(columns={"pred": "pred_indobert"})
        d = test.merge(svm, on="comment_id").merge(bert, on="comment_id")
        d["ada_negasi"] = d["text"].map(has_negation)
        sub = []
        for name, mask in [("semua", d.index == d.index), ("mengandung negasi", d["ada_negasi"]),
                           ("tanpa negasi", ~d["ada_negasi"]), ("top-level", ~d["is_reply"].astype(bool)),
                           ("balasan", d["is_reply"].astype(bool))]:
            s = d[mask]
            if len(s) == 0:
                continue
            y = s["label"].map(LABEL2ID)
            sub.append({"subset": name, "n": len(s),
                        "svm_macro_f1": compute_metrics(y, s["pred_svm"].map(LABEL2ID))["macro_f1"],
                        "indobert_macro_f1": compute_metrics(y, s["pred_indobert"].map(LABEL2ID))["macro_f1"]})
        sub = pd.DataFrame(sub).round(4)
        sub.to_csv(TABLES / "subset_negasi_balasan.csv", index=False)
        print("\nMacro-F1 per subset (test):")
        print(sub.to_string(index=False))

        def kategori(r):
            if r.pred_svm != r.label and r.pred_indobert == r.label:
                return "SVM salah, IndoBERT benar"
            if r.pred_svm == r.label and r.pred_indobert != r.label:
                return "SVM benar, IndoBERT salah"
            if r.pred_svm != r.label and r.pred_indobert != r.label:
                return "keduanya salah"
            return None
        d["kategori"] = d.apply(kategori, axis=1)
        err = d[d["kategori"].notna()]
        err = err.sort_values(["kategori", "ada_negasi"], ascending=[True, False])
        err[["kategori", "ada_negasi", "is_reply", "text", "label", "pred_svm", "pred_indobert"]].to_csv(
            TABLES / "errors_sample.csv", index=False)
        print(f"\nContoh kesalahan: {len(err)} baris -> outputs/tables/errors_sample.csv")
        print(err["kategori"].value_counts().to_string())


if __name__ == "__main__":
    main()
