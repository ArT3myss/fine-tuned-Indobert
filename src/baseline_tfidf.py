"""Tahap F: baseline TF-IDF (unigram + bigram) + LinearSVC, Complement Naive Bayes, k-NN.

    python src/baseline_tfidf.py
    -> outputs/metrics/baseline_<model>.json, outputs/tables/baseline_cv.csv,
       outputs/predictions/test_<model>.csv, outputs/models/baseline_<model>.joblib

Tuning: GridSearchCV 5-fold stratified pada data TRAIN saja, scoring macro-F1 (BAB 3).
Class weight: hanya LinearSVC (NB dan k-NN tidak mendukung class_weight; ComplementNB
dipilih karena lebih tahan ketidakseimbangan kelas).
"""
from __future__ import annotations

import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.naive_bayes import ComplementNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

from common import (ID2LABEL, LABEL2ID, METRICS, MODELS, PARAMS, PREDS, PROCESSED, TABLES,
                    compute_metrics, confusion, ensure_dirs, save_json)

TFIDF_GRID = {"tfidf__min_df": [1, 2]}
MODELS_SPEC = {
    "svm": (LinearSVC(class_weight="balanced", max_iter=10000),
            {"clf__C": [0.01, 0.1, 1, 10]}),
    "nb": (ComplementNB(), {"clf__alpha": [0.1, 0.5, 1.0]}),
    "knn": (KNeighborsClassifier(metric="cosine"),
            {"clf__n_neighbors": [3, 5, 7, 11], "clf__weights": ["uniform", "distance"]}),
}


def main() -> None:
    ensure_dirs()
    seed = PARAMS["seed"]
    tr = pd.read_csv(PROCESSED / "train.csv", dtype={"comment_id": str}, keep_default_na=False)
    te = pd.read_csv(PROCESSED / "test.csv", dtype={"comment_id": str}, keep_default_na=False)
    ytr, yte = tr["label"].map(LABEL2ID).values, te["label"].map(LABEL2ID).values
    cv = StratifiedKFold(n_splits=PARAMS["baseline"]["cv_folds"], shuffle=True, random_state=seed)

    cv_rows, summary = [], []
    for name, (clf, grid) in MODELS_SPEC.items():
        pipe = Pipeline([("tfidf", TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True)), ("clf", clf)])
        gs = GridSearchCV(pipe, {**TFIDF_GRID, **grid}, scoring="f1_macro", cv=cv, n_jobs=-1, refit=True)
        gs.fit(tr["tfidf_text"], ytr)
        pred = gs.predict(te["tfidf_text"])
        m = compute_metrics(yte, pred)
        m.update({"model": name, "best_params": gs.best_params_, "cv_macro_f1": float(gs.best_score_),
                  "confusion_matrix": confusion(yte, pred)})
        save_json(m, METRICS / f"baseline_{name}.json")
        joblib.dump(gs.best_estimator_, MODELS / f"baseline_{name}.joblib")
        te.assign(pred=[ID2LABEL[p] for p in pred])[["comment_id", "text", "label", "pred"]].to_csv(
            PREDS / f"test_{name}.csv", index=False)
        cv_rows.append({"model": name, "cv_macro_f1": round(gs.best_score_, 4),
                        "best_params": str(gs.best_params_)})
        summary.append({"model": name, "accuracy": m["accuracy"], "macro_f1": m["macro_f1"],
                        **{f"{l}_f1": m[f"{l}_f1"] for l in PARAMS["labels"]}})

    pd.DataFrame(cv_rows).to_csv(TABLES / "baseline_cv.csv", index=False)
    out = pd.DataFrame(summary).round(4)
    print("Hasil baseline di TEST:")
    print(out.to_string(index=False))
    print(pd.DataFrame(cv_rows).to_string(index=False))
    print("Disimpan: outputs/metrics/baseline_*.json")


if __name__ == "__main__":
    main()
