"""Utilitas bersama: path project, parameter, seed, label, metrik."""
from __future__ import annotations

import json
import random
import sys
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
RAW = DATA / "raw"
INTERIM = DATA / "interim"
ANNOT = DATA / "annotation"
PROCESSED = DATA / "processed"
OUT = ROOT / "outputs"
METRICS = OUT / "metrics"
FIGURES = OUT / "figures"
TABLES = OUT / "tables"
PREDS = OUT / "predictions"
MODELS = OUT / "models"

# Konsol Windows sering cp1252: paksa UTF-8 agar emoji di komentar tidak membuat crash.
for _s in (sys.stdout, sys.stderr):
    try:
        _s.reconfigure(encoding="utf-8")
    except Exception:
        pass


def ensure_dirs() -> None:
    for d in (RAW / "comments", INTERIM, ANNOT, PROCESSED, METRICS, FIGURES, TABLES, PREDS, MODELS):
        d.mkdir(parents=True, exist_ok=True)


def load_params() -> dict:
    with open(ROOT / "config" / "params.yaml", encoding="utf-8") as f:
        return yaml.safe_load(f)


PARAMS = load_params()
LABELS: list[str] = PARAMS["labels"]
LABEL2ID = {l: i for i, l in enumerate(LABELS)}
ID2LABEL = {i: l for l, i in LABEL2ID.items()}
VALID_ANNOT = set(LABELS) | {"buang"}

NEGATIONS = {"tidak", "tak", "enggak", "engga", "nggak", "ngga", "gak", "ga", "gk", "tdk",
             "bukan", "bkn", "jangan", "jgn", "belum", "blm", "tanpa"}


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


def compute_metrics(y_true, y_pred) -> dict:
    """Accuracy, precision/recall/F1 per kelas, dan macro (metrik utama BAB 3)."""
    from sklearn.metrics import accuracy_score, precision_recall_fscore_support

    labels = list(range(len(LABELS)))
    p, r, f, s = precision_recall_fscore_support(y_true, y_pred, labels=labels, zero_division=0)
    mp, mr, mf, _ = precision_recall_fscore_support(y_true, y_pred, labels=labels, average="macro", zero_division=0)
    out = {"accuracy": float(accuracy_score(y_true, y_pred)),
           "macro_precision": float(mp), "macro_recall": float(mr), "macro_f1": float(mf)}
    for i, lab in enumerate(LABELS):
        out[f"{lab}_precision"] = float(p[i])
        out[f"{lab}_recall"] = float(r[i])
        out[f"{lab}_f1"] = float(f[i])
        out[f"{lab}_support"] = int(s[i])
    return out


def confusion(y_true, y_pred) -> list[list[int]]:
    from sklearn.metrics import confusion_matrix
    return confusion_matrix(y_true, y_pred, labels=list(range(len(LABELS)))).tolist()


def save_json(obj, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


def load_json(path: Path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)
