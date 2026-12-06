"""Tahap C: buat lembar anotasi Excel.

    python src/make_annotation_sheet.py
    -> data/annotation/anotasi_aditya.xlsx        (sheet "anotasi": n_label baris, sheet "cadangan")
    -> data/annotation/anotasi_claude_subset.xlsx (20% acak dari sheet "anotasi", untuk kappa, tanpa label)

Sampel diambil proporsional per video (systematic stratified sampling, seed tetap).
Komentar lain yang tidak diambil tetap disimpan dan nanti menjadi data tidak berlabel.
"""
from __future__ import annotations

import sys

import numpy as np
import pandas as pd

from common import ANNOT, INTERIM, PARAMS, RAW, ROOT, ensure_dirs

ANNOT_LABELS = ["positif", "negatif", "netral", "buang"]
SHEET_COLS = ["no", "comment_id", "video_judul", "is_reply", "komentar_induk", "text", "label", "catatan"]


def proportional_order(df: pd.DataFrame, seed: int) -> pd.DataFrame:
    """Urutkan sehingga setiap awalan (n baris pertama) proporsional terhadap ukuran tiap video."""
    rng = np.random.default_rng(seed)
    df = df.sample(frac=1, random_state=seed).copy()
    rank = df.groupby("video_id").cumcount()
    size = df.groupby("video_id")["comment_id"].transform("size")
    df["_key"] = (rank + rng.random(len(df))) / size
    return df.sort_values("_key").drop(columns="_key")


def write_sheet(xw, df: pd.DataFrame, name: str) -> None:
    from openpyxl.styles import Alignment
    from openpyxl.worksheet.datavalidation import DataValidation

    out = df.reindex(columns=SHEET_COLS)
    out.to_excel(xw, index=False, sheet_name=name)
    ws = xw.sheets[name]
    dv = DataValidation(type="list", formula1='"' + ",".join(ANNOT_LABELS) + '"', allow_blank=True,
                        showErrorMessage=True, errorTitle="Label tidak valid",
                        error="Pilih: " + ", ".join(ANNOT_LABELS))
    ws.add_data_validation(dv)
    dv.add(f"G2:G{len(out) + 1}")
    ws.freeze_panes = "F2"
    for col, w in {"A": 6, "B": 14, "C": 30, "D": 8, "E": 45, "F": 70, "G": 11, "H": 25}.items():
        ws.column_dimensions[col].width = w
    for row in ws.iter_rows(min_row=2, min_col=5, max_col=6):
        for c in row:
            c.alignment = Alignment(wrap_text=True, vertical="top")
    ws.column_dimensions["B"].hidden = True  # comment_id: jangan diubah, disembunyikan


def main() -> None:
    ensure_dirs()
    out_main = ANNOT / "anotasi_aditya.xlsx"
    if out_main.exists() and "--force" not in sys.argv:
        sys.exit(f"{out_main.name} sudah ada (mungkin sudah dilabeli). Pakai --force untuk menimpa.")

    seed, cfg = PARAMS["seed"], PARAMS["annotation"]
    df = pd.read_csv(INTERIM / "comments_clean.csv", dtype={"parent_id": str})
    df["parent_id"] = df["parent_id"].fillna("")
    raw = pd.read_csv(RAW / "comments_raw.csv", dtype={"parent_id": str})  # induk bisa saja terfilter
    parent_text = dict(zip(raw["comment_id"], raw["text"]))
    titles = {}
    sel = ROOT / "config" / "videos_selected.csv"
    if sel.exists():
        v = pd.read_csv(sel)
        titles = dict(zip(v["video_id"], v["title"]))

    df["video_judul"] = df["video_id"].map(titles).fillna(df["video_id"])
    df["komentar_induk"] = df["parent_id"].map(lambda p: parent_text.get(p, "") if p else "")
    df = proportional_order(df, seed).reset_index(drop=True)

    n, r = cfg["n_label"], cfg["n_reserve"]
    if len(df) < n:
        print(f"PERINGATAN: hanya {len(df)} komentar bersih, kurang dari target {n}. Semua dilabeli.")
    main_df, reserve = df.iloc[:n].copy(), df.iloc[n:n + r].copy()
    main_df["no"] = range(1, len(main_df) + 1)
    reserve["no"] = range(1, len(reserve) + 1)

    with pd.ExcelWriter(out_main, engine="openpyxl") as xw:
        write_sheet(xw, main_df, "anotasi")
        write_sheet(xw, reserve, "cadangan")

    k = int(round(len(main_df) * cfg["kappa_fraction"]))
    subset = main_df.sample(n=k, random_state=seed + 1).sort_values("no")
    with pd.ExcelWriter(ANNOT / "anotasi_claude_subset.xlsx", engine="openpyxl") as xw:
        write_sheet(xw, subset, "anotasi")

    print(f"anotasi_aditya.xlsx: {len(main_df)} baris (+{len(reserve)} cadangan)")
    print(f"anotasi_claude_subset.xlsx: {len(subset)} baris ({cfg['kappa_fraction']:.0%})")
    print(f"Komentar bersih di luar lembar anotasi: {len(df) - len(main_df) - len(reserve)}")
    print(f"Video terwakili: {main_df['video_id'].nunique()} dari {df['video_id'].nunique()}")


if __name__ == "__main__":
    main()
