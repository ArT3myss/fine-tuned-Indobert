"""Tahap D: hapus duplikat lalu stratified split 80:10:10 (BAB 3, Evaluation and Analysis).

    python src/split_data.py
    -> data/processed/{train,val,test}.csv, outputs/tables/split_dist.csv

File split ini dipakai BERSAMA oleh baseline TF-IDF dan IndoBERT.
Tidak ada oversampling (pakai class weight), jadi tidak ada salinan komentar yang masuk test.
"""
from __future__ import annotations

import sys

import pandas as pd
from sklearn.model_selection import train_test_split

from common import PARAMS, PROCESSED, TABLES, ensure_dirs
from preprocess import clean_for_bert, clean_for_tfidf


def main() -> None:
    ensure_dirs()
    seed, cfg = PARAMS["seed"], PARAMS["split"]
    df = pd.read_csv(PROCESSED / "labeled.csv", dtype={"comment_id": str})
    df["bert_text"] = df["text"].map(clean_for_bert)
    df["tfidf_text"] = df["text"].map(clean_for_tfidf)
    n0 = len(df)
    df = df[df["bert_text"].str.len() > 0]

    key = df["bert_text"].str.lower()
    conflict = df.assign(_k=key).groupby("_k")["label"].nunique()
    n_conf = int((conflict > 1).sum())
    df = df.assign(_k=key).drop_duplicates("_k").drop(columns="_k")
    print(f"Berlabel: {n0} | setelah dedup teks bersih: {len(df)} "
          f"(teks identik dengan label berbeda: {n_conf}, disimpan yang pertama)")

    test_val = cfg["val"] + cfg["test"]
    train, rest = train_test_split(df, test_size=test_val, stratify=df["label"], random_state=seed)
    val, test = train_test_split(rest, test_size=cfg["test"] / test_val, stratify=rest["label"],
                                 random_state=seed)

    sets = {"train": set(train["bert_text"].str.lower()), "val": set(val["bert_text"].str.lower()),
            "test": set(test["bert_text"].str.lower())}
    overlap = len(sets["train"] & sets["val"]) + len(sets["train"] & sets["test"]) + len(sets["val"] & sets["test"])
    if overlap:
        sys.exit(f"overlap antar split: {overlap} (seharusnya 0)")

    rows = []
    for name, d in (("train", train), ("val", val), ("test", test)):
        d.to_csv(PROCESSED / f"{name}.csv", index=False)
        vc = d["label"].value_counts()
        rows.append({"split": name, "n": len(d), **{l: int(vc.get(l, 0)) for l in PARAMS["labels"]}})
    dist = pd.DataFrame(rows)
    dist.to_csv(TABLES / "split_dist.csv", index=False)
    print(dist.to_string(index=False))
    print("overlap antar split: 0")


if __name__ == "__main__":
    main()
