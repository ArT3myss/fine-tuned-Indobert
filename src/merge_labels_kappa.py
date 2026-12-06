"""Tahap C: gabungkan label, hitung Cohen's kappa, buat data berlabel final.

    python src/merge_labels_kappa.py
    -> outputs/metrics/kappa.json, outputs/metrics/verifikasi_saran.json, data/annotation/ketidaksepakatan.xlsx,
       data/processed/labeled.csv, data/processed/unlabeled.csv, outputs/tables/label_dist.csv

Label final = label Aditya (anotator manusia). Label Claude (anotator 2, buta) HANYA untuk kappa.
Sheet 'anotasi' punya kolom mode: KALIBRASI = 200 baris subset ronde latihan (tidak masuk kappa);
BUTA = subset kappa resmi (kappa memakai kolom label_awal = label buta sebelum adjudikasi;
kolom label = label final setelah adjudikasi), wajib dilabeli Aditya tanpa melihat saran;
saran = baris dengan pra-anotasi LLM (kolom saran_claude). Di baris saran, label kosong berarti Aditya
menyetujui saran; label terisi berarti Aditya mengoreksi saran. Kolom sumber_label mencatat asalnya.
Setelah meninjau ketidaksepakatan, ubah label di anotasi_aditya.xlsx bila perlu lalu jalankan ulang.
"""
from __future__ import annotations

import sys

import pandas as pd

from common import ANNOT, INTERIM, METRICS, PARAMS, PROCESSED, TABLES, VALID_ANNOT, ensure_dirs, save_json


def read_labels(path, sheets=("anotasi", "cadangan")) -> pd.DataFrame:
    parts = []
    xl = pd.ExcelFile(path)
    for s in sheets:
        if s in xl.sheet_names:
            d = xl.parse(s, dtype={"comment_id": str})
            d["sheet"] = s
            parts.append(d)
    df = pd.concat(parts, ignore_index=True)
    df["label"] = df["label"].fillna("").astype(str).str.strip().str.lower()
    df["sumber_label"] = df["label"].map(lambda x: "manual" if x else "")
    if "saran_claude" in df.columns:
        sar = df["saran_claude"].fillna("").astype(str).str.strip().str.lower()
        mode_l = df.get("mode", pd.Series("", index=df.index)).fillna("").astype(str).str.lower()
        is_saran = mode_l.isin(["saran", "sampel"])
        df["koreksi_saran"] = is_saran & (sar != "") & (df["label"] != "") & (df["label"] != sar)
        fill = is_saran & (sar != "") & (df["label"] == "")
        df.loc[fill, "label"] = sar[fill]
        df.loc[fill, "sumber_label"] = "saran_disetujui"
    bad = df[(df["label"] != "") & ~df["label"].isin(VALID_ANNOT)]
    if len(bad):
        sys.exit(f"{path.name}: label tidak valid di baris no {bad['no'].tolist()[:20]}: "
                 f"{sorted(set(bad['label']))}")
    return df


def interpret(k: float) -> str:  # Landis & Koch (1977), umum dipakai; lihat juga Artstein & Poesio [12]
    for lim, txt in [(0, "poor"), (0.2, "slight"), (0.4, "fair"), (0.6, "moderate"), (0.8, "substantial")]:
        if k <= lim:
            return txt
    return "almost perfect"


def main() -> None:
    from sklearn.metrics import cohen_kappa_score, confusion_matrix

    ensure_dirs()
    riz = read_labels(ANNOT / "anotasi_aditya.xlsx")
    main_rows = riz[riz["sheet"] == "anotasi"]
    unl = (main_rows["label"] == "").sum()
    if unl:
        print(f"PERINGATAN: {unl} baris di sheet 'anotasi' belum dilabeli.")
    if "mode" in main_rows.columns:
        buta = main_rows[main_rows["mode"].fillna("").astype(str).str.upper().isin(["BUTA", "KALIBRASI"])]
        kosong = buta[buta["label"] == ""]
        if len(kosong):
            print(f"PERINGATAN: {len(kosong)} dari {len(buta)} baris BUTA belum dilabeli "
                  f"(contoh no {kosong['no'].tolist()[:10]}). Kappa hanya memakai yang sudah.")
        sr = main_rows[main_rows["mode"].fillna("").astype(str).str.lower() == "saran"]
        sr = sr[sr["saran_claude"].fillna("").astype(str).str.strip() != ""]
        if len(sr):
            n_kor = int(sr["koreksi_saran"].sum())
            ver = {"n_baris_saran": int(len(sr)), "n_dikoreksi_aditya": n_kor,
                   "persen_dikoreksi": round(n_kor / len(sr), 4),
                   "n_disetujui": int((sr["sumber_label"] == "saran_disetujui").sum())}
            smp = main_rows[main_rows["mode"].fillna("").astype(str).str.lower() == "sampel"]
            if len(smp):  # sampel acak: Aditya wajib mengisi label (sama dengan saran jika setuju)
                smp_cek = smp[smp["sumber_label"] == "manual"]
                if len(smp_cek) < len(smp):
                    print(f"PERINGATAN: {len(smp) - len(smp_cek)} baris SAMPEL belum diisi label.")
                if len(smp_cek):
                    sar_s = smp_cek["saran_claude"].fillna("").astype(str).str.strip().str.lower()
                    acc = float((smp_cek["label"] == sar_s).mean())
                    ver.update({"n_sampel_dicek": int(len(smp_cek)), "akurasi_saran_sampel": round(acc, 4)})
                    if set(smp_cek["label"]) | set(sar_s):
                        from sklearn.metrics import cohen_kappa_score as _k
                        ver["kappa_saran_vs_aditya_sampel"] = round(float(_k(smp_cek["label"], sar_s)), 4)
                    print(f"Akurasi saran di sampel acak (n={len(smp_cek)}): {acc:.1%}")
            save_json(ver, METRICS / "verifikasi_saran.json")
            print(f"Saran LLM: {len(sr)} baris, dikoreksi Aditya {n_kor} ({n_kor / len(sr):.1%}).")

    cl_path = ANNOT / "anotasi_claude_subset.xlsx"
    if cl_path.exists():
        cl = read_labels(cl_path, sheets=("anotasi",))[["comment_id", "label"]]
        cols = ["no", "comment_id", "text", "komentar_induk", "label"] + (["mode"] if "mode" in main_rows else [])
        base = main_rows[cols].copy()
        if "label_awal" in main_rows:  # label buta asli sebelum adjudikasi -> dipakai untuk kappa
            awal = main_rows["label_awal"].fillna("").astype(str).str.strip().str.lower()
            base["label"] = awal.where(awal != "", base["label"])
        m = base.merge(cl, on="comment_id", suffixes=("_aditya", "_claude"))
        m = m[(m["label_aditya"] != "") & (m["label_claude"] != "")]
        n_kal = 0
        if "mode" in m:  # baris KALIBRASI = ronde latihan (pedoman disepakati setelahnya), tidak masuk kappa
            n_kal = int((m["mode"] == "KALIBRASI").sum())
            m = m[m["mode"] == "BUTA"]
        if len(m):
            cats = ["positif", "negatif", "netral", "buang"]
            k4 = cohen_kappa_score(m["label_aditya"], m["label_claude"], labels=cats)
            s3 = m[(m["label_aditya"] != "buang") & (m["label_claude"] != "buang")]
            k3 = cohen_kappa_score(s3["label_aditya"], s3["label_claude"], labels=cats[:3])
            cm = confusion_matrix(m["label_aditya"], m["label_claude"], labels=cats)
            res = {"n_subset": int(len(m)), "n_kalibrasi_dikecualikan": n_kal, "kappa_4_kelas_termasuk_buang": round(float(k4), 4),
                   "n_3_kelas": int(len(s3)), "kappa_3_kelas_sentimen": round(float(k3), 4),
                   "interpretasi_3_kelas": interpret(k3),
                   "persen_sepakat": round(float((m["label_aditya"] == m["label_claude"]).mean()), 4),
                   "confusion_baris_aditya_kolom_claude": {"labels": cats, "matrix": cm.tolist()}}
            save_json(res, METRICS / "kappa.json")
            dis = m[m["label_aditya"] != m["label_claude"]].sort_values("no")
            dis.assign(keputusan_akhir="").to_excel(ANNOT / "ketidaksepakatan.xlsx", index=False)
            print(f"Cohen's kappa (3 kelas sentimen, n={len(s3)}): {k3:.3f} ({interpret(k3)})")
            print(f"Cohen's kappa (4 kategori termasuk buang, n={len(m)}): {k4:.3f}")
            print(f"Ketidaksepakatan: {len(dis)} baris -> data/annotation/ketidaksepakatan.xlsx")
    else:
        print("anotasi_claude_subset.xlsx belum ada, kappa dilewati.")

    lab = riz[riz["label"].isin(PARAMS["labels"])]
    n_target = PARAMS["annotation"].get("n_sentimen_target", PARAMS["annotation"]["n_label"])
    if len(lab) < n_target:
        print(f"PERINGATAN: {len(lab)} komentar berlabel sentimen, target BAB 3 >= {n_target}. "
              "Lanjutkan melabeli sheet 'cadangan'.")

    clean = pd.read_csv(INTERIM / "comments_clean.csv", dtype={"comment_id": str, "parent_id": str})
    meta = clean.set_index("comment_id")
    keep = ["comment_id", "video_id", "is_reply", "published_at", "text", "label", "sumber_label"]
    labeled = lab[["comment_id", "label", "sumber_label"]].join(meta, on="comment_id")[keep]
    labeled.to_csv(PROCESSED / "labeled.csv", index=False)

    annotated_ids = set(riz.loc[riz["label"] != "", "comment_id"])  # termasuk "buang"
    unlabeled = clean[~clean["comment_id"].isin(annotated_ids)]
    unlabeled[["comment_id", "video_id", "is_reply", "published_at", "text"]].to_csv(
        PROCESSED / "unlabeled.csv", index=False)

    dist = labeled["label"].value_counts().rename_axis("label").reset_index(name="jumlah")
    dist["persen"] = (dist["jumlah"] / dist["jumlah"].sum() * 100).round(2)
    dist.to_csv(TABLES / "label_dist.csv", index=False)
    n_buang = int((riz["label"] == "buang").sum())
    print(f"Berlabel sentimen: {len(labeled)} | buang: {n_buang} | tidak berlabel: {len(unlabeled)}")
    print(dist.to_string(index=False))


if __name__ == "__main__":
    main()
