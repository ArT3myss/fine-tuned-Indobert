"""Tahap B, Opsi B: cari video otomatis + review manual.

Langkah 1 (cari):   python src/yt_search_videos.py
    -> data/raw/videos_candidates.csv dan data/annotation/review_videos.xlsx
    Isi kolom "kategori" di Excel: berita / talk_show / parenting / youth / buang
Langkah 2 (final):  python src/yt_search_videos.py --finalize
    -> config/videos_selected.csv (hanya video yang kategorinya bukan "buang"/kosong)

Kuota: search.list = 100 unit per panggilan, videos.list = 1 unit per 50 video.
"""
from __future__ import annotations

import argparse
import os
import sys

import pandas as pd

from common import ANNOT, PARAMS, RAW, ROOT, ensure_dirs

CATEGORIES = ["berita", "talk_show", "parenting", "youth", "buang"]


def youtube_client():
    from dotenv import load_dotenv
    import httplib2
    from googleapiclient.discovery import build

    load_dotenv(ROOT / ".env")
    key = os.getenv("YOUTUBE_API_KEY")
    if not key:
        sys.exit("YOUTUBE_API_KEY belum ada di file .env (lihat .env.example).")
    return build("youtube", "v3", developerKey=key, cache_discovery=False,
                 http=httplib2.Http(timeout=120))  # koneksi lambat: timeout 120 detik


def search(yt, keywords: list[str], cfg: dict, max_pages: int) -> tuple[dict, int]:
    found: dict[str, set] = {}
    units = 0
    for kw in keywords:
        token = None
        for _ in range(max_pages):
            resp = yt.search().list(
                part="id", q=kw, type="video", maxResults=50, order="relevance",
                publishedAfter=cfg["published_after"], publishedBefore=cfg["published_before"],
                regionCode=cfg["region_code"], relevanceLanguage=cfg["relevance_language"],
                pageToken=token,
            ).execute(num_retries=5)
            units += 100
            for it in resp.get("items", []):
                found.setdefault(it["id"]["videoId"], set()).add(kw)
            token = resp.get("nextPageToken")
            if not token:
                break
        print(f"  '{kw}': total video unik sejauh ini = {len(found)}")
    return found, units


def video_details(yt, ids: list[str]) -> tuple[list[dict], int]:
    rows, units = [], 0
    for i in range(0, len(ids), 50):
        resp = yt.videos().list(part="snippet,statistics,status", id=",".join(ids[i:i + 50])).execute(num_retries=5)
        units += 1
        for v in resp.get("items", []):
            sn, st, ss = v["snippet"], v.get("statistics", {}), v.get("status", {})
            rows.append({
                "video_id": v["id"],
                "title": sn.get("title", ""),
                "channel_title": sn.get("channelTitle", ""),
                "channel_id": sn.get("channelId", ""),
                "published_at": sn.get("publishedAt", ""),
                "comment_count": int(st["commentCount"]) if "commentCount" in st else 0,
                "view_count": int(st.get("viewCount", 0)),
                "made_for_kids": bool(ss.get("madeForKids", False)),
                "url": f"https://www.youtube.com/watch?v={v['id']}",
            })
    return rows, units


def write_review_sheet(df: pd.DataFrame, path) -> None:
    from openpyxl.worksheet.datavalidation import DataValidation

    out = df.copy()
    out.insert(0, "kategori", "")
    out["keywords"] = out["keywords"].astype(str)
    with pd.ExcelWriter(path, engine="openpyxl") as xw:
        out.to_excel(xw, index=False, sheet_name="review")
        ws = xw.sheets["review"]
        dv = DataValidation(type="list", formula1='"' + ",".join(CATEGORIES) + '"', allow_blank=True)
        ws.add_data_validation(dv)
        dv.add(f"A2:A{len(out) + 1}")
        ws.freeze_panes = "B2"
        for col, w in {"A": 12, "B": 14, "C": 60, "D": 28}.items():
            ws.column_dimensions[col].width = w


def finalize() -> None:
    path = ANNOT / "review_videos.xlsx"
    df = pd.read_excel(path, sheet_name="review")
    df["kategori"] = df["kategori"].fillna("").astype(str).str.strip().str.lower()
    bad = sorted(set(df["kategori"]) - set(CATEGORIES) - {""})
    if bad:
        sys.exit(f"Kategori tidak dikenal: {bad}. Pakai: {CATEGORIES}")
    sel = df[(df["kategori"] != "") & (df["kategori"] != "buang")]
    if sel.empty:
        sys.exit("Belum ada video yang diberi kategori di review_videos.xlsx.")
    sel.to_csv(ROOT / "config" / "videos_selected.csv", index=False)
    print(f"Video terpilih: {len(sel)} dari {len(df)} kandidat")
    print(sel["kategori"].value_counts().to_string())
    print(f"Perkiraan total komentar (statistik YouTube): {int(sel['comment_count'].sum())}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--finalize", action="store_true", help="buat config/videos_selected.csv dari hasil review")
    ap.add_argument("--max-pages", type=int, default=None, help="override pages_per_keyword (uji kecil: 1)")
    ap.add_argument("--max-keywords", type=int, default=None, help="uji kecil: pakai N kata kunci pertama")
    args = ap.parse_args()
    ensure_dirs()
    if args.finalize:
        return finalize()

    cfg = PARAMS["youtube"]
    keywords = [k.strip() for k in open(ROOT / cfg["keywords_file"], encoding="utf-8") if k.strip()]
    keywords = keywords[: args.max_keywords] if args.max_keywords else keywords
    yt = youtube_client()
    found, u1 = search(yt, keywords, cfg, args.max_pages or cfg["pages_per_keyword"])
    rows, u2 = video_details(yt, list(found))
    df = pd.DataFrame(rows)
    if df.empty:
        sys.exit("Tidak ada video ditemukan.")
    df["keywords"] = df["video_id"].map(lambda v: "; ".join(sorted(found[v])))
    n0 = len(df)
    df = df[~df["made_for_kids"]]
    n_kids = n0 - len(df)
    df = df[df["comment_count"] >= cfg["min_comment_count"]]
    df = df.sort_values("comment_count", ascending=False).reset_index(drop=True)
    df.to_csv(RAW / "videos_candidates.csv", index=False)
    write_review_sheet(df, ANNOT / "review_videos.xlsx")
    print(f"Kandidat video: {n0} | dibuang madeForKids: {n_kids} | "
          f"dibuang komentar < {cfg['min_comment_count']}: {n0 - n_kids - len(df)} | sisa: {len(df)}")
    print(f"Kuota terpakai: {u1 + u2} unit")
    print("Berikutnya: isi kolom 'kategori' di data/annotation/review_videos.xlsx, lalu jalankan --finalize")


if __name__ == "__main__":
    main()
