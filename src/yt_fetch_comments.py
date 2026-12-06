"""Tahap B: ambil komentar top-level + balasan dari video terpilih.

    python src/yt_fetch_comments.py                 # semua video di config/videos_selected.csv
    python src/yt_fetch_comments.py --limit-videos 2 --max-comments 200   # uji kecil

Privasi (BAB 3): hanya menyimpan comment_id, parent_id, video_id, text, published_at, is_reply.
Nama akun dan link profil TIDAK disimpan. Per video disimpan ke data/raw/comments/<video_id>.csv,
jadi jika kuota habis, jalankan ulang besok dan video yang sudah selesai dilewati.
Kuota: commentThreads.list dan comments.list = 1 unit per halaman (100 item).
"""
from __future__ import annotations

import argparse
import html
import sys
import time

import pandas as pd

from common import RAW, ROOT, ensure_dirs
from yt_search_videos import youtube_client

COLUMNS = ["comment_id", "parent_id", "video_id", "text", "published_at", "is_reply"]


def _row(snippet: dict, cid: str, video_id: str, parent_id: str | None) -> dict:
    return {
        "comment_id": cid,
        "parent_id": parent_id or "",
        "video_id": video_id,
        "text": html.unescape(snippet.get("textDisplay", "")),
        "published_at": snippet.get("publishedAt", ""),
        "is_reply": parent_id is not None,
    }


def fetch_replies(yt, parent_id: str, video_id: str) -> tuple[list[dict], int]:
    rows, units, token = [], 0, None
    while True:
        resp = yt.comments().list(part="snippet", parentId=parent_id, maxResults=100,
                                  textFormat="plainText", pageToken=token).execute(num_retries=5)
        units += 1
        for c in resp.get("items", []):
            rows.append(_row(c["snippet"], c["id"], video_id, parent_id))
        token = resp.get("nextPageToken")
        if not token:
            return rows, units


def fetch_video(yt, video_id: str, max_comments: int | None) -> tuple[list[dict], int]:
    from googleapiclient.errors import HttpError

    rows, units, token = [], 0, None
    try:
        while True:
            resp = yt.commentThreads().list(part="snippet,replies", videoId=video_id, maxResults=100,
                                            textFormat="plainText", pageToken=token).execute(num_retries=5)
            units += 1
            for th in resp.get("items", []):
                top = th["snippet"]["topLevelComment"]
                rows.append(_row(top["snippet"], top["id"], video_id, None))
                inline = th.get("replies", {}).get("comments", [])
                if th["snippet"].get("totalReplyCount", 0) > len(inline):
                    reps, u = fetch_replies(yt, top["id"], video_id)  # ambil semua balasan
                    rows.extend(reps)
                    units += u
                else:
                    rows.extend(_row(c["snippet"], c["id"], video_id, top["id"]) for c in inline)
            token = resp.get("nextPageToken")
            if not token or (max_comments and len(rows) >= max_comments):
                break
    except HttpError as e:
        reason = getattr(e, "reason", str(e))
        if e.resp.status == 403 and "quota" in str(e).lower():
            raise
        print(f"  [lewati] {video_id}: {reason}")
        return [], units
    return rows[:max_comments] if max_comments else rows, units


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit-videos", type=int, default=None)
    ap.add_argument("--max-comments", type=int, default=None, help="maks komentar per video (uji kecil)")
    ap.add_argument("--refresh", action="store_true", help="ambil ulang video yang sudah ada")
    args = ap.parse_args()
    ensure_dirs()

    sel_path = ROOT / "config" / "videos_selected.csv"
    if not sel_path.exists():
        sys.exit("config/videos_selected.csv belum ada. Jalankan yt_search_videos.py lalu --finalize.")
    videos = pd.read_csv(sel_path)["video_id"].tolist()
    videos = videos[: args.limit_videos] if args.limit_videos else videos

    yt = youtube_client()
    total_units = 0
    for i, vid in enumerate(videos, 1):
        out = RAW / "comments" / f"{vid}.csv"
        if out.exists() and not args.refresh:
            continue
        rows, u, err = None, 0, None
        for attempt in range(1, 4):  # ulangi jika koneksi timeout / putus
            try:
                rows, u = fetch_video(yt, vid, args.max_comments)
                break
            except Exception as e:
                err = e
                if "quota" in str(e).lower():
                    break
                print(f"  [coba ulang {attempt}/3] {vid}: {e}")
                time.sleep(5 * attempt)
        if rows is None:
            if err is not None and "quota" in str(err).lower():
                print(f"Kuota habis di video {i}/{len(videos)}. Jalankan lagi besok; video yang selesai dilewati.")
                break
            print(f"  [lewati sementara] {vid}: {err} (akan dicoba lagi saat skrip dijalankan ulang)")
            continue
        total_units += u
        pd.DataFrame(rows, columns=COLUMNS).to_csv(out, index=False)
        print(f"  [{i}/{len(videos)}] {vid}: {len(rows)} komentar ({u} unit)")

    files = sorted((RAW / "comments").glob("*.csv"))
    parts = [pd.read_csv(f, dtype={"parent_id": str}) for f in files]
    parts = [p for p in parts if not p.empty]
    if not parts:
        sys.exit("Belum ada komentar yang tersimpan.")
    df = pd.concat(parts, ignore_index=True)
    df = df.drop_duplicates("comment_id")
    df["parent_id"] = df["parent_id"].fillna("")
    df.to_csv(RAW / "comments_raw.csv", index=False)
    print(f"Kuota terpakai sesi ini: {total_units} unit")
    print(f"Total: {len(df)} komentar dari {df['video_id'].nunique()} video | "
          f"top-level: {int((~df['is_reply']).sum())} | balasan: {int(df['is_reply'].sum())}")
    print(f"Kolom CSV: {', '.join(df.columns)}")


if __name__ == "__main__":
    main()
