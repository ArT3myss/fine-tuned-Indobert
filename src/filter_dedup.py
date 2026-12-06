"""Tahap B: filter komentar (kosong, terlalu pendek, spam, bukan bahasa Indonesia) + hapus duplikat.

    python src/filter_dedup.py
    -> data/interim/comments_clean.csv, outputs/tables/data_funnel.csv

Relevansi dan sisa kasus bahasa campur dinilai manual saat anotasi (label "buang").
"""
from __future__ import annotations

import re

import pandas as pd

from common import INTERIM, PARAMS, RAW, ROOT, TABLES, ensure_dirs
from preprocess import clean_for_bert

# Hanya pola PROMOSI. Kata "judi"/"slot" sengaja TIDAK dipakai: banyak komentar asli mengkritik
# pemerintah ("berantas judi online dulu") dan itu data sentimen yang sah.
SPAM_RE = re.compile(
    r"(?:gacor|maxwin|togel|casino|kasino|\bdepo\b|deposit|wd\s*cepat|link\s*(?:di|in)\s*bio|"
    r"cek\s*bio|t\.me/|wa\.me/|whatsapp\s*\+?\d|subscribe\s*(?:balik|back)|sub\s*balik|follow\s*back)",
    re.IGNORECASE,
)
# Kata yang khas bahasa Indonesia (fungsi, slang, dan kosakata topik) untuk heuristik bahasa.
ID_HINTS = set("""
yang dan di ke dari ini itu ada tidak tak gak ga enggak nggak bukan jangan belum sudah udah aja saja
juga lagi buat untuk dengan sama atau tapi tetapi kalau kalo karena karna jadi bisa harus mau akan
anak anaknya orang tua ortu pemerintah aturan kebijakan setuju dukung bagus banget bgt sangat kok sih
dong deh nih tuh kan ya yg gk tdk dgn utk krn klo emang memang kayak kaya gimana bagaimana kenapa
apa siapa kapan mana medsos sosmed akun umur tahun hp main bermain belajar sekolah kita kami saya aku
gue gw lu lo kamu mereka dia nya lah pun malah biar supaya semoga mantap keren parah wkwk wkwkwk
""".split())


def word_tokens(text: str) -> list[str]:
    return re.findall(r"[a-zA-Z]+", str(text).lower())


EN_STOP = set("""
the a an and or but is are was were be been i you he she it we they this that these those of to in for
on with at by from as not no do does did have has had will would can could should my your our their
think really very what why how when who which there here just about like so if than then them me
""".split())


def _id_stopwords() -> frozenset[str]:
    from preprocess import _stopwords
    return _stopwords()


class LangDetector:
    """fastText lid.176 jika model tersedia, jika tidak pakai heuristik leksikon."""

    def __init__(self, cfg: dict):
        self.model, self.min_prob = None, cfg["fasttext_min_prob"]
        path = ROOT / cfg["fasttext_model"]
        try:
            import fasttext  # type: ignore
            if path.exists():
                self.model = fasttext.load_model(str(path))
        except ImportError:
            pass
        self.method = "fasttext lid.176" if self.model else "heuristik leksikon"

    def is_indonesian(self, text: str) -> bool:
        toks = word_tokens(text)
        if not toks:
            return False
        if self.model is not None:
            labels, probs = self.model.predict(str(text).replace("\n", " "), k=2)
            for lab, p in zip(labels, probs):
                # bahasa gaul Indonesia sering terbaca Melayu ("ms")
                if lab in ("__label__id", "__label__ms") and p >= self.min_prob:
                    return True
            # fastText lemah di teks sangat pendek: jatuh ke heuristik
            if len(toks) > 4:
                return False
        # Heuristik konservatif: buang hanya jika jelas bahasa asing (kata fungsi Inggris dominan).
        # Sisa kasus campur dibuang manual saat anotasi (label "buang").
        id_hits = sum(t in ID_HINTS or t in _id_stopwords() for t in toks)
        en_hits = sum(t in EN_STOP for t in toks)
        return not (en_hits >= 2 and en_hits > id_hits)


def main() -> None:
    ensure_dirs()
    df = pd.read_csv(RAW / "comments_raw.csv", dtype={"parent_id": str})
    df["parent_id"] = df["parent_id"].fillna("")
    df["text"] = df["text"].fillna("").astype(str)
    cfg = PARAMS["filter"]
    funnel = [("Komentar mentah (top-level + balasan)", len(df))]

    df = df[df["text"].map(lambda t: len(word_tokens(clean_for_bert(t))) > 0)]
    funnel.append(("Setelah buang kosong / hanya emoji-simbol", len(df)))

    n_words = df["text"].map(lambda t: len(word_tokens(clean_for_bert(t))))
    df = df[df["is_reply"] | (n_words >= cfg["min_words_top_level"])]
    funnel.append((f"Setelah buang top-level < {cfg['min_words_top_level']} kata", len(df)))

    df = df[~df["text"].str.contains(SPAM_RE)]
    funnel.append(("Setelah buang spam/promosi", len(df)))

    det = LangDetector(cfg)
    df = df[df["text"].map(det.is_indonesian)]
    funnel.append((f"Setelah filter bahasa Indonesia ({det.method})", len(df)))

    norm = df["text"].map(lambda t: re.sub(r"\s+", " ", clean_for_bert(t).lower()).strip())
    df = df.assign(_norm=norm).sort_values("published_at").drop_duplicates("_norm").drop(columns="_norm")
    funnel.append(("Setelah hapus duplikat teks", len(df)))

    df = df.sort_values(["video_id", "published_at"]).reset_index(drop=True)
    df.to_csv(INTERIM / "comments_clean.csv", index=False)
    fn = pd.DataFrame(funnel, columns=["tahap", "jumlah"])
    fn.to_csv(TABLES / "data_funnel.csv", index=False)
    print(fn.to_string(index=False))
    print(f"top-level: {int((~df['is_reply']).sum())} | balasan: {int(df['is_reply'].sum())} | "
          f"video: {df['video_id'].nunique()}")


if __name__ == "__main__":
    main()
