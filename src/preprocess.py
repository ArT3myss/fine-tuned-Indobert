"""Preprocessing sesuai BAB 3 (Preprocessing and Annotation).

- clean_for_bert : hanya hapus URL, mention, dan spasi berlebih (seperti [10]).
- clean_for_tfidf: case folding, hapus URL/mention/angka/tanda baca, tokenisasi,
                   stopword removal Sastrawi (negasi DIPERTAHANKAN), stemming Sastrawi.
"""
from __future__ import annotations

import re
from functools import lru_cache

try:
    from .common import NEGATIONS
except ImportError:  # dijalankan sebagai skrip
    from common import NEGATIONS

URL_RE = re.compile(r"(https?://\S+|www\.\S+)", re.IGNORECASE)
MENTION_RE = re.compile(r"@[\w.\-]+")
WS_RE = re.compile(r"\s+")
NUM_RE = re.compile(r"\d+")
NON_ALPHA_RE = re.compile(r"[^a-z\s]")  # setelah lowercase: buang tanda baca, emoji, simbol


def clean_for_bert(text: str) -> str:
    text = "" if text is None else str(text)
    text = URL_RE.sub(" ", text)
    text = MENTION_RE.sub(" ", text)
    return WS_RE.sub(" ", text).strip()


@lru_cache(maxsize=1)
def _stopwords() -> frozenset[str]:
    from Sastrawi.StopWordRemover.StopWordRemoverFactory import StopWordRemoverFactory
    return frozenset(w for w in StopWordRemoverFactory().get_stop_words() if w not in NEGATIONS)


@lru_cache(maxsize=1)
def _stemmer():
    from Sastrawi.Stemmer.StemmerFactory import StemmerFactory
    return StemmerFactory().create_stemmer()


@lru_cache(maxsize=200_000)
def _stem(word: str) -> str:
    if word in NEGATIONS:  # jangan sampai negasi berubah bentuk
        return word
    return _stemmer().stem(word) or word


def tokenize_tfidf(text: str) -> list[str]:
    text = "" if text is None else str(text).lower()
    text = URL_RE.sub(" ", text)
    text = MENTION_RE.sub(" ", text)
    text = NUM_RE.sub(" ", text)
    text = NON_ALPHA_RE.sub(" ", text)
    tokens = text.split()
    sw = _stopwords()
    return [_stem(t) for t in tokens if t not in sw]


def clean_for_tfidf(text: str) -> str:
    return " ".join(tokenize_tfidf(text))


def has_negation(text: str) -> bool:
    toks = NON_ALPHA_RE.sub(" ", str(text).lower()).split()
    return any(t in NEGATIONS for t in toks)
