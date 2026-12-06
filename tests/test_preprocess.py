import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from preprocess import clean_for_bert, clean_for_tfidf, has_negation  # noqa: E402


def test_bert_removes_only_url_mention_space():
    t = "Setuju!!  @budi_01 baca https://contoh.com/x ini 😂 2026"
    assert clean_for_bert(t) == "Setuju!! baca ini 😂 2026"


def test_tfidf_keeps_negations():
    for neg in ["tidak", "enggak", "gak", "bukan", "jangan", "belum", "tanpa", "nggak"]:
        out = clean_for_tfidf(f"saya {neg} setuju dengan aturan ini")
        assert neg in out.split(), (neg, out)


def test_tfidf_negation_distinguishes_setuju():
    # Sastrawi men-stem "setuju" -> "tuju"; yang penting negasi tetap ada sebagai token.
    pos = clean_for_tfidf("Saya setuju").split()
    neg = clean_for_tfidf("Saya enggak setuju").split()
    assert "enggak" not in pos and "enggak" in neg
    assert pos[-1] == neg[-1]


def test_tfidf_removes_numbers_punct_url_mention_and_stopwords():
    out = clean_for_tfidf("@admin Mulai 28 Maret 2026!!! cek www.berita.id yang sangat penting")
    assert "28" not in out and "admin" not in out and "berita" not in out
    assert "yang" not in out.split() and "sangat" not in out.split()


def test_tfidf_stems():
    assert "lindung" in clean_for_tfidf("perlindungan anak").split()


def test_has_negation():
    assert has_negation("gak setuju bgt")
    assert not has_negation("setuju bgt")
