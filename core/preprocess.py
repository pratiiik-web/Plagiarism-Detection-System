"""
Text preprocessing utilities for the plagiarism detector.
Handles sentence splitting and light cleaning used by both the
exact-match and semantic-match layers.
"""
import re
import nltk

# Ensure punkt tokenizer is available (silent download if missing)
try:
    nltk.data.find("tokenizers/punkt_tab")
except LookupError:
    nltk.download("punkt_tab", quiet=True)


def clean_text(text: str) -> str:
    """Normalize whitespace, strip weird control chars."""
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def split_sentences(text: str) -> list[str]:
    """Split a document into sentences, dropping trivially short ones."""
    from nltk.tokenize import sent_tokenize

    text = clean_text(text)
    sentences = sent_tokenize(text)
    # Drop fragments that are too short to meaningfully compare (e.g. "OK.")
    return [s.strip() for s in sentences if len(s.strip().split()) >= 4]


def normalize_for_shingles(text: str) -> list[str]:
    """Lowercase + strip punctuation, return word tokens for n-gram shingling."""
    text = text.lower()
    text = re.sub(r"[^a-z0-9\s]", "", text)
    return text.split()
