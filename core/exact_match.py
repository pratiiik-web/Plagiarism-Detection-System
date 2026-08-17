"""
Exact-match layer: n-gram shingling + Jaccard similarity.

This catches copy-paste and lightly-edited plagiarism. It's cheap to compute
and acts as a fast first pass / complementary signal to the semantic layer,
which alone can be fooled by short generic sentences ("This is important.")
scoring high on embeddings despite sharing no real content.
"""
from core.preprocess import normalize_for_shingles


def get_shingles(text: str, n: int = 3) -> set[str]:
    """Build a set of n-word shingles from text."""
    tokens = normalize_for_shingles(text)
    if len(tokens) < n:
        return {" ".join(tokens)} if tokens else set()
    return {" ".join(tokens[i:i + n]) for i in range(len(tokens) - n + 1)}


def jaccard_similarity(text_a: str, text_b: str, n: int = 3) -> float:
    """Jaccard similarity between the n-gram shingle sets of two texts."""
    shingles_a = get_shingles(text_a, n)
    shingles_b = get_shingles(text_b, n)
    if not shingles_a or not shingles_b:
        return 0.0
    intersection = len(shingles_a & shingles_b)
    union = len(shingles_a | shingles_b)
    return intersection / union if union else 0.0
