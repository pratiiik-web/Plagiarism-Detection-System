"""
Semantic-match layer: Sentence-BERT embeddings + cosine similarity.

This is what catches paraphrased plagiarism, where wording has been changed
but meaning is preserved. Exact n-gram matching alone would miss this
entirely, which is the whole point of the hybrid design.
"""
from functools import lru_cache

import numpy as np
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

MODEL_NAME = "all-MiniLM-L6-v2"  # small, fast, good enough for sentence similarity


@lru_cache(maxsize=1)
def get_model() -> SentenceTransformer:
    """Load and cache the Sentence-BERT model (loaded once per process)."""
    return SentenceTransformer(MODEL_NAME)


def embed_sentences(sentences: list[str]) -> np.ndarray:
    """Encode a list of sentences into embedding vectors."""
    model = get_model()
    return model.encode(sentences, show_progress_bar=False, normalize_embeddings=True)


def semantic_similarity_matrix(sentences_a: list[str], sentences_b: list[str]) -> np.ndarray:
    """
    Compute pairwise cosine similarity between two lists of sentences.
    Returns a matrix of shape (len(sentences_a), len(sentences_b)).
    """
    if not sentences_a or not sentences_b:
        return np.zeros((len(sentences_a), len(sentences_b)))
    emb_a = embed_sentences(sentences_a)
    emb_b = embed_sentences(sentences_b)
    return cosine_similarity(emb_a, emb_b)
