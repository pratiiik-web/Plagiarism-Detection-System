"""
Main plagiarism detection engine.

Fuses the exact-match (n-gram Jaccard) and semantic-match (Sentence-BERT
cosine) layers into a single sentence-level score, then aggregates into a
document-level report with source attribution.

Supports two modes:
- Pairwise: one suspect document vs one source document
- Corpus:   one suspect document vs many source documents (returns the best
            matching source per suspect sentence)
"""
from dataclasses import dataclass, field

from core.exact_match import jaccard_similarity
from core.preprocess import split_sentences
from core.semantic_match import semantic_similarity_matrix

# Tunable weights / thresholds
SEMANTIC_WEIGHT = 0.65
EXACT_WEIGHT = 0.35
MATCH_THRESHOLD = 0.55  # fused score above this counts as a "match"


@dataclass
class SentenceMatch:
    suspect_sentence: str
    matched_sentence: str
    source_name: str
    semantic_score: float
    exact_score: float
    fused_score: float
    is_match: bool


@dataclass
class DetectionReport:
    overall_score: float  # fraction of suspect sentences flagged as plagiarized
    matches: list[SentenceMatch] = field(default_factory=list)
    total_sentences: int = 0
    flagged_sentences: int = 0


def _fuse(semantic: float, exact: float) -> float:
    return SEMANTIC_WEIGHT * semantic + EXACT_WEIGHT * exact


def _best_match_per_sentence(
    suspect_sentences: list[str],
    sources: dict[str, list[str]],
) -> list[SentenceMatch]:
    """
    For each suspect sentence, find the single best-matching sentence across
    all provided sources (source_name -> list of sentences).
    """
    results: list[SentenceMatch] = []

    # Precompute semantic matrices per source for efficiency
    semantic_matrices = {
        name: semantic_similarity_matrix(suspect_sentences, src_sents)
        for name, src_sents in sources.items()
    }

    for i, suspect_sent in enumerate(suspect_sentences):
        best = None  # (fused, semantic, exact, matched_sent, source_name)

        for name, src_sents in sources.items():
            if not src_sents:
                continue
            sem_row = semantic_matrices[name][i]
            for j, src_sent in enumerate(src_sents):
                sem_score = float(sem_row[j])
                # Only bother with exact-match cost if semantic is in a plausible range,
                # keeps this fast on larger corpora.
                exact_score = jaccard_similarity(suspect_sent, src_sent)
                fused = _fuse(sem_score, exact_score)

                if best is None or fused > best[0]:
                    best = (fused, sem_score, exact_score, src_sent, name)

        if best is not None:
            fused, sem_score, exact_score, matched_sent, name = best
            results.append(
                SentenceMatch(
                    suspect_sentence=suspect_sent,
                    matched_sentence=matched_sent,
                    source_name=name,
                    semantic_score=sem_score,
                    exact_score=exact_score,
                    fused_score=fused,
                    is_match=fused >= MATCH_THRESHOLD,
                )
            )
        else:
            results.append(
                SentenceMatch(
                    suspect_sentence=suspect_sent,
                    matched_sentence="",
                    source_name="",
                    semantic_score=0.0,
                    exact_score=0.0,
                    fused_score=0.0,
                    is_match=False,
                )
            )

    return results


def detect_pairwise(suspect_text: str, source_text: str, source_name: str = "Source Document") -> DetectionReport:
    """Compare one suspect document against a single source document."""
    return detect_against_corpus(suspect_text, {source_name: source_text})


def detect_against_corpus(suspect_text: str, corpus: dict[str, str]) -> DetectionReport:
    """
    Compare one suspect document against a corpus of named source documents.
    corpus: {source_name: source_text}
    """
    suspect_sentences = split_sentences(suspect_text)
    sources_sentences = {name: split_sentences(text) for name, text in corpus.items()}

    matches = _best_match_per_sentence(suspect_sentences, sources_sentences)

    flagged = sum(1 for m in matches if m.is_match)
    total = len(matches) if matches else 1
    overall_score = flagged / total

    return DetectionReport(
        overall_score=overall_score,
        matches=matches,
        total_sentences=len(matches),
        flagged_sentences=flagged,
    )
