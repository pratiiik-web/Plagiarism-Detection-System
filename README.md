# Hybrid Plagiarism Detector

A plagiarism detection system combining exact n-gram matching with
Sentence-BERT semantic similarity, so it catches both copy-paste plagiarism
and paraphrased plagiarism (which pure string-matching tools miss).

## How it works

1. **Exact match layer** — text is broken into n-gram "shingles" and compared
   using Jaccard similarity. Fast, catches verbatim/lightly-edited copying.
2. **Semantic match layer** — sentences are embedded with `all-MiniLM-L6-v2`
   (Sentence-BERT) and compared via cosine similarity. Catches reworded
   plagiarism that shares no exact phrasing.
3. **Fusion** — both scores are combined per sentence pair (65% semantic,
   35% exact) into a single fused score. Sentences above threshold are
   flagged, with the specific matching source sentence attributed.

## Modes

- **Pairwise**: compare one suspect document against one source document
- **Corpus**: compare one suspect document against multiple named sources,
  returning the best-matching source per suspect sentence

## Running locally

```bash
pip install -r requirements.txt
streamlit run app.py
```

First run downloads the Sentence-BERT model (~90MB) from Hugging Face.

## Project structure

```
plagiarism_detector/
├── app.py                  # Streamlit UI
├── core/
│   ├── preprocess.py       # sentence splitting, text cleaning
│   ├── exact_match.py      # n-gram Jaccard similarity
│   ├── semantic_match.py   # Sentence-BERT embeddings + cosine similarity
│   └── detector.py         # fusion logic, pairwise/corpus detection, reporting
├── tests/
│   └── test_detector.py    # sanity tests
├── requirements.txt
└── runtime.txt              # pins Python 3.11 for Streamlit Cloud
```
