import streamlit as st
from core.detector import detect_pairwise, detect_against_corpus, MATCH_THRESHOLD
from core.file_extract import extract_text

st.set_page_config(page_title="Plagiarism Detector", page_icon="🔍", layout="wide")

SUPPORTED_TYPES = ["txt", "pdf", "docx"]


def get_text_input(label: str, key: str) -> str:
    """
    Renders a paste-or-upload toggle for a single document and returns its text.
    """
    input_mode = st.radio(
        f"{label} input method",
        ["Paste text", "Upload file"],
        horizontal=True,
        key=f"{key}_mode",
        label_visibility="collapsed",
    )
    if input_mode == "Paste text":
        return st.text_area(label, height=200, key=f"{key}_paste")
    else:
        uploaded = st.file_uploader(
            label, type=SUPPORTED_TYPES, key=f"{key}_upload"
        )
        if uploaded is None:
            return ""
        try:
            return extract_text(uploaded)
        except Exception as e:
            st.error(f"Couldn't read {uploaded.name}: {e}")
            return ""

st.title("🔍 Hybrid Plagiarism Detector")
st.caption(
    "Combines exact n-gram matching with Sentence-BERT semantic similarity "
    "to catch both copy-paste and paraphrased plagiarism."
)

mode = st.radio(
    "Comparison mode",
    ["Pairwise (one vs one)", "Corpus (one vs many)"],
    horizontal=True,
)

st.markdown("### Suspect document")
suspect_text = get_text_input("Suspect document", key="suspect")

sources: dict[str, str] = {}

if mode == "Pairwise (one vs one)":
    st.markdown("### Source document")
    source_text = get_text_input("Source document", key="source")
    if source_text.strip():
        sources = {"Source Document": source_text}
else:
    st.markdown("### Reference corpus — add one or more source documents")
    n_sources = st.number_input("Number of source documents", min_value=1, max_value=10, value=2)
    for i in range(int(n_sources)):
        st.markdown(f"**Source {i + 1}**")
        name = st.text_input(f"Source {i + 1} name", value=f"Source {i + 1}", key=f"name_{i}")
        text = get_text_input(f"Source {i + 1} text", key=f"src_{i}")
        if text.strip():
            sources[name] = text
        st.divider()

run = st.button("Run Detection", type="primary", use_container_width=True)

if run:
    if not suspect_text.strip():
        st.error("Please paste a suspect document first.")
    elif not sources:
        st.error("Please provide at least one source document.")
    else:
        with st.spinner("Analyzing... (first run downloads the Sentence-BERT model, ~90MB)"):
            if mode == "Pairwise (one vs one)":
                name, text = next(iter(sources.items()))
                report = detect_pairwise(suspect_text, text, name)
            else:
                report = detect_against_corpus(suspect_text, sources)

        st.divider()

        # --- Overall score ---
        score_pct = report.overall_score * 100
        color = "red" if score_pct >= 50 else "orange" if score_pct >= 20 else "green"
        c1, c2, c3 = st.columns(3)
        c1.metric("Plagiarism Score", f"{score_pct:.1f}%")
        c2.metric("Flagged Sentences", f"{report.flagged_sentences} / {report.total_sentences}")
        c3.metric("Match Threshold", f"{MATCH_THRESHOLD:.0%}")

        st.markdown(f"### Overall verdict: :{color}[{'High' if score_pct >= 50 else 'Moderate' if score_pct >= 20 else 'Low'} similarity]")

        st.divider()
        st.markdown("### Sentence-level breakdown")

        for m in report.matches:
            if m.is_match:
                with st.container(border=True):
                    st.markdown(f"🔴 **Fused score: {m.fused_score:.0%}**  ·  Semantic: {m.semantic_score:.0%}  ·  Exact: {m.exact_score:.0%}  ·  Source: *{m.source_name}*")
                    st.markdown(f"**Suspect:** {m.suspect_sentence}")
                    st.markdown(f"**Matched:** {m.matched_sentence}")
            else:
                with st.expander(f"🟢 No match — {m.suspect_sentence[:80]}..."):
                    st.markdown(f"Best fused score found: {m.fused_score:.0%} (below threshold)")

else:
    st.info("Paste your text above and click **Run Detection** to get started.")

with st.sidebar:
    st.header("How it works")
    st.markdown(
        """
        **1. Exact match** — n-gram (shingle) Jaccard similarity catches
        copy-paste and lightly edited text.

        **2. Semantic match** — Sentence-BERT embeddings + cosine similarity
        catches paraphrased plagiarism that exact matching would miss.

        **3. Fusion** — both scores are combined (65% semantic, 35% exact)
        into one fused score per sentence pair.

        Sentences with a fused score above the threshold are flagged as
        likely plagiarized, with the specific source sentence attributed.
        """
    )