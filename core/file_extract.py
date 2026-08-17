"""
File extraction utilities. Pulls plain text out of uploaded .txt, .pdf, and
.docx files so the rest of the pipeline never has to know the source format.
"""
import io


def extract_text(uploaded_file) -> str:
    """
    Extract text from a Streamlit UploadedFile.
    Dispatches based on file extension.
    """
    name = uploaded_file.name.lower()

    if name.endswith(".txt"):
        return _extract_txt(uploaded_file)
    elif name.endswith(".pdf"):
        return _extract_pdf(uploaded_file)
    elif name.endswith(".docx"):
        return _extract_docx(uploaded_file)
    else:
        raise ValueError(f"Unsupported file type: {name}. Use .txt, .pdf, or .docx")


def _extract_txt(uploaded_file) -> str:
    raw = uploaded_file.read()
    return raw.decode("utf-8", errors="ignore")


def _extract_pdf(uploaded_file) -> str:
    from pypdf import PdfReader

    reader = PdfReader(io.BytesIO(uploaded_file.read()))
    text_parts = []
    for page in reader.pages:
        page_text = page.extract_text()
        if page_text:
            text_parts.append(page_text)
    return "\n".join(text_parts)


def _extract_docx(uploaded_file) -> str:
    from docx import Document

    doc = Document(io.BytesIO(uploaded_file.read()))
    return "\n".join(p.text for p in doc.paragraphs if p.text.strip())
