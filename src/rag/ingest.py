import json
import re
import unicodedata
from pathlib import Path

from pypdf import PdfReader


def clean_text(text):
    """Fix ligatures, collapse whitespace, and re-join words split by hyphens."""
    text = unicodedata.normalize("NFKC", text)           # "ﬁ" -> "fi"
    text = " ".join(text.split())                        # collapse whitespace/newlines
    text = re.sub(r"([a-z])- ([a-z])", r"\1\2", text)    # "trans- former" -> "transformer"
    return text

YEAR = re.compile(r"\b(?:19|20)\d{2}[a-z]?\b")
REF_HEADING = re.compile(r"\b(?:References|REFERENCES|Bibliography)\b")
APPENDIX = re.compile(r"\b(?:APPENDIX|Appendix)\b")


def strip_references(pages):
    """Remove the bibliography: from the 'References' heading until an 'Appendix' heading (or the end)."""
    kept = []
    in_refs = False
    for page in pages:
        text = page["text"]
        if in_refs:
            m = APPENDIX.search(text)
            if not m:
                continue  # still inside the bibliography, skip the page
            text = text[m.start():]
            in_refs = False
        else:
            m = REF_HEADING.search(text)
            # only treat it as the real heading if citation-looking years follow it
            if m and len(YEAR.findall(text[m.end():])) >= 3:
                text = text[:m.start()].strip()
                in_refs = True
        if text:
            kept.append({"page": page["page"], "text": text})
    return kept


def load_pdf(path):
    """Read a PDF and return a list of {"page": int, "text": str}."""
    reader = PdfReader(path)
    pages = []
    for i, page in enumerate(reader.pages):
        text = clean_text(page.extract_text() or "")
        if text:
            pages.append({"page": i + 1, "text": text})
    return pages


def chunk_text(text, chunk_size=800, overlap=100):
    """Split text into ~chunk_size character pieces without cutting words."""
    if overlap >= chunk_size:
        raise ValueError("overlap must be smaller than chunk_size")

    chunks = []
    start = 0
    while start < len(text):
        end = min(start + chunk_size, len(text))

        # if we're not at the end of the text, back up to the last space
        if end < len(text):
            last_space = text.rfind(" ", start, end)
            if last_space > start + overlap:
                end = last_space

        piece = text[start:end].strip()
        if len(piece) >= 50:
            chunks.append(piece)
        if end >= len(text):
            break

        # next chunk starts `overlap` characters back, moved forward to a word start
        start = end - overlap
        next_space = text.find(" ", start, end)
        if next_space != -1:
            start = next_space + 1
    return chunks


def looks_like_references(text):
    """Rough check for bibliography text: many years + citation-style words."""
    years = re.findall(r"\b(?:19|20)\d{2}[a-z]?\b", text)
    has_citation_words = "Proceedings" in text or "arXiv" in text or "pages " in text
    return len(years) >= 5 and has_citation_words

def mostly_numbers(text):
    """True for table-like chunks where a big share of characters are digits."""
    digits = sum(ch.isdigit() for ch in text)
    return digits / len(text) > 0.25

def ingest_folder(raw_dir, chunk_size=800, overlap=100):
    """Return (chunks, number_of_dropped_reference_chunks)."""
    all_chunks = []
    dropped = 0
    for pdf_path in sorted(Path(raw_dir).glob("*.pdf")):
        for page in strip_references(load_pdf(pdf_path)):
            for piece in chunk_text(page["text"], chunk_size, overlap):
                if looks_like_references(piece) or mostly_numbers(piece):
                    dropped += 1
                    continue
                all_chunks.append({
                    "id": len(all_chunks),
                    "source": pdf_path.name,
                    "page": page["page"],
                    "text": piece,
                })
    return all_chunks, dropped


def save_chunks(chunks, out_path):
    with open(out_path, "w", encoding="utf-8") as f:
        for chunk in chunks:
            f.write(json.dumps(chunk, ensure_ascii=False) + "\n")