import json
from pathlib import Path

from pypdf import PdfReader


def load_pdf(path):
    """Read a PDF and return a list of {"page": int, "text": str}."""
    reader = PdfReader(path)
    pages = []
    for i, page in enumerate(reader.pages):
        text = page.extract_text() or ""
        text = " ".join(text.split())  # collapse extra whitespace/newlines
        if text:
            pages.append({"page": i + 1, "text": text})
    return pages


def chunk_text(text, chunk_size=800, overlap=100):
    """Split text into pieces of chunk_size characters, overlapping a bit."""
    if overlap >= chunk_size:
        raise ValueError("overlap must be smaller than chunk_size")

    chunks = []
    start = 0
    while start < len(text):
        piece = text[start:start + chunk_size]
        if len(piece) >= 50:  # skip tiny leftover pieces
            chunks.append(piece)
        start += chunk_size - overlap
    return chunks


def ingest_folder(raw_dir, chunk_size=800, overlap=100):
    """Load every PDF in raw_dir and return a list of chunk dicts."""
    all_chunks = []
    for pdf_path in sorted(Path(raw_dir).glob("*.pdf")):
        pages = load_pdf(pdf_path)
        for page in pages:
            for piece in chunk_text(page["text"], chunk_size, overlap):
                all_chunks.append({
                    "id": len(all_chunks),
                    "source": pdf_path.name,
                    "page": page["page"],
                    "text": piece,
                })
    return all_chunks


def save_chunks(chunks, out_path):
    with open(out_path, "w", encoding="utf-8") as f:
        for chunk in chunks:
            f.write(json.dumps(chunk) + "\n")