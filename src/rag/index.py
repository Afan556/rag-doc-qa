import json

import faiss
import numpy as np
from sentence_transformers import SentenceTransformer


def load_chunks(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def build_index(chunks, model_name):
    """Embed every chunk and put the vectors in a FAISS index."""
    model = SentenceTransformer(model_name)
    texts = [c["text"] for c in chunks]
    embeddings = model.encode(
        texts, batch_size=32, show_progress_bar=True, normalize_embeddings=True
    )
    embeddings = np.asarray(embeddings, dtype="float32")

    index = faiss.IndexFlatIP(embeddings.shape[1])  # inner product = cosine (vectors are normalized)
    index.add(embeddings)
    return index


class Retriever:
    """Loads chunks + index + model, and finds the chunks closest to a question."""

    def __init__(self, chunks_path, index_path, model_name):
        self.chunks = load_chunks(chunks_path)
        self.index = faiss.read_index(str(index_path))
        self.model = SentenceTransformer(model_name)

    def search(self, query, k=5):
        q = self.model.encode([query], normalize_embeddings=True)
        q = np.asarray(q, dtype="float32")
        scores, ids = self.index.search(q, k)

        results = []
        for score, i in zip(scores[0], ids[0]):
            chunk = dict(self.chunks[i])  # copy, so we don't modify the original
            chunk["score"] = float(score)
            results.append(chunk)
        return results