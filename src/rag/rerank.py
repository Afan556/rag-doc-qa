from sentence_transformers import CrossEncoder


class Reranker:
    """Scores (question, chunk) pairs together. Slower than the embedding search, but more accurate."""

    def __init__(self, model_name="cross-encoder/ms-marco-MiniLM-L-6-v2"):
        self.model = CrossEncoder(model_name)

    def rerank(self, query, chunks, top_n=5):
        pairs = [(query, c["text"]) for c in chunks]
        scores = self.model.predict(pairs)
        for chunk, score in zip(chunks, scores):
            chunk["rerank_score"] = float(score)
        return sorted(chunks, key=lambda c: c["rerank_score"], reverse=True)[:top_n]