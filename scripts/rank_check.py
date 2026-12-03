import json
import os
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[1]))
sys.stdout.reconfigure(encoding="utf-8")

from dotenv import load_dotenv

from src.rag.index import Retriever
from src.rag.rerank import Reranker

load_dotenv()

model = os.getenv("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
retriever = Retriever(
    "data/processed/chunks_800_100.jsonl",
    f"data/processed/index_chunks_800_100_{model.split('/')[-1]}.faiss",
    model,
)
reranker = Reranker()


def is_gold(chunk, q):
    """A chunk counts as correct if it is from the right paper and contains a key phrase."""
    text = " ".join(chunk["text"].lower().split())
    return chunk["source"] == q["source"] and any(p in text for p in q["phrases"])


def first_gold_rank(chunks, q):
    for rank, chunk in enumerate(chunks, start=1):
        if is_gold(chunk, q):
            return rank
    return None


with open("eval/results/seed_questions.json", encoding="utf-8") as f:
    questions = json.load(f)

for q in questions:
    dense = retriever.search(q["question"], 50)
    print(q["question"])
    print(f"  dense only:       first correct chunk at rank {first_gold_rank(dense, q) or 'NOT in top 50'}")

    for pool in (20, 50):
        candidates = [dict(c) for c in dense[:pool]]
        reranked = reranker.rerank(q["question"], candidates, top_n=pool)
        rank = first_gold_rank(reranked, q) or f"NOT in top {pool}"
        print(f"  reranked pool {pool}: first correct chunk at rank {rank}")
    print()