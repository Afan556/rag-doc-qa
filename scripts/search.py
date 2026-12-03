import argparse
import os
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[1]))
sys.stdout.reconfigure(encoding="utf-8")

from dotenv import load_dotenv

from src.rag.index import Retriever

load_dotenv()

parser = argparse.ArgumentParser()
parser.add_argument("query")
parser.add_argument("-k", type=int, default=5, help="how many results to show")
parser.add_argument("--rerank", action="store_true", help="rerank the candidates with a cross-encoder")
parser.add_argument("--candidates", type=int, default=20, help="how many chunks to rerank")
args = parser.parse_args()

model = os.getenv("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
retriever = Retriever(
    "data/processed/chunks_800_100.jsonl",
    f"data/processed/index_chunks_800_100_{model.split('/')[-1]}.faiss",
    model,
)

if args.rerank:
    from src.rag.rerank import Reranker

    candidates = retriever.search(args.query, args.candidates)
    results = Reranker().rerank(args.query, candidates, args.k)
else:
    results = retriever.search(args.query, args.k)

for rank, r in enumerate(results, start=1):
    extra = f" rerank={r['rerank_score']:.2f}" if "rerank_score" in r else ""
    print(f"{rank}. [{r['source']} p{r['page']}] dense={r['score']:.3f}{extra}")
    print(f"   {r['text'][:250]}...\n")