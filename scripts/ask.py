import argparse
import os
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[1]))
sys.stdout.reconfigure(encoding="utf-8")

from dotenv import load_dotenv

from src.rag.index import Retriever
from src.rag.llm import LLM
from src.rag.pipeline import answer
from src.rag.rerank import Reranker

load_dotenv()

parser = argparse.ArgumentParser()
parser.add_argument("question")
args = parser.parse_args()

model = os.getenv("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
retriever = Retriever(
    "data/processed/chunks_800_100.jsonl",
    f"data/processed/index_chunks_800_100_{model.split('/')[-1]}.faiss",
    model,
)

result = answer(args.question, retriever, Reranker(), LLM())

print("\nANSWER:")
print(result["answer"])

print("\nCITED SOURCES:")
if not result["cited"]:
    print("  (none cited)")
for n in result["cited"]:
    p = result["passages"][n - 1]
    print(f"  [{n}] {p['source']} p{p['page']}: {p['text'][:200]}...")

print("\nALL RETRIEVED:")
for n, p in enumerate(result["passages"], start=1):
    print(f"  [{n}] {p['source']} p{p['page']}  rerank={p['rerank_score']:.2f}")