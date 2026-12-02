import argparse
import os
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[1]))
sys.stdout.reconfigure(encoding="utf-8")  # stop Windows console from choking on special characters

from dotenv import load_dotenv

from src.rag.index import Retriever

load_dotenv()

parser = argparse.ArgumentParser()
parser.add_argument("query")
parser.add_argument("-k", type=int, default=5)
args = parser.parse_args()

model = os.getenv("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
retriever = Retriever(
    "data/processed/chunks_800_100.jsonl",
    f"data/processed/index_chunks_800_100_{model.split('/')[-1]}.faiss",
    model,
)

for rank, r in enumerate(retriever.search(args.query, args.k), start=1):
    print(f"{rank}. [{r['source']} p{r['page']}] score={r['score']:.3f}")
    print(f"   {r['text'][:250]}...\n")