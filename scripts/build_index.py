import argparse
import os
import sys
import time
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[1]))

import faiss
from dotenv import load_dotenv

from src.rag.index import build_index, load_chunks

load_dotenv()

parser = argparse.ArgumentParser()
parser.add_argument("--chunks", default="data/processed/chunks_800_100.jsonl")
parser.add_argument("--model", default=os.getenv("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2"))
args = parser.parse_args()

chunks = load_chunks(args.chunks)

start = time.time()
index = build_index(chunks, args.model)
seconds = time.time() - start

# name the index after its chunk file and model so we can keep several for the evaluation phase
chunk_name = Path(args.chunks).stem
model_name = args.model.split("/")[-1]
out_path = f"data/processed/index_{chunk_name}_{model_name}.faiss"
faiss.write_index(index, out_path)

print(f"Indexed {index.ntotal} chunks, dimension {index.d}, in {seconds:.1f}s")
print(f"Saved to {out_path}")