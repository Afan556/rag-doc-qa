import argparse
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[1]))

from src.rag.ingest import ingest_folder, save_chunks

parser = argparse.ArgumentParser()
parser.add_argument("--chunk-size", type=int, default=800)
parser.add_argument("--overlap", type=int, default=100)
args = parser.parse_args()

chunks, dropped = ingest_folder("data/raw", args.chunk_size, args.overlap)

out_path = f"data/processed/chunks_{args.chunk_size}_{args.overlap}.jsonl"
save_chunks(chunks, out_path)

print(f"Saved {len(chunks)} chunks to {out_path}")
print(f"Dropped {dropped} bibliography/table-looking chunks")