import json
import random
import sys
from collections import defaultdict

per_source = int(sys.argv[1]) if len(sys.argv) > 1 else 5
seed = int(sys.argv[2]) if len(sys.argv) > 2 else 0

chunks = [json.loads(line) for line in open("data/processed/chunks_800_100.jsonl", encoding="utf-8")]
by_source = defaultdict(list)
for c in chunks:
    by_source[c["source"]].append(c)

random.seed(seed)
out_path = "data/processed/question_samples.txt"
with open(out_path, "w", encoding="utf-8") as f:
    for source, items in sorted(by_source.items()):
        for c in random.sample(items, min(per_source, len(items))):
            f.write(f"[{c['source']} p{c['page']}]\n{c['text']}\n\n")
print("wrote", out_path)