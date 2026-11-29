import json
import random
import sys

path = sys.argv[1] if len(sys.argv) > 1 else "data/processed/chunks_800_100.jsonl"
with open(path, encoding="utf-8") as f:
    chunks = [json.loads(line) for line in f]

print("total chunks:", len(chunks))
print("with ligature chars:", sum("\ufb01" in c["text"] or "\ufb02" in c["text"] for c in chunks))
print("with 'arXiv preprint':", sum("arXiv preprint" in c["text"] for c in chunks))
print("shorter than 200 chars:", sum(len(c["text"]) < 200 for c in chunks))

per_source = {}
for c in chunks:
    per_source[c["source"]] = per_source.get(c["source"], 0) + 1
print("chunks per paper:")
for name, n in sorted(per_source.items()):
    print(f"  {name}: {n}")

# samples go to a UTF-8 file so the Windows console can't garble them
random.seed(1)
with open("data/processed/samples.txt", "w", encoding="utf-8") as f:
    for c in random.sample(chunks, 5):
        f.write(f"[{c['source']} p{c['page']}]\n{c['text']}\n\n")
print("wrote data/processed/samples.txt")