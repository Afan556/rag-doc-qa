import json
import sys

sys.stdout.reconfigure(encoding="utf-8")

source, phrase = sys.argv[1], sys.argv[2].lower()
for line in open("data/processed/chunks_800_100.jsonl", encoding="utf-8"):
    c = json.loads(line)
    if source in c["source"] and phrase in c["text"].lower():
        print(f"[{c['source']} p{c['page']} id={c['id']}]")
        print(c["text"][:400], "\n")