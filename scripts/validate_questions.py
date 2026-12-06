import json
import sys
from collections import Counter

sys.stdout.reconfigure(encoding="utf-8")

chunks_path = sys.argv[1] if len(sys.argv) > 1 else "data/processed/chunks_800_100.jsonl"
chunks = [json.loads(line) for line in open(chunks_path, encoding="utf-8")]
questions = json.load(open("eval/questions.json", encoding="utf-8"))


def norm(text):
    return " ".join(text.lower().split())


problems = 0
ids = [q["id"] for q in questions]
for dup in {i for i in ids if ids.count(i) > 1}:
    print(f"DUPLICATE ID {dup}")
    problems += 1

for q in questions:
    if q["source"] is None:
        continue
    phrases = [norm(p) for p in q["phrases"]]
    matches = [c for c in chunks if c["source"] == q["source"] and any(p in norm(c["text"]) for p in phrases)]
    if not matches:
        print(f"NO MATCH   {q['id']}: no chunk contains your phrases -> {q['phrases']}")
        problems += 1
    elif len(matches) > 5:
        print(f"TOO BROAD  {q['id']}: {len(matches)} chunks match -> use a more specific phrase")
        problems += 1

answerable = [q for q in questions if q["source"] is not None]
print()
print(f"{len(questions)} questions: {len(answerable)} answerable, {len(questions) - len(answerable)} unanswerable")
print("per paper:", dict(Counter(q["source"] for q in answerable)))
print("per type: ", dict(Counter(q["type"] for q in questions)))
print(f"{problems} problems")