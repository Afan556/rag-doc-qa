import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[1]))
sys.stdout.reconfigure(encoding="utf-8")

from dotenv import load_dotenv

from src.rag.llm import LLM

load_dotenv()

llm = LLM()
print("model:", llm.model)
print(llm.chat("You are a helpful assistant.", "In one sentence, what is retrieval-augmented generation?"))