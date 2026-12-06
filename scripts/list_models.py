import os

from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

client = OpenAI(api_key=os.getenv("LLM_API_KEY"), base_url=os.getenv("LLM_BASE_URL"))

skip = ("tts", "image", "live", "audio", "embedding", "imagen", "veo", "pro", "preview")
for model in sorted(client.models.list().data, key=lambda m: m.id):
    name = model.id.lower()
    if "flash" in name and not any(word in name for word in skip):
        print(model.id)