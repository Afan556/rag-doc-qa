import os

from openai import OpenAI


class LLM:
    """Thin wrapper around any OpenAI-compatible chat API. Provider is chosen in .env."""

    def __init__(self, model=None):
        api_key = os.getenv("LLM_API_KEY")
        base_url = os.getenv("LLM_BASE_URL")
        self.model = (model or os.getenv("LLM_MODEL") or "").removeprefix("models/")
        if not (api_key and base_url and self.model):
            raise RuntimeError("Set LLM_API_KEY, LLM_BASE_URL and LLM_MODEL in your .env file")
        self.client = OpenAI(api_key=api_key, base_url=base_url)

    def chat(self, system, user):
        response = self.client.chat.completions.create(
            model=self.model,
            temperature=0,  # no randomness: keeps evaluation runs comparable
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
        )
        return response.choices[0].message.content