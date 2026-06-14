"""Embedding generation via OpenRouter (OpenAI-compatible API).

Uses the project's own PROVIDER_API_KEY. The model and base URL are configurable
from .env:

    EMBEDDING_MODEL=openai/text-embedding-3-small
    EMBEDDING_BASE_URL=https://openrouter.ai/api/v1   # the SDK appends /embeddings
"""

import os

from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

EMBEDDING_BASE_URL = os.getenv("EMBEDDING_BASE_URL", "https://openrouter.ai/api/v1")
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "openai/text-embedding-3-small")
PROVIDER_API_KEY = os.getenv("PROVIDER_API_KEY", "")

# Dedicated synchronous client for embeddings (placeholder if there is no key).
_client = OpenAI(base_url=EMBEDDING_BASE_URL, api_key=PROVIDER_API_KEY or "not-set")


def embed_texts(texts: list[str]) -> list[list[float]]:
    """Return the embedding of each text, in the same input order.

    Makes a single call with the whole batch. Raises if there is no API key."""
    if not texts:
        return []
    if not PROVIDER_API_KEY:
        raise RuntimeError("PROVIDER_API_KEY is missing in the .env file")
    resp = _client.embeddings.create(model=EMBEDDING_MODEL, input=texts)
    # Reorder by index in case the provider does not preserve the order.
    ordered = sorted(resp.data, key=lambda d: d.index)
    return [d.embedding for d in ordered]


def embed_text(text: str) -> list[float]:
    """Embedding of a single text."""
    return embed_texts([text])[0]


if __name__ == "__main__":
    vectors = embed_texts(["hello world", "TailWag subscribe and save churn"])
    print(f"Model: {EMBEDDING_MODEL}")
    print(f"Base URL: {EMBEDDING_BASE_URL}")
    print(f"Texts embedded: {len(vectors)}")
    print(f"Dimension: {len(vectors[0])}")
