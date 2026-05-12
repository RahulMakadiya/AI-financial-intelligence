"""Text embeddings via Ollama (nomic-embed-text or any embed model)."""
from __future__ import annotations

import ollama

from src.config import OLLAMA_EMBED_MODEL


def embed_text(text: str) -> list[float]:
    response = ollama.embed(model=OLLAMA_EMBED_MODEL, input=text)
    return response.embeddings[0]


def embed_texts(texts: list[str]) -> list[list[float]]:
    return [embed_text(t) for t in texts]
