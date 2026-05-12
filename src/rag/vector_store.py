"""ChromaDB persistent vector store."""
from __future__ import annotations

import uuid
from pathlib import Path

import chromadb

_DATA_DIR = Path("data/vector_store")
_DATA_DIR.mkdir(parents=True, exist_ok=True)

_client = chromadb.PersistentClient(path=str(_DATA_DIR))


def get_or_create_collection(name: str) -> chromadb.Collection:
    return _client.get_or_create_collection(
        name=name,
        metadata={"hnsw:space": "cosine"},
    )


def add_documents(
    collection_name: str,
    texts: list[str],
    embeddings: list[list[float]],
    metadatas: list[dict] | None = None,
    ids: list[str] | None = None,
) -> None:
    collection = get_or_create_collection(collection_name)
    if ids is None:
        ids = [str(uuid.uuid4()) for _ in texts]
    if metadatas is None:
        metadatas = [{} for _ in texts]
    collection.add(documents=texts, embeddings=embeddings, metadatas=metadatas, ids=ids)


def query_documents(
    collection_name: str,
    query_embedding: list[float],
    n_results: int = 5,
    where: dict | None = None,
) -> list[dict]:
    collection = get_or_create_collection(collection_name)
    count = collection.count()
    if count == 0:
        return []

    kwargs: dict = dict(
        query_embeddings=[query_embedding],
        n_results=min(n_results, count),
        include=["documents", "metadatas", "distances"],
    )
    if where:
        kwargs["where"] = where

    results = collection.query(**kwargs)
    return [
        {
            "content": doc,
            "metadata": results["metadatas"][0][i],
            "distance": results["distances"][0][i],
        }
        for i, doc in enumerate(results["documents"][0])
    ]
