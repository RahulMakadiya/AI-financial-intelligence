"""High-level retrieval and ingestion helpers."""
from __future__ import annotations

from src.models.schemas import Filing, NewsArticle
from src.rag import vector_store
from src.rag.embedder import embed_text, embed_texts


def retrieve(
    query: str,
    collection_name: str,
    n_results: int = 5,
    ticker: str | None = None,
) -> list[dict]:
    query_emb = embed_text(query)
    where = {"ticker": ticker.upper()} if ticker else None
    return vector_store.query_documents(
        collection_name=collection_name,
        query_embedding=query_emb,
        n_results=n_results,
        where=where,
    )


def ingest_filing(filing: Filing) -> None:
    if not filing.content.strip():
        return
    from src.ingestion.sec_edgar import chunk_text

    chunks = chunk_text(filing.content, chunk_size=800, overlap=80)
    embeddings = embed_texts(chunks)
    metadatas = [
        {
            "ticker": filing.ticker,
            "form_type": filing.form_type,
            "date": filing.filing_date,
            "url": filing.url,
        }
        for _ in chunks
    ]
    vector_store.add_documents("sec_filings", chunks, embeddings, metadatas)


def ingest_news(articles: list[NewsArticle]) -> None:
    if not articles:
        return
    texts = [f"{a.title}\n{a.content}" for a in articles]
    embeddings = embed_texts(texts)
    metadatas = [
        {"ticker": a.ticker or "", "source": a.source, "date": a.published_at, "url": a.url}
        for a in articles
    ]
    vector_store.add_documents("news_articles", texts, embeddings, metadatas)
