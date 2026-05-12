"""Fetch financial news via Yahoo Finance and Google News RSS feeds."""
from __future__ import annotations

from datetime import datetime

import feedparser

from src.models.schemas import NewsArticle


def get_news(ticker: str, company_name: str = "", limit: int = 10) -> list[NewsArticle]:
    articles: list[NewsArticle] = []

    yf_url = f"https://feeds.finance.yahoo.com/rss/2.0/headline?s={ticker}&region=US&lang=en-US"
    for entry in feedparser.parse(yf_url).entries[:limit]:
        articles.append(
            NewsArticle(
                title=entry.get("title", ""),
                content=entry.get("summary", ""),
                source="Yahoo Finance",
                published_at=entry.get("published", datetime.now().isoformat()),
                url=entry.get("link", ""),
                ticker=ticker.upper(),
            )
        )

    query = company_name or ticker
    gnews_url = (
        f"https://news.google.com/rss/search?q={query}+stock&hl=en-US&gl=US&ceid=US:en"
    )
    for entry in feedparser.parse(gnews_url).entries[:limit]:
        articles.append(
            NewsArticle(
                title=entry.get("title", ""),
                content=entry.get("summary", entry.get("title", "")),
                source="Google News",
                published_at=entry.get("published", datetime.now().isoformat()),
                url=entry.get("link", ""),
                ticker=ticker.upper(),
            )
        )

    return articles[:limit]
