"""LangGraph-compatible tools wrapping ingestion, RAG, and analysis modules."""
from __future__ import annotations

from langchain_core.tools import tool

from src.analysis import risk_scorer, sentiment
from src.ingestion import market_data as md_mod
from src.ingestion import news_feed
from src.rag import retriever


@tool
def get_market_data(ticker: str) -> str:
    """Get current price, volume, market cap, P/E ratio, and key fundamentals for a stock ticker."""
    data = md_mod.get_market_data(ticker.upper())
    cap = f"${data.market_cap / 1e9:.1f}B" if data.market_cap else "N/A"
    return (
        f"Market data for {ticker.upper()}:\n"
        f"  Price:          ${data.current_price:.2f} ({data.price_change_pct:+.2f}%)\n"
        f"  Volume:         {data.volume:,}\n"
        f"  Market Cap:     {cap}\n"
        f"  P/E Ratio:      {data.pe_ratio or 'N/A'}\n"
        f"  Revenue Growth: {f'{data.revenue_growth:.1%}' if data.revenue_growth else 'N/A'}\n"
        f"  Debt/Equity:    {data.debt_to_equity or 'N/A'}"
    )


@tool
def fetch_latest_news(ticker: str) -> str:
    """Fetch the 6 most recent news headlines and summaries for a company."""
    articles = news_feed.get_news(ticker.upper(), limit=6)
    if not articles:
        return f"No news found for {ticker}."
    lines = [f"News for {ticker.upper()}:"]
    for a in articles:
        lines.append(f"  [{a.source}] {a.title} ({a.published_at[:10]})")
    return "\n".join(lines)


@tool
def search_filings(ticker: str, query: str) -> str:
    """Semantic search over ingested SEC 10-K/10-Q filings. Returns relevant excerpts with citations."""
    docs = retriever.retrieve(query=query, collection_name="sec_filings", ticker=ticker.upper(), n_results=3)
    if not docs:
        return f"No filing data found for {ticker}. POST to /api/v1/ingest to load filings first."
    lines = [f"SEC filing excerpts for '{query}' ({ticker.upper()}):"]
    for i, doc in enumerate(docs, 1):
        m = doc["metadata"]
        lines.append(f"\n[{i}] {m.get('form_type', 'Filing')} — {m.get('date', 'unknown')}:")
        lines.append(doc["content"][:600])
    return "\n".join(lines)


@tool
def analyze_news_sentiment(ticker: str) -> str:
    """Run LLM-based financial sentiment analysis on the latest news for a company."""
    articles = news_feed.get_news(ticker.upper(), limit=6)
    if not articles:
        return f"No news available for {ticker}."
    combined = " ".join(f"{a.title}. {a.content}" for a in articles)
    r = sentiment.analyze_sentiment(combined, ticker.upper())
    return (
        f"Sentiment for {ticker.upper()}: {r.label.value.upper()} ({r.score:.0%} confidence)\n"
        f"Summary:       {r.summary}\n"
        f"Key themes:    {', '.join(r.key_themes)}\n"
        f"Risks:         {', '.join(r.risks)}\n"
        f"Opportunities: {', '.join(r.opportunities)}"
    )


@tool
def calculate_risk_score(ticker: str) -> str:
    """Calculate a composite 0-100 risk score based on volatility, fundamentals, and market sentiment."""
    data = md_mod.get_market_data(ticker.upper())
    score = risk_scorer.score_risk(ticker.upper(), data)
    factors = ", ".join(score.factors) if score.factors else "none identified"
    return (
        f"Risk score for {ticker.upper()}: {score.overall_score}/100\n"
        f"  Volatility risk:  {score.volatility_risk}/100\n"
        f"  Fundamental risk: {score.fundamental_risk}/100\n"
        f"  Sentiment risk:   {score.sentiment_risk}/100\n"
        f"Key factors: {factors}"
    )
