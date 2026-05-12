"""FastAPI route handlers for the financial intelligence platform."""
from __future__ import annotations

from datetime import datetime

from fastapi import APIRouter, BackgroundTasks, HTTPException
from pydantic import BaseModel

from src.agents.financial_analyst import run_analysis
from src.analysis import fraud_detector, risk_scorer, sentiment
from src.ingestion import market_data as md_mod
from src.ingestion import news_feed, sec_edgar
from src.models.schemas import AnalysisReport
from src.rag import retriever

router = APIRouter(prefix="/api/v1")


# ── Request schemas ──────────────────────────────────────────────────────────

class AnalysisRequest(BaseModel):
    ticker: str
    query: str | None = None
    thread_id: str | None = None


class IngestRequest(BaseModel):
    ticker: str
    form_types: list[str] = ["10-K", "10-Q"]
    limit: int = 2


# ── Endpoints ────────────────────────────────────────────────────────────────

@router.get("/health")
def health():
    return {"status": "ok", "version": "0.1.0"}


@router.post("/analyze")
def analyze(req: AnalysisRequest):
    ticker = req.ticker.upper()
    query = req.query or (
        f"Give a comprehensive analysis of {ticker}: "
        "market overview, news sentiment, risk profile, and key investment considerations."
    )
    try:
        result = run_analysis(query, thread_id=req.thread_id or ticker)
        return {"ticker": ticker, "analysis": result}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/market/{ticker}")
def get_market(ticker: str):
    try:
        return md_mod.get_market_data(ticker.upper()).model_dump()
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/news/{ticker}")
def get_news(ticker: str, limit: int = 10):
    try:
        return [a.model_dump() for a in news_feed.get_news(ticker.upper(), limit=limit)]
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/sentiment/{ticker}")
def get_sentiment(ticker: str):
    try:
        articles = news_feed.get_news(ticker.upper(), limit=6)
        if not articles:
            raise HTTPException(status_code=404, detail="No news found for this ticker.")
        combined = " ".join(f"{a.title}. {a.content}" for a in articles)
        return sentiment.analyze_sentiment(combined, ticker.upper()).model_dump()
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/risk/{ticker}")
def get_risk(ticker: str):
    try:
        data = md_mod.get_market_data(ticker.upper())
        return risk_scorer.score_risk(ticker.upper(), data).model_dump()
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/fraud/{ticker}")
def get_fraud_signals(ticker: str):
    try:
        from src.rag import vector_store

        collection = vector_store.get_or_create_collection("sec_filings")
        if collection.count() == 0:
            raise HTTPException(
                status_code=404,
                detail="No filings ingested. POST to /api/v1/ingest first.",
            )
        docs = retriever.retrieve(
            "risk factors accounting revenue recognition", "sec_filings", ticker=ticker.upper(), n_results=4
        )
        filing_text = " ".join(d["content"] for d in docs)
        numbers = md_mod.get_financial_numbers(ticker.upper())
        signals = fraud_detector.analyze_fraud_signals(filing_text, ticker.upper(), numbers)
        return [s.model_dump() for s in signals]
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/ingest")
def ingest_filings(req: IngestRequest, background_tasks: BackgroundTasks):
    def _run():
        filings = sec_edgar.get_recent_filings(req.ticker.upper(), req.form_types, req.limit)
        for filing in filings:
            retriever.ingest_filing(filing)

    background_tasks.add_task(_run)
    return {"status": "ingestion started", "ticker": req.ticker.upper(), "limit": req.limit}


@router.get("/report/{ticker}")
def get_report(ticker: str):
    try:
        ticker = ticker.upper()
        data = md_mod.get_market_data(ticker)
        articles = news_feed.get_news(ticker, limit=6)
        sent = None
        if articles:
            combined = " ".join(f"{a.title}. {a.content}" for a in articles)
            sent = sentiment.analyze_sentiment(combined, ticker)
        risk = risk_scorer.score_risk(ticker, data, sent)

        return AnalysisReport(
            ticker=ticker,
            generated_at=datetime.now().isoformat(),
            sentiment=sent,
            fraud_signals=[],
            risk_score=risk,
            market_data=data,
            executive_summary=(
                f"{ticker} carries a risk score of {risk.overall_score}/100 with "
                f"{sent.label.value if sent else 'neutral'} market sentiment."
            ),
            recommendations=risk.factors or ["Monitor quarterly filings", "Review position sizing"],
        ).model_dump()
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
