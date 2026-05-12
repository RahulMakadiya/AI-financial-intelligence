"""Portfolio risk scoring: volatility + fundamentals + sentiment."""
from __future__ import annotations

from typing import Optional

import numpy as np
import yfinance as yf

from src.models.schemas import MarketData, RiskScore, SentimentResult


def _volatility_risk(ticker: str) -> float:
    hist = yf.Ticker(ticker).history(period="1y")
    if hist.empty or len(hist) < 30:
        return 50.0
    annual_vol = hist["Close"].pct_change().dropna().std() * np.sqrt(252) * 100
    return round(min(float(annual_vol), 100.0), 1)


def _fundamental_risk(data: MarketData) -> float:
    score = 40.0
    if data.pe_ratio is not None:
        if data.pe_ratio < 0:
            score += 30
        elif data.pe_ratio > 50:
            score += 20
        elif data.pe_ratio > 25:
            score += 10
    if data.debt_to_equity is not None:
        if data.debt_to_equity > 2.0:
            score += 20
        elif data.debt_to_equity > 1.0:
            score += 10
    if data.revenue_growth is not None:
        if data.revenue_growth < -0.1:
            score += 15
        elif data.revenue_growth > 0.2:
            score -= 10
    return round(min(max(score, 0.0), 100.0), 1)


def score_risk(
    ticker: str,
    market_data: MarketData,
    sentiment_result: Optional[SentimentResult] = None,
) -> RiskScore:
    vol = _volatility_risk(ticker)
    fund = _fundamental_risk(market_data)
    sent_map = {"negative": 75.0, "positive": 25.0}
    sent = sent_map.get(sentiment_result.label.value, 50.0) if sentiment_result else 50.0

    overall = round(vol * 0.4 + fund * 0.4 + sent * 0.2, 1)

    factors: list[str] = []
    if vol > 65:
        factors.append(f"High annualized volatility ({vol:.0f}%)")
    if market_data.pe_ratio is not None and market_data.pe_ratio < 0:
        factors.append("Negative earnings (P/E < 0)")
    elif market_data.pe_ratio is not None and market_data.pe_ratio > 50:
        factors.append(f"Elevated P/E ratio ({market_data.pe_ratio:.1f}x)")
    if market_data.debt_to_equity is not None and market_data.debt_to_equity > 2.0:
        factors.append(f"High debt-to-equity ({market_data.debt_to_equity:.2f})")
    if market_data.revenue_growth is not None and market_data.revenue_growth < -0.1:
        factors.append(f"Declining revenue ({market_data.revenue_growth:.1%})")

    return RiskScore(
        overall_score=overall,
        volatility_risk=vol,
        fundamental_risk=fund,
        sentiment_risk=sent,
        factors=factors,
    )
