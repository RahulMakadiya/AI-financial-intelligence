from __future__ import annotations

from enum import Enum
from typing import Optional

from pydantic import BaseModel, Field


class SentimentLabel(str, Enum):
    POSITIVE = "positive"
    NEGATIVE = "negative"
    NEUTRAL = "neutral"


class Filing(BaseModel):
    ticker: str
    cik: str
    form_type: str
    filing_date: str
    accession_number: str
    content: str
    url: str


class NewsArticle(BaseModel):
    title: str
    content: str
    source: str
    published_at: str
    url: str
    ticker: Optional[str] = None


class MarketData(BaseModel):
    ticker: str
    current_price: float
    price_change_pct: float
    volume: int
    market_cap: Optional[float] = None
    pe_ratio: Optional[float] = None
    revenue_growth: Optional[float] = None
    debt_to_equity: Optional[float] = None


class SentimentResult(BaseModel):
    label: SentimentLabel
    score: float
    summary: str
    key_themes: list[str] = Field(default_factory=list)
    risks: list[str] = Field(default_factory=list)
    opportunities: list[str] = Field(default_factory=list)


class FraudSignal(BaseModel):
    signal_type: str
    severity: str
    description: str
    metric: Optional[str] = None
    value: Optional[float] = None
    threshold: Optional[float] = None


class RiskScore(BaseModel):
    overall_score: float
    volatility_risk: float
    fundamental_risk: float
    sentiment_risk: float
    factors: list[str] = Field(default_factory=list)


class AnalysisReport(BaseModel):
    ticker: str
    generated_at: str
    sentiment: Optional[SentimentResult] = None
    fraud_signals: list[FraudSignal] = Field(default_factory=list)
    risk_score: Optional[RiskScore] = None
    market_data: Optional[MarketData] = None
    executive_summary: str
    recommendations: list[str] = Field(default_factory=list)
