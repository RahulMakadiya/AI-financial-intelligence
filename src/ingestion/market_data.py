"""Market data and financial statements via yfinance."""
from __future__ import annotations

import numpy as np
import yfinance as yf

from src.models.schemas import MarketData


def get_market_data(ticker: str) -> MarketData:
    stock = yf.Ticker(ticker)
    info = stock.info
    hist = stock.history(period="5d")

    current_price = float(hist["Close"].iloc[-1]) if not hist.empty else 0.0
    prev_price = float(hist["Close"].iloc[-2]) if len(hist) > 1 else current_price
    change_pct = ((current_price - prev_price) / prev_price * 100) if prev_price else 0.0

    return MarketData(
        ticker=ticker.upper(),
        current_price=round(current_price, 2),
        price_change_pct=round(change_pct, 2),
        volume=int(hist["Volume"].iloc[-1]) if not hist.empty else 0,
        market_cap=info.get("marketCap"),
        pe_ratio=info.get("trailingPE"),
        revenue_growth=info.get("revenueGrowth"),
        debt_to_equity=info.get("debtToEquity"),
    )


def get_financial_numbers(ticker: str) -> list[float]:
    """Return all numeric values from income statement, balance sheet, and cash flow."""
    stock = yf.Ticker(ticker)
    numbers: list[float] = []
    for stmt in [stock.income_stmt, stock.balance_sheet, stock.cashflow]:
        if stmt is None or stmt.empty:
            continue
        for val in stmt.values.flatten():
            try:
                f = float(val)
                if not np.isnan(f) and abs(f) > 1_000:
                    numbers.append(abs(f))
            except (TypeError, ValueError):
                pass
    return numbers
