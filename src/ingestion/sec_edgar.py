"""Fetch SEC EDGAR filings (10-K / 10-Q) for a given ticker."""
from __future__ import annotations

import re
import time
from typing import Optional

import requests

from src.models.schemas import Filing

EDGAR_BASE = "https://data.sec.gov"
SEC_BASE = "https://www.sec.gov"
_HEADERS = {"User-Agent": "FinanceAI research@financeai.com", "Accept-Encoding": "gzip, deflate"}


def get_cik_from_ticker(ticker: str) -> Optional[str]:
    url = f"{SEC_BASE}/files/company_tickers.json"
    resp = requests.get(url, headers=_HEADERS, timeout=10)
    resp.raise_for_status()
    upper = ticker.upper()
    for entry in resp.json().values():
        if entry["ticker"] == upper:
            return str(entry["cik_str"]).zfill(10)
    return None


def chunk_text(text: str, chunk_size: int = 800, overlap: int = 80) -> list[str]:
    chunks, start = [], 0
    while start < len(text):
        chunks.append(text[start : start + chunk_size])
        start += chunk_size - overlap
    return [c for c in chunks if c.strip()]


def _fetch_filing_content(cik: int, accession_number: str) -> str:
    acc_clean = accession_number.replace("-", "")
    index_url = f"{SEC_BASE}/Archives/edgar/data/{cik}/{acc_clean}/{accession_number}-index.json"
    try:
        resp = requests.get(index_url, headers=_HEADERS, timeout=15)
        resp.raise_for_status()
        for doc in resp.json().get("documents", []):
            if doc.get("type") in {"10-K", "10-Q", "10-K/A", "10-Q/A"}:
                doc_url = f"{SEC_BASE}/Archives/edgar/data/{cik}/{acc_clean}/{doc['name']}"
                doc_resp = requests.get(doc_url, headers=_HEADERS, timeout=30)
                text = re.sub(r"<[^>]+>", " ", doc_resp.text)
                return re.sub(r"\s+", " ", text).strip()[:60_000]
    except Exception:
        pass
    return ""


def get_recent_filings(
    ticker: str,
    form_types: list[str] | None = None,
    limit: int = 3,
) -> list[Filing]:
    if form_types is None:
        form_types = ["10-K", "10-Q"]

    cik = get_cik_from_ticker(ticker)
    if not cik:
        raise ValueError(f"CIK not found for ticker: {ticker}")

    url = f"{EDGAR_BASE}/submissions/CIK{cik}.json"
    resp = requests.get(url, headers=_HEADERS, timeout=10)
    resp.raise_for_status()
    recent = resp.json().get("filings", {}).get("recent", {})

    forms = recent.get("form", [])
    dates = recent.get("filingDate", [])
    accessions = recent.get("accessionNumber", [])

    filings: list[Filing] = []
    for i, form in enumerate(forms):
        if len(filings) >= limit:
            break
        if form not in form_types:
            continue
        acc = accessions[i]
        content = _fetch_filing_content(int(cik), acc)
        filings.append(
            Filing(
                ticker=ticker.upper(),
                cik=cik,
                form_type=form,
                filing_date=dates[i],
                accession_number=acc,
                content=content,
                url=f"{SEC_BASE}/Archives/edgar/data/{int(cik)}/{acc.replace('-', '')}/",
            )
        )
        time.sleep(0.15)  # SEC rate-limit courtesy

    return filings
