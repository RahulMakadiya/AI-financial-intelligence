"""Fraud signal detection: Benford's Law + LLM-based filing analysis."""
from __future__ import annotations

import json
import math
import re
from collections import Counter

import ollama

from src.config import OLLAMA_MODEL
from src.models.schemas import FraudSignal


def _benford_score(numbers: list[float]) -> float:
    """Return 0-1 deviation score from Benford's Law. Higher = more anomalous."""
    if len(numbers) < 50:
        return 0.0
    first_digits = []
    for n in numbers:
        s = str(abs(n)).replace(".", "").lstrip("0")
        if s:
            first_digits.append(int(s[0]))
    if not first_digits:
        return 0.0
    observed = Counter(first_digits)
    n = len(first_digits)
    chi_sq = sum(
        ((observed.get(d, 0) - math.log10(1 + 1 / d) * n) ** 2) / (math.log10(1 + 1 / d) * n)
        for d in range(1, 10)
    )
    return round(min(chi_sq / 20.0, 1.0), 3)


def _parse_json_list(text: str) -> list:
    try:
        data = json.loads(text)
        return data if isinstance(data, list) else data.get("signals", [])
    except json.JSONDecodeError:
        match = re.search(r"\[.*\]", text, re.DOTALL)
        if match:
            try:
                return json.loads(match.group())
            except json.JSONDecodeError:
                pass
    return []


def analyze_fraud_signals(
    filing_text: str,
    ticker: str,
    financial_numbers: list[float] | None = None,
) -> list[FraudSignal]:
    signals: list[FraudSignal] = []

    if financial_numbers:
        score = _benford_score(financial_numbers)
        if score > 0.5:
            signals.append(
                FraudSignal(
                    signal_type="Benford's Law Deviation",
                    severity="high" if score > 0.75 else "medium",
                    description=(
                        f"Financial figures deviate from Benford's Law (score {score:.2f}). "
                        "This statistical anomaly may indicate earnings manipulation."
                    ),
                    metric="benford_deviation",
                    value=score,
                    threshold=0.5,
                )
            )

    if not filing_text.strip():
        return signals

    prompt = f"""You are a forensic financial analyst. Review this SEC filing excerpt for fraud signals.

Ticker: {ticker}
Text: {filing_text[:4000]}

Look for:
- Revenue recognition manipulation or channel stuffing
- Unusual related-party transactions
- Aggressive / changed accounting estimates
- Going concern or auditor qualification notes
- Off-balance-sheet obligations
- Narrative inconsistencies vs reported numbers

Return ONLY a JSON array (empty [] if none found):
[{{"signal_type": "...", "severity": "low|medium|high", "description": "...", "metric": null, "value": null, "threshold": null}}]"""

    response = ollama.chat(
        model=OLLAMA_MODEL,
        messages=[{"role": "user", "content": prompt}],
        format="json",
    )
    for item in _parse_json_list(response.message.content):
        if isinstance(item, dict):
            try:
                signals.append(FraudSignal(**item))
            except Exception:
                pass

    return signals
