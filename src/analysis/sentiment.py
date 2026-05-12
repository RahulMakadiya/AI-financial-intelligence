"""LLM-based financial sentiment analysis using Ollama."""
from __future__ import annotations

import json
import re

import ollama

from src.config import OLLAMA_MODEL
from src.models.schemas import SentimentLabel, SentimentResult


def _parse_json(text: str) -> dict:
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", text, re.DOTALL)
        if match:
            try:
                return json.loads(match.group())
            except json.JSONDecodeError:
                pass
    return {}


def analyze_sentiment(text: str, ticker: str = "") -> SentimentResult:
    prompt = f"""You are a financial sentiment analyst. Analyze the text below about {ticker or "a company"}.

Text: {text[:3000]}

Return ONLY a JSON object with these exact fields:
{{
  "label": "positive" | "negative" | "neutral",
  "score": <float 0.0-1.0 confidence>,
  "summary": "<2-3 sentence financial summary>",
  "key_themes": ["<theme1>", "<theme2>", "<theme3>"],
  "risks": ["<risk1>", "<risk2>"],
  "opportunities": ["<opportunity1>", "<opportunity2>"]
}}"""

    response = ollama.chat(
        model=OLLAMA_MODEL,
        messages=[{"role": "user", "content": prompt}],
        format="json",
    )
    data = _parse_json(response.message.content)

    return SentimentResult(
        label=SentimentLabel(data.get("label", "neutral")),
        score=max(0.0, min(1.0, float(data.get("score", 0.5)))),
        summary=data.get("summary", ""),
        key_themes=data.get("key_themes", []),
        risks=data.get("risks", []),
        opportunities=data.get("opportunities", []),
    )
