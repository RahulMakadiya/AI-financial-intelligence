"""LangGraph ReAct agent — AI financial analyst powered by Ollama."""
from __future__ import annotations

from langchain_ollama import ChatOllama
from langgraph.checkpoint.memory import MemorySaver
from langgraph.prebuilt import create_react_agent

from src.config import OLLAMA_MODEL
from src.agents.tools import (
    analyze_news_sentiment,
    calculate_risk_score,
    fetch_latest_news,
    get_market_data,
    search_filings,
)

_SYSTEM = """\
You are an expert AI financial analyst with access to real-time market data, news feeds, \
SEC filings (via RAG), sentiment analysis, and risk scoring tools.

When analyzing a company:
1. Start with current market data to establish the baseline.
2. Fetch and assess recent news sentiment.
3. Search SEC filings for relevant disclosures (if available).
4. Calculate the risk score.
5. Synthesize all findings into a structured report.

Always structure your final answer with these sections:
- **Overview** – key facts and current market position
- **Sentiment** – news tone, key themes, and narrative
- **Risk Profile** – composite score and driving factors
- **Key Risks** – top 3 concerns an investor should monitor
- **Opportunities** – positive catalysts
- **Summary** – 2-3 actionable takeaways

Be data-driven, cite figures, and acknowledge uncertainty where it exists.\
"""

_memory = MemorySaver()
_TOOLS = [get_market_data, fetch_latest_news, search_filings, analyze_news_sentiment, calculate_risk_score]


def get_agent():
    llm = ChatOllama(model=OLLAMA_MODEL, temperature=0)
    return create_react_agent(
        model=llm,
        tools=_TOOLS,
        state_modifier=_SYSTEM,
        checkpointer=_memory,
    )


def run_analysis(query: str, thread_id: str = "default") -> str:
    agent = get_agent()
    result = agent.invoke(
        {"messages": [("user", query)]},
        config={"configurable": {"thread_id": thread_id}},
    )
    return result["messages"][-1].content
