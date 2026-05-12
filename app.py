"""Streamlit dashboard for the AI Financial Intelligence Platform."""
import requests
import streamlit as st
import plotly.graph_objects as go
import yfinance as yf

API = "http://localhost:8000/api/v1"

st.set_page_config(
    page_title="AI Financial Intelligence",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.title("📊 AI Financial Intelligence Platform")
st.caption("Powered by **Ollama** · **LangGraph** · **RAG** · **SEC EDGAR**")

# ── Sidebar ──────────────────────────────────────────────────────────────────
with st.sidebar:
    st.header("⚙️ Controls")
    ticker = (
        st.text_input("Ticker Symbol", value="AAPL", placeholder="AAPL, MSFT, TSLA…")
        .upper()
        .strip()
    )

    st.divider()
    st.subheader("📥 SEC Filing Ingestion")
    st.caption("Ingest before using Filing Q&A or Fraud Detection.")
    ingest_limit = st.slider("Number of filings", 1, 5, 2)
    if st.button("Ingest SEC Filings", type="primary", use_container_width=True):
        with st.spinner(f"Queuing ingestion for {ticker}…"):
            try:
                r = requests.post(
                    f"{API}/ingest",
                    json={"ticker": ticker, "limit": ingest_limit},
                    timeout=10,
                )
                st.success(f"✅ Ingestion started for **{ticker}**") if r.ok else st.error(r.text)
            except Exception as e:
                st.error(f"API unreachable: {e}")

    st.divider()
    try:
        r = requests.get(f"{API}/health", timeout=3)
        st.success("API online") if r.ok else st.error("API offline")
    except Exception:
        st.error("API offline — run `python main.py`")

    st.markdown("---")
    st.caption("Model: configured in `.env`  \nDB: `data/vector_store/`")


# ── Tabs ──────────────────────────────────────────────────────────────────────
tab_agent, tab_market, tab_news, tab_risk, tab_filings, tab_fraud = st.tabs([
    "🤖 AI Analyst",
    "📈 Market",
    "📰 Sentiment",
    "⚠️ Risk",
    "📄 Filings Q&A",
    "🔍 Fraud",
])


# ── Tab 1: AI Analyst (chat) ──────────────────────────────────────────────────
with tab_agent:
    st.subheader(f"AI Analyst — {ticker}")
    st.caption("Multi-step ReAct agent that calls market data, news, RAG, and risk tools automatically.")

    if "chat_history" not in st.session_state:
        st.session_state.chat_history = []

    for msg in st.session_state.chat_history:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

    if prompt := st.chat_input(f"Ask anything about {ticker}…"):
        st.session_state.chat_history.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)
        with st.chat_message("assistant"):
            with st.spinner("Agent thinking…"):
                try:
                    r = requests.post(
                        f"{API}/analyze",
                        json={
                            "ticker": ticker,
                            "query": f"[{ticker}] {prompt}",
                            "thread_id": ticker,
                        },
                        timeout=180,
                    )
                    answer = r.json().get("analysis", r.text) if r.ok else f"Error: {r.text}"
                except Exception as e:
                    answer = f"Could not reach API: {e}"
            st.markdown(answer)
            st.session_state.chat_history.append({"role": "assistant", "content": answer})

    if st.button("🗑 Clear chat", key="clear_chat"):
        st.session_state.chat_history = []
        st.rerun()


# ── Tab 2: Market Data ────────────────────────────────────────────────────────
with tab_market:
    st.subheader(f"Market Data — {ticker}")
    if st.button("Load Market Data", key="load_market"):
        with st.spinner("Fetching…"):
            try:
                r = requests.get(f"{API}/market/{ticker}", timeout=20)
                if r.ok:
                    st.session_state["mdata"] = r.json()
                    st.session_state["mdata_ticker"] = ticker
                else:
                    st.error(r.text)
            except Exception as e:
                st.error(str(e))

    md = st.session_state.get("mdata")
    if md and st.session_state.get("mdata_ticker") == ticker:
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Price", f"${md['current_price']:.2f}", f"{md['price_change_pct']:+.2f}%")
        c2.metric(
            "Market Cap",
            f"${md['market_cap'] / 1e9:.1f}B" if md.get("market_cap") else "N/A",
        )
        c3.metric("P/E Ratio", f"{md['pe_ratio']:.1f}" if md.get("pe_ratio") else "N/A")
        c4.metric(
            "Rev. Growth",
            f"{md['revenue_growth']:.1%}" if md.get("revenue_growth") else "N/A",
        )
        c1b, c2b = st.columns(2)
        c1b.metric("Volume", f"{md['volume']:,}")
        c2b.metric(
            "Debt / Equity",
            f"{md['debt_to_equity']:.2f}" if md.get("debt_to_equity") else "N/A",
        )

        st.subheader("6-Month Candlestick Chart")
        hist = yf.Ticker(ticker).history(period="6mo")
        if not hist.empty:
            fig = go.Figure(
                go.Candlestick(
                    x=hist.index,
                    open=hist["Open"],
                    high=hist["High"],
                    low=hist["Low"],
                    close=hist["Close"],
                    name=ticker,
                )
            )
            fig.update_layout(
                xaxis_rangeslider_visible=False,
                height=400,
                template="plotly_dark",
                margin=dict(l=0, r=0, t=20, b=0),
            )
            st.plotly_chart(fig, use_container_width=True)


# ── Tab 3: News & Sentiment ───────────────────────────────────────────────────
with tab_news:
    st.subheader(f"News & Sentiment — {ticker}")
    col_feed, col_sent = st.columns([3, 2])

    with col_sent:
        if st.button("Run Sentiment Analysis", key="run_sent"):
            with st.spinner("LLM analyzing headlines…"):
                try:
                    r = requests.get(f"{API}/sentiment/{ticker}", timeout=90)
                    if r.ok:
                        st.session_state["sent"] = r.json()
                        st.session_state["sent_ticker"] = ticker
                    else:
                        st.error(r.text)
                except Exception as e:
                    st.error(str(e))

        sent = st.session_state.get("sent")
        if sent and st.session_state.get("sent_ticker") == ticker:
            label = sent["label"].upper()
            color = {"POSITIVE": "green", "NEGATIVE": "red"}.get(label, "orange")
            st.markdown(f"### :{color}[{label}]")
            st.progress(sent["score"], text=f"Confidence {sent['score']:.0%}")
            if sent.get("key_themes"):
                st.markdown("**Key Themes**")
                for t in sent["key_themes"]:
                    st.markdown(f"- {t}")

    with col_feed:
        sent = st.session_state.get("sent")
        if sent and st.session_state.get("sent_ticker") == ticker:
            st.markdown(f"**Summary:** {sent['summary']}")
            r_col, o_col = st.columns(2)
            with r_col:
                st.markdown("**Risks**")
                for item in sent.get("risks", []):
                    st.markdown(f"🔴 {item}")
            with o_col:
                st.markdown("**Opportunities**")
                for item in sent.get("opportunities", []):
                    st.markdown(f"🟢 {item}")
            st.divider()

        st.subheader("Latest Headlines")
        try:
            r = requests.get(f"{API}/news/{ticker}?limit=8", timeout=15)
            if r.ok:
                for a in r.json():
                    with st.expander(f"[{a['source']}] {a['title'][:80]}"):
                        st.write(a["content"][:400] if a["content"] else "No content preview.")
                        st.caption(f"{a['published_at'][:10]} · [Source ↗]({a['url']})")
            else:
                st.warning("Could not load news.")
        except Exception as e:
            st.warning(f"News feed unavailable: {e}")


# ── Tab 4: Risk Score ─────────────────────────────────────────────────────────
with tab_risk:
    st.subheader(f"Risk Assessment — {ticker}")
    if st.button("Calculate Risk Score", key="calc_risk"):
        with st.spinner("Scoring…"):
            try:
                r = requests.get(f"{API}/risk/{ticker}", timeout=30)
                if r.ok:
                    st.session_state["risk"] = r.json()
                    st.session_state["risk_ticker"] = ticker
                else:
                    st.error(r.text)
            except Exception as e:
                st.error(str(e))

    risk = st.session_state.get("risk")
    if risk and st.session_state.get("risk_ticker") == ticker:
        gauge_col, bar_col = st.columns(2)

        with gauge_col:
            fig = go.Figure(
                go.Indicator(
                    mode="gauge+number",
                    value=risk["overall_score"],
                    title={"text": "Overall Risk Score"},
                    gauge={
                        "axis": {"range": [0, 100]},
                        "bar": {"color": "#6366f1"},
                        "steps": [
                            {"range": [0, 33], "color": "#22c55e"},
                            {"range": [33, 66], "color": "#f59e0b"},
                            {"range": [66, 100], "color": "#ef4444"},
                        ],
                        "threshold": {
                            "line": {"color": "white", "width": 3},
                            "thickness": 0.8,
                            "value": risk["overall_score"],
                        },
                    },
                )
            )
            fig.update_layout(height=280, template="plotly_dark", margin=dict(l=20, r=20, t=40, b=0))
            st.plotly_chart(fig, use_container_width=True)

        with bar_col:
            cats = ["Volatility", "Fundamental", "Sentiment"]
            vals = [risk["volatility_risk"], risk["fundamental_risk"], risk["sentiment_risk"]]
            colors = ["#ef4444" if v > 66 else "#f59e0b" if v > 33 else "#22c55e" for v in vals]
            fig2 = go.Figure(
                go.Bar(x=vals, y=cats, orientation="h", marker_color=colors, text=vals, textposition="outside")
            )
            fig2.update_layout(
                height=220,
                template="plotly_dark",
                xaxis_range=[0, 110],
                title="Risk Breakdown",
                margin=dict(l=0, r=40, t=40, b=0),
            )
            st.plotly_chart(fig2, use_container_width=True)

        if risk.get("factors"):
            st.markdown("**Risk Factors Identified**")
            for f in risk["factors"]:
                st.warning(f"⚠️ {f}")
        else:
            st.success("No major risk factors identified.")


# ── Tab 5: SEC Filing Q&A ─────────────────────────────────────────────────────
with tab_filings:
    st.subheader(f"SEC Filing Q&A — {ticker}")
    st.info(
        "Ingest filings first using the sidebar. The agent will search ingested 10-K/10-Q documents "
        "via RAG and answer using the retrieved context."
    )
    filing_q = st.text_input(
        "Ask about the filings:",
        placeholder="What are the main risk factors? How did revenue grow?",
        key="filing_q",
    )
    if filing_q:
        with st.spinner("Searching filings and generating answer…"):
            try:
                r = requests.post(
                    f"{API}/analyze",
                    json={
                        "ticker": ticker,
                        "query": f"Based on {ticker}'s SEC filings: {filing_q}",
                        "thread_id": f"{ticker}_filings",
                    },
                    timeout=180,
                )
                st.markdown(r.json().get("analysis", r.text) if r.ok else f"Error: {r.text}")
            except Exception as e:
                st.error(str(e))


# ── Tab 6: Fraud Detection ────────────────────────────────────────────────────
with tab_fraud:
    st.subheader(f"Fraud Signal Detection — {ticker}")
    st.info(
        "Requires filings to be ingested. Runs **Benford's Law** on reported financial figures "
        "and an **LLM forensic review** of filing text for accounting red flags."
    )
    if st.button("Run Fraud Detection", key="run_fraud"):
        with st.spinner("Analyzing for anomalies…"):
            try:
                r = requests.get(f"{API}/fraud/{ticker}", timeout=120)
                if r.ok:
                    signals = r.json()
                    if not signals:
                        st.success("✅ No fraud signals detected in the analyzed filings.")
                    else:
                        st.warning(f"⚠️ {len(signals)} signal(s) detected")
                        for s in signals:
                            sev = s.get("severity", "low")
                            icon = {"high": "🔴", "medium": "🟡", "low": "🟢"}.get(sev, "⚪")
                            with st.expander(f"{icon} [{sev.upper()}] {s['signal_type']}"):
                                st.write(s["description"])
                                if s.get("metric"):
                                    st.caption(
                                        f"Metric: **{s['metric']}** = {s.get('value', 'N/A')} "
                                        f"(threshold: {s.get('threshold', 'N/A')})"
                                    )
                else:
                    st.error(r.text)
            except Exception as e:
                st.error(str(e))
