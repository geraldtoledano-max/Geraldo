import io
import re
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import pandas as pd
import streamlit as st
import yfinance as yf

try:
    import pdfplumber
except Exception:  # pdf parsing is optional at runtime
    pdfplumber = None


DEFAULT_UNIVERSE = {
    "Technology": ["AAPL", "MSFT", "NVDA", "AVGO", "AMD", "CRM", "ORCL", "ADBE"],
    "Energy": ["XOM", "CVX", "COP", "SLB", "EOG", "MPC", "VLO", "PSX"],
    "Industrials": ["CAT", "DE", "GE", "ETN", "RTX", "LMT", "UNP", "HON"],
    "Financials": ["JPM", "BAC", "GS", "MS", "BLK", "SCHW", "CB", "AIG"],
    "Healthcare": ["LLY", "UNH", "JNJ", "MRK", "ABBV", "ISRG", "TMO", "PFE"],
    "Consumer": ["AMZN", "WMT", "COST", "HD", "NKE", "SBUX", "MCD", "DIS"],
    "Utilities": ["NEE", "DUK", "SO", "EXC", "AEP", "XEL", "SRE", "D"],
    "Materials": ["LIN", "APD", "ECL", "NEM", "FCX", "DOW", "NUE", "SHW"],
}

SCENARIO_KEYWORDS = {
    "ai": ["Technology", "Industrials", "Utilities"],
    "inflation": ["Energy", "Materials", "Financials"],
    "rates down": ["Technology", "Consumer", "Real Estate"],
    "recession": ["Utilities", "Healthcare", "Consumer"],
    "geopolitical": ["Energy", "Industrials"],
    "deglobalization": ["Industrials", "Materials", "Energy"],
    "defense": ["Industrials", "Technology"],
    "aging": ["Healthcare", "Consumer"],
    "cloud": ["Technology"],
    "oil": ["Energy", "Industrials"],
    "chip": ["Technology", "Industrials"],
}


@dataclass
class BacktestResult:
    weights: Dict[str, float]
    basket_prices: pd.DataFrame
    basket_returns: pd.Series
    cumulative: pd.Series
    perf_table: pd.DataFrame


def normalize_text(value: str) -> str:
    return re.sub(r"\s+", " ", value.strip().lower())


def parse_rules_text(pdf_file, url_text: str, raw_text: str) -> str:
    chunks: List[str] = []

    if raw_text:
        chunks.append(raw_text)

    if url_text:
        chunks.append(url_text)

    if pdf_file is not None and pdfplumber is not None:
        with pdfplumber.open(io.BytesIO(pdf_file.read())) as pdf:
            pages = [p.extract_text() or "" for p in pdf.pages]
        chunks.append("\n".join(pages))

    return normalize_text("\n".join(chunks))


def infer_index_size(rules_text: str, default_size: int = 10) -> int:
    patterns = [
        r"(?:top|select|include|constituents?)\s*(\d{1,3})",
        r"(\d{1,3})\s*(?:stocks|names|constituents?)",
    ]
    for pattern in patterns:
        match = re.search(pattern, rules_text)
        if match:
            value = int(match.group(1))
            if 3 <= value <= 50:
                return value
    return default_size


def infer_rebalance_freq(rules_text: str) -> str:
    if "monthly" in rules_text:
        return "M"
    if "quarter" in rules_text:
        return "Q"
    if "semi-annual" in rules_text or "semi annual" in rules_text:
        return "2Q"
    return "Q"


def infer_themes(text: str) -> List[str]:
    text = normalize_text(text)
    sector_hits = {}
    for keyword, sectors in SCENARIO_KEYWORDS.items():
        if keyword in text:
            for sector in sectors:
                sector_hits[sector] = sector_hits.get(sector, 0) + 1

    ranked = sorted(sector_hits.items(), key=lambda x: x[1], reverse=True)
    themes = [name for name, _ in ranked[:3]]

    if not themes:
        themes = ["Technology", "Healthcare", "Industrials"]

    return themes


def universe_from_themes(themes: List[str]) -> List[str]:
    universe = []
    for theme in themes:
        universe.extend(DEFAULT_UNIVERSE.get(theme, []))
    return list(dict.fromkeys(universe))


def pick_constituents_ai(input_text: str, n_constituents: int) -> List[str]:
    themes = infer_themes(input_text)
    universe = universe_from_themes(themes)

    if len(universe) < n_constituents:
        flattened = [ticker for tickers in DEFAULT_UNIVERSE.values() for ticker in tickers]
        for ticker in flattened:
            if ticker not in universe:
                universe.append(ticker)
            if len(universe) >= n_constituents:
                break

    return universe[:n_constituents]


def download_adj_close(tickers: List[str], period: str = "2y") -> pd.DataFrame:
    raw = yf.download(tickers=tickers, period=period, auto_adjust=True, progress=False)
    if raw.empty:
        raise ValueError("No data returned from yfinance. Check tickers or connectivity.")

    if isinstance(raw.columns, pd.MultiIndex):
        prices = raw["Close"]
    else:
        prices = raw[["Close"]].rename(columns={"Close": tickers[0]})

    prices = prices.dropna(how="all")
    valid_cols = [c for c in prices.columns if prices[c].notna().sum() > 20]
    prices = prices[valid_cols].ffill().dropna()

    if prices.empty:
        raise ValueError("Unable to build a clean panel of price history for selected names.")

    return prices


def backtest_equal_weight(tickers: List[str], period: str = "2y") -> BacktestResult:
    prices = download_adj_close(tickers, period=period)
    constituents = list(prices.columns)
    w = 1 / len(constituents)
    weights = {ticker: w for ticker in constituents}

    returns = prices.pct_change().fillna(0)
    basket_returns = returns.mean(axis=1)
    cumulative = (1 + basket_returns).cumprod()

    ann_return = basket_returns.mean() * 252
    ann_vol = basket_returns.std() * (252**0.5)
    sharpe = ann_return / ann_vol if ann_vol > 0 else 0.0
    max_dd = (cumulative / cumulative.cummax() - 1).min()

    perf_table = pd.DataFrame(
        {
            "Metric": ["Annualized Return", "Annualized Vol", "Sharpe (rf=0)", "Max Drawdown"],
            "Value": [ann_return, ann_vol, sharpe, max_dd],
        }
    )

    return BacktestResult(
        weights=weights,
        basket_prices=prices,
        basket_returns=basket_returns,
        cumulative=cumulative,
        perf_table=perf_table,
    )


def scenario_flow(scenario_text: str, n_constituents: int):
    tickers = pick_constituents_ai(scenario_text, n_constituents)
    result = backtest_equal_weight(tickers)
    return tickers, result


def rules_flow(pdf_file, rules_url: str, additional_text: str):
    rules_text = parse_rules_text(pdf_file, rules_url, additional_text)
    n_constituents = infer_index_size(rules_text)
    _rebalance = infer_rebalance_freq(rules_text)  # parsed for transparency/future use

    tickers = pick_constituents_ai(rules_text, n_constituents)
    result = backtest_equal_weight(tickers)

    return rules_text, tickers, result


def main():
    st.set_page_config(page_title="Index Ideation & Backtester", layout="wide")
    st.title("📈 Index Ideation Tool + 2Y Backtester")

    st.markdown(
        """
        Define a market scenario in plain language **or** provide index rules (PDF / URL / text).
        The app picks a basket of stocks that should benefit from the narrative and runs a 2-year
        equal-weight backtest using `yfinance` data.
        """
    )

    mode = st.radio("Mode", ["Scenario Bot", "Rules-Based Backtest"])

    with st.sidebar:
        st.header("Settings")
        n_constituents = st.slider("Target number of constituents", min_value=5, max_value=30, value=10)
        run_btn = st.button("Run Backtest")

    if mode == "Scenario Bot":
        scenario = st.text_area(
            "Describe the market scenario",
            placeholder="Example: AI capex stays high, power demand rises, and defense budgets increase.",
            height=130,
        )

        if run_btn:
            if not scenario.strip():
                st.warning("Please enter a scenario first.")
                st.stop()

            with st.spinner("Building basket and running backtest..."):
                tickers, result = scenario_flow(scenario, n_constituents)

            st.subheader("AI-selected constituents")
            st.write(tickers)
            render_result(result)

    else:
        pdf_file = st.file_uploader("Upload index rules PDF", type=["pdf"])
        rules_url = st.text_input("Rules URL (optional)", placeholder="https://...")
        rules_notes = st.text_area("Additional rules text (optional)", height=120)

        if run_btn:
            if not pdf_file and not rules_url.strip() and not rules_notes.strip():
                st.warning("Provide at least one source of rules: PDF, URL, or text.")
                st.stop()

            with st.spinner("Parsing rules and running backtest..."):
                rules_text, tickers, result = rules_flow(pdf_file, rules_url, rules_notes)

            st.subheader("Parsed rules summary")
            st.code(rules_text[:6000] or "No parseable text found.")

            st.subheader("Selected constituents")
            st.write(tickers)
            render_result(result)


def render_result(result: BacktestResult):
    col1, col2 = st.columns([2, 1])

    with col1:
        st.line_chart(result.cumulative, height=300)

    with col2:
        st.dataframe(result.perf_table, use_container_width=True)

    st.subheader("Constituent Weights")
    st.dataframe(
        pd.DataFrame(
            {"Ticker": list(result.weights.keys()), "Weight": list(result.weights.values())}
        ),
        use_container_width=True,
    )

    st.subheader("Daily Returns (preview)")
    st.dataframe(result.basket_returns.to_frame("basket_return").tail(30), use_container_width=True)


if __name__ == "__main__":
    main()
