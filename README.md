# Index Ideation Tool + Backtester

A small Streamlit app that supports two workflows:

1. **Scenario bot**: Enter a market narrative, and the app selects an equal-weight stock basket likely to benefit.
2. **Rules-based mode**: Upload index rules via PDF, URL text, or plain notes; the app infers basket size and runs a 2-year equal-weight backtest.

All historical data is pulled from **yfinance**.

## Run locally

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

## Notes

- The "AI" selector is implemented as a transparent keyword-to-theme engine with curated stock universes.
- Backtest assumptions:
  - 2-year lookback
  - Equal-weight portfolio
  - Daily revaluation
  - No transaction costs / slippage
