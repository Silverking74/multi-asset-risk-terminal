# quant-risk-engine (`multi-asset-risk-terminal`)

Multi-asset portfolio risk, drawdown, and Value-at-Risk (VaR) analytics dashboard built with **Python**, **Streamlit**, **Plotly**, and **GitHub Actions CI**.

- **Live App:** https://multi-asset-risk-terminal-jcmxdzhvpaynth2u9vjuaz.streamlit.app
- **Repository:** `Silverking74/multi-asset-risk-terminal`

## Features

- **Data Sources:** Live market data via `yfinance` (equities, FX, futures, commodities) and uploaded CSV / MetaTrader 5 (MT5) exports.
- **Weighting Modes:** Equal weighting or custom portfolio weights with automatic non-negative clamping and normalization.
- **Risk & Return Metrics:** Annualized return, annualized volatility, Sharpe ratio, maximum drawdown, and historical/parametric VaR across configurable lookback windows and confidence levels.
- **Interactive Visuals:** Plotly charts for cumulative performance, drawdowns, and return distributions.
- **CI Pipeline:** Automated unit tests via `pytest` on pushes and pull requests to `main`.

## Project Structure

```text
multi-asset-risk-terminal/
├── app.py                      # Streamlit dashboard entry point
├── core/
│   ├── data_loader.py          # yfinance fetching, CSV/MT5 parsing, weight normalization
│   └── risk_metrics.py         # Return, volatility, Sharpe, drawdown, and VaR math
├── ui/
│   └── charts.py               # Plotly chart builders
├── tests/
│   ├── test_data_loader.py     # CSV/MT5 upload and weight normalization tests
│   └── test_risk_metrics.py    # Risk metric unit tests
└── .github/
    └── workflows/
        └── ci.yml              # GitHub Actions pytest workflow
