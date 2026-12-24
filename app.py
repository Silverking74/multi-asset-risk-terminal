import numpy as np
import pandas as pd
import streamlit as st

from core.data_loader import fetch_price_data
from core.risk_metrics import (
    annualized_return,
    annualized_volatility,
    compute_log_returns,
    historical_var,
    max_drawdown,
    parametric_var,
    sharpe_ratio,
)
from ui.charts import (
    build_correlation_heatmap,
    build_drawdown_chart,
    build_equity_chart,
)

st.set_page_config(
    page_title="quant-risk-engine",
    page_icon=":chart_with_downwards_trend:",
    layout="wide",
)

st.title("quant-risk-engine")
st.caption("Multi-asset portfolio risk, drawdown, and VaR analytics dashboard")

# --- Sidebar Controls ---
with st.sidebar:
    st.header("Portfolio Controls")

    tickers_raw = st.text_input(
        "Tickers (comma-separated)",
        value="EURUSD=X, GC=F, SI=F, SPY",
        help="Enter Yahoo Finance tickers separated by commas",
    )
    tickers = [t.strip().upper() for t in tickers_raw.split(",") if t.strip()]

    weighting_mode = st.radio(
        "Weighting Mode",
        options=["Equal Weight", "Custom Weights"],
        index=0,
    )

    raw_weights: dict[str, float] = {}
    if weighting_mode == "Custom Weights" and tickers:
        st.caption("Enter relative weights (auto-normalized to 100%)")
        default_w = round(100.0 / len(tickers), 2)
        for ticker in tickers:
            raw_weights[ticker] = st.number_input(
                f"{ticker} weight",
                min_value=0.0,
                max_value=100.0,
                value=default_w,
                step=5.0,
                key=f"weight_{ticker}",
            )

    lookback_days = st.slider(
        "Lookback Period (Trading Days)",
        min_value=30,
        max_value=1260,
        value=252,
        step=21,
    )

    var_confidence = st.selectbox(
        "VaR Confidence Level",
        options=[0.95, 0.99],
        format_func=lambda x: f"{int(x * 100)}%",
    )

    var_method = st.radio(
        "VaR Methodology",
        options=["Historical", "Parametric (Normal)"],
        index=0,
    )

    run_analysis = st.button("Run Risk Analysis", type="primary")

if not tickers:
    st.warning("Enter at least one valid ticker in the sidebar to run risk analysis.")
    st.stop()


@st.cache_data(ttl=900, show_spinner="Fetching market prices...")
def load_prices_cached(symbol_tuple: tuple[str, ...], days: int) -> pd.DataFrame:
    return fetch_price_data(list(symbol_tuple), lookback_days=days)


prices = load_prices_cached(tuple(tickers), lookback_days)

if prices.empty:
    st.error("No price data returned. Check your ticker symbols or try a different lookback window.")
    st.stop()

asset_returns = compute_log_returns(prices).dropna(how="any")

if asset_returns.empty:
    st.error("Not enough overlapping return observations to compute risk metrics.")
    st.stop()

# Resolve portfolio weights aligned to available columns
cols = list(asset_returns.columns)
if weighting_mode == "Custom Weights":
    vec = np.array([max(0.0, float(raw_weights.get(c, 0.0))) for c in cols], dtype=float)
    total = vec.sum()
    if total <= 0.0:
        st.warning("Custom weights sum to 0 — falling back to equal weights.")
        weights = np.repeat(1.0 / len(cols), len(cols))
    else:
        weights = vec / total
else:
    weights = np.repeat(1.0 / len(cols), len(cols))

weights_summary = ", ".join(f"{c}: {w * 100:.1f}%" for c, w in zip(cols, weights))

st.markdown(
    f"**Active Universe:** `{', '.join(cols)}` | "
    f"**Weights:** `{weights_summary}` | "
    f"**Window:** `{lookback_days}d` | "
    f"**VaR ({var_method}):** `{int(var_confidence * 100)}%`"
)

st.divider()

port_returns = pd.Series(asset_returns.values @ weights, index=asset_returns.index, name="Portfolio")

ann_ret = annualized_return(port_returns)
ann_vol = annualized_volatility(port_returns)
sr = sharpe_ratio(port_returns)
mdd, dd_series = max_drawdown(port_returns)

if var_method == "Historical":
    daily_var = historical_var(port_returns, confidence=var_confidence)
else:
    daily_var = parametric_var(port_returns, confidence=var_confidence)

# --- KPI Strip ---
st.subheader(f"Key Risk & Return Metrics ({weighting_mode})")
kpi_cols = st.columns(5)
kpi_cards = [
    ("Annualized Return", f"{ann_ret * 100:.2f}%", None),
    ("Annualized Volatility", f"{ann_vol * 100:.2f}%", None),
    ("Sharpe Ratio", f"{sr:.2f}", None),
    ("Max Drawdown", f"{mdd * 100:.2f}%", None),
    (f"Daily VaR ({int(var_confidence * 100)}%)", f"{daily_var * 100:.2f}%", var_method),
]

for col, (label, value, delta) in zip(kpi_cols, kpi_cards):
    with col:
        st.metric(label=label, value=value, delta=delta)

st.divider()

# --- Interactive Plotly Charts ---
st.subheader("Portfolio & Risk Diagnostics")
chart_left, chart_right = st.columns(2)

with chart_left:
    st.markdown("#### Cumulative Equity Curve")
    st.plotly_chart(build_equity_chart(port_returns), use_container_width=True)

with chart_right:
    st.markdown("#### Underwater Drawdown (%)")
    st.plotly_chart(build_drawdown_chart(dd_series), use_container_width=True)

st.markdown("#### Asset Return Correlation Matrix")
if asset_returns.shape[1] > 1:
    st.plotly_chart(build_correlation_heatmap(asset_returns), use_container_width=True)
else:
    st.info("Add two or more assets to inspect cross-asset correlation.")

if run_analysis:
    st.toast("Risk metrics recalculated with latest data.")
