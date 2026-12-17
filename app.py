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

# --- Active Configuration Summary ---
st.markdown(
    f"**Active Universe:** `{', '.join(tickers) if tickers else 'None'}` | "
    f"**Window:** `{lookback_days}d` | "
    f"**VaR ({var_method}):** `{int(var_confidence * 100)}%`"
)

st.divider()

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

# Equal-weight portfolio across available assets
weights = np.repeat(1.0 / asset_returns.shape[1], asset_returns.shape[1])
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
st.subheader("Key Risk & Return Metrics (Equal-Weighted Portfolio)")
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

# --- Charts ---
st.subheader("Portfolio & Risk Diagnostics")
chart_left, chart_right = st.columns(2)

equity_curve = pd.DataFrame(
    {
        "Portfolio (Indexed = 100)": 100.0 * np.exp(port_returns.cumsum()),
    }
)

with chart_left:
    st.markdown("#### Cumulative Equity Curve")
    st.line_chart(equity_curve, height=300)

with chart_right:
    st.markdown("#### Underwater Drawdown (%)")
    st.line_chart((dd_series * 100.0).to_frame(name="Drawdown (%)"), height=300)

st.markdown("#### Asset Return Correlation Matrix")
if asset_returns.shape[1] > 1:
    st.dataframe(asset_returns.corr().round(3), use_container_width=True)
else:
    st.info("Add two or more assets to inspect cross-asset correlation.")

if run_analysis:
    st.toast("Risk metrics recalculated with latest data.")
