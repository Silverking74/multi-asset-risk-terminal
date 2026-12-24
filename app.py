import numpy as np
import pandas as pd
import streamlit as st

from core.data_loader import fetch_price_data, load_uploaded_price_csv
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

    data_source = st.radio(
        "Data Source",
        options=["Yahoo Finance (yfinance)", "CSV / MT5 Upload"],
        index=0,
    )

    tickers: list[str] = []
    uploaded_file = None
    upload_label = "MT5_ASSET"

    if data_source == "Yahoo Finance (yfinance)":
        tickers_raw = st.text_input(
            "Tickers (comma-separated)",
            value="EURUSD=X, GC=F, SI=F, SPY",
            help="Enter Yahoo Finance tickers separated by commas",
        )
        tickers = [t.strip().upper() for t in tickers_raw.split(",") if t.strip()]
    else:
        uploaded_file = st.file_uploader(
            "Upload CSV or MT5 export",
            type=["csv", "txt"],
            help="Supports wide price CSVs or MT5 OHLC/Close exports",
        )
        upload_label = st.text_input("Asset Label", value="XAGUSD").strip().upper() or "MT5_ASSET"

    weighting_mode = st.radio(
        "Weighting Mode",
        options=["Equal Weight", "Custom Weights"],
        index=0,
    )

    raw_weights: dict[str, float] = {}
    weight_targets = tickers if data_source == "Yahoo Finance (yfinance)" else [upload_label]
    if weighting_mode == "Custom Weights" and weight_targets:
        st.caption("Enter relative weights (auto-normalized to 100%)")
        default_w = round(100.0 / len(weight_targets), 2)
        for target in weight_targets:
            raw_weights[target] = st.number_input(
                f"{target} weight",
                min_value=0.0,
                max_value=100.0,
                value=default_w,
                step=5.0,
                key=f"weight_{target}",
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


@st.cache_data(ttl=900, show_spinner="Fetching market prices...")
def load_prices_cached(symbol_tuple: tuple[str, ...], days: int) -> pd.DataFrame:
    return fetch_price_data(list(symbol_tuple), lookback_days=days)


# --- Load Price Data ---
if data_source == "CSV / MT5 Upload":
    if uploaded_file is None:
        st.info("Upload a CSV or MT5 export in the sidebar to run risk analysis.")
        st.stop()
    prices = load_uploaded_price_csv(
        uploaded_file.getvalue(),
        series_name=upload_label,
        lookback_days=lookback_days,
    )
else:
    if not tickers:
        st.warning("Enter at least one valid ticker in the sidebar to run risk analysis.")
        st.stop()
    prices = load_prices_cached(tuple(tickers), lookback_days)

if prices.empty:
    st.error("No price data returned. Check your ticker symbols, uploaded file format, or lookback window.")
    st.stop()

asset_returns = compute_log_returns(prices).dropna(how="any")

if asset_returns.empty:
    st.error("Not enough overlapping return observations to compute risk metrics.")
    st.stop()

# --- Resolve Portfolio Weights ---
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
    f"**Source:** `{data_source}` | "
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
    st.info("Add two or more assets (or upload a multi-asset CSV) to inspect cross-asset correlation.")

if run_analysis:
    st.toast("Risk metrics recalculated with latest data.")
