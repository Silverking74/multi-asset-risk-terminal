import streamlit as st

st.set_page_config(
    page_title="quant-risk-engine",
    page_icon="📉",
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

    run_analysis = st.button("Run Risk Analysis", type="primary")

# --- Active Configuration Summary ---
st.markdown(f"**Active Universe:** `{', '.join(tickers) if tickers else 'None'}` | **Window:** `{lookback_days}d` | **VaR:** `{int(var_confidence * 100)}%`")

st.divider()

# --- KPI Strip Placeholders ---
st.subheader("Key Risk & Return Metrics")
kpi_cols = st.columns(4)
kpi_metrics = [
    ("Annualized Return", "—", "Awaiting data"),
    ("Annualized Volatility", "—", "Awaiting data"),
    ("Sharpe Ratio", "—", "Awaiting data"),
    ("Max Drawdown", "—", "Awaiting data"),
]

for col, (label, value, delta) in zip(kpi_cols, kpi_metrics):
    with col:
        st.metric(label=label, value=value, delta=delta)

st.divider()

# --- Chart Section Placeholders ---
st.subheader("Portfolio & Risk Diagnostics")
chart_left, chart_right = st.columns(2)

with chart_left:
    st.markdown("#### Cumulative Equity & Benchmark")
    st.info("Placeholder: Cumulative return curve will render here once data loading is wired up.")

with chart_right:
    st.markdown("#### Underwater Drawdown")
    st.info("Placeholder: Peak-to-trough drawdown chart will render here.")

st.markdown("#### Cross-Asset Correlation Matrix")
st.info("Placeholder: Rolling or sample correlation heatmap will render here.")

if run_analysis:
    st.toast("Controls captured — ready to connect data_loader.py and risk_metrics.py!")
