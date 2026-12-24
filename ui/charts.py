from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go


def build_equity_chart(port_returns: pd.Series) -> go.Figure:
    """Build an interactive cumulative equity curve indexed to 100."""
    equity = 100.0 * np.exp(port_returns.cumsum())

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=equity.index,
            y=equity.values,
            mode="lines",
            name="Portfolio (Base = 100)",
            line=dict(color="#38bdf8", width=2.2),
            hovertemplate="Date: %{x|%Y-%m-%d}<br>Index: %{y:.2f}<extra></extra>",
        )
    )

    fig.update_layout(
        template="plotly_dark",
        height=320,
        margin=dict(l=10, r=10, t=25, b=10),
        yaxis_title="Index Level",
        xaxis_title="Date",
        hovermode="x unified",
    )
    return fig


def build_drawdown_chart(dd_series: pd.Series) -> go.Figure:
    """Build an underwater drawdown chart in percentage terms."""
    dd_pct = dd_series * 100.0

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=dd_pct.index,
            y=dd_pct.values,
            mode="lines",
            name="Drawdown (%)",
            line=dict(color="#f43f5e", width=1.8),
            fill="tozeroy",
            fillcolor="rgba(244, 63, 94, 0.22)",
            hovertemplate="Date: %{x|%Y-%m-%d}<br>Drawdown: %{y:.2f}%<extra></extra>",
        )
    )

    fig.update_layout(
        template="plotly_dark",
        height=320,
        margin=dict(l=10, r=10, t=25, b=10),
        yaxis_title="Drawdown (%)",
        xaxis_title="Date",
        hovermode="x unified",
    )
    return fig


def build_correlation_heatmap(returns_df: pd.DataFrame) -> go.Figure:
    """Build a cross-asset return correlation heatmap."""
    corr = returns_df.corr()

    fig = go.Figure(
        data=go.Heatmap(
            z=corr.values,
            x=list(corr.columns),
            y=list(corr.index),
            colorscale="RdBu",
            zmid=0,
            zmin=-1,
            zmax=1,
            text=np.round(corr.values, 2),
            texttemplate="%{text}",
            hovertemplate="Pair: %{y} vs %{x}<br>Correlation: %{z:.3f}<extra></extra>",
        )
    )

    fig.update_layout(
        template="plotly_dark",
        height=360,
        margin=dict(l=10, r=10, t=25, b=10),
    )
    return fig
