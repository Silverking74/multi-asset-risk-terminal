from __future__ import annotations

import pandas as pd
import yfinance as yf


def fetch_price_data(
    tickers: list[str],
    lookback_days: int = 252,
) -> pd.DataFrame:
    """Fetch recent closing prices for one or more tickers using yfinance."""
    cleaned = [t.strip().upper() for t in tickers if t.strip()]
    if not cleaned:
        return pd.DataFrame()

    # Fetch a slightly wider calendar buffer so we retain enough trading rows
    calendar_days = max(int(lookback_days * 1.6) + 15, 90)
    period_str = f"{calendar_days}d"

    raw = yf.download(
        tickers=cleaned if len(cleaned) > 1 else cleaned[0],
        period=period_str,
        auto_adjust=True,
        progress=False,
    )

    if raw is None or raw.empty:
        return pd.DataFrame()

    if isinstance(raw.columns, pd.MultiIndex):
        if "Close" in raw.columns.get_level_values(0):
            prices = raw["Close"].copy()
        else:
            prices = raw.xs(raw.columns.get_level_values(0)[0], axis=1, level=0).copy()
    else:
        col_name = "Close" if "Close" in raw.columns else raw.columns[0]
        prices = raw[[col_name]].rename(columns={col_name: cleaned[0]})

    if isinstance(prices, pd.Series):
        prices = prices.to_frame(name=cleaned[0])

    prices.index = pd.to_datetime(prices.index)
    prices = prices.sort_index().dropna(how="all").ffill().dropna(how="all")

    if len(prices) > lookback_days:
        prices = prices.tail(lookback_days)

    return prices
