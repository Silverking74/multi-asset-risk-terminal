from __future__ import annotations

from io import BytesIO
import numpy as np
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

    calendar_days = max(int(lookback_days * 1.6) + 15, 90)
    raw = yf.download(
        tickers=cleaned if len(cleaned) > 1 else cleaned[0],
        period=f"{calendar_days}d",
        auto_adjust=True,
        progress=False,
    )
    if raw is None or raw.empty:
        return pd.DataFrame()

    if isinstance(raw.columns, pd.MultiIndex):
        level_zero = raw.columns.get_level_values(0)
        key = "Close" if "Close" in level_zero else level_zero[0]
        prices = raw.xs(key, axis=1, level=0).copy()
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


def load_uploaded_price_csv(
    file_bytes: bytes,
    series_name: str = "UPLOADED",
    lookback_days: int = 252,
) -> pd.DataFrame:
    """Parse a wide price CSV or MT5 export into a datetime-indexed price DataFrame."""
    if not file_bytes or not file_bytes.strip():
        return pd.DataFrame()

    try:
        df = pd.read_csv(BytesIO(file_bytes), sep=None, engine="python")
    except Exception:
        return pd.DataFrame()

    if df.empty:
        return pd.DataFrame()

    raw_columns = [str(c).strip() for c in df.columns]
    normalized_columns = [c.strip("<>").upper() for c in raw_columns]
    df.columns = normalized_columns

    date_col = next(
        (c for c in ("DATE", "DATETIME", "TIME", "TIMESTAMP") if c in df.columns),
        None,
    )
    if date_col is None:
        return pd.DataFrame()

    if "DATE" in df.columns and "TIME" in df.columns and date_col == "DATE":
        dt_index = pd.to_datetime(
            df["DATE"].astype(str).str.strip() + " " + df["TIME"].astype(str).str.strip(),
            errors="coerce",
        )
    else:
        dt_index = pd.to_datetime(df[date_col], errors="coerce")

    df = df.assign(_dt=dt_index).dropna(subset=["_dt"]).set_index("_dt").sort_index()
    if df.empty:
        return pd.DataFrame()

    close_col = next((c for c in ("CLOSE", "ADJ CLOSE", "PRICE") if c in df.columns), None)
    label = (series_name or "UPLOADED").strip().upper() or "UPLOADED"

    if close_col is not None:
        prices = (
            df[[close_col]]
            .apply(pd.to_numeric, errors="coerce")
            .rename(columns={close_col: label})
        )
    else:
        ignored = {"DATE", "TIME", "DATETIME", "TIMESTAMP", "TICKVOL", "VOL", "SPREAD"}
        asset_cols = [
            (orig, norm)
            for orig, norm in zip(raw_columns, normalized_columns)
            if norm not in ignored
        ]
        if not asset_cols:
            return pd.DataFrame()

        prices = df[[norm for _, norm in asset_cols]].apply(pd.to_numeric, errors="coerce")
        prices.columns = [orig for orig, _ in asset_cols]

    prices = prices.dropna(how="all").ffill().dropna(how="all")
    if prices.empty:
        return pd.DataFrame()

    if lookback_days > 0 and len(prices) > lookback_days:
        prices = prices.tail(lookback_days)

    return prices


def normalize_weights(columns: list[str], raw_weights: dict[str, float]) -> np.ndarray:
    """Clamp negative weights to zero, normalize to sum to 1.0, or fall back to equal weights."""
    if not columns:
        return np.array([], dtype=float)

    weights = np.array(
        [max(0.0, float(raw_weights.get(col, 0.0))) for col in columns],
        dtype=float,
    )
    total = weights.sum()
    if total <= 0.0:
        return np.repeat(1.0 / len(columns), len(columns))

    return weights / total
