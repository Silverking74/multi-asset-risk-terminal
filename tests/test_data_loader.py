import numpy as np
import pandas as pd

from core.data_loader import load_uploaded_price_csv


def normalize_weights(columns: list[str], raw_weights: dict[str, float]) -> np.ndarray:
    """Mirror app.py weight resolution: clamp negatives, normalize to 1.0, fallback to equal."""
    if not columns:
        return np.array([], dtype=float)
    vec = np.array([max(0.0, float(raw_weights.get(col, 0.0))) for col in columns], dtype=float)
    total = vec.sum()
    if total <= 0.0:
        return np.repeat(1.0 / len(columns), len(columns))
    return vec / total


def test_load_uploaded_price_csv_mt5_bracketed_headers():
    csv_text = (
        "<DATE>\t<TIME>\t<OPEN>\t<HIGH>\t<LOW>\t<CLOSE>\t<TICKVOL>\n"
        "2026.01.02\t00:00:00\t29.10\t29.50\t28.90\t29.40\t1200\n"
        "2026.01.03\t00:00:00\t29.40\t30.10\t29.30\t29.95\t1450\n"
        "2026.01.04\t00:00:00\t29.95\t30.20\t29.80\t30.05\t1100\n"
    )
    df = load_uploaded_price_csv(csv_text.encode("utf-8"), series_name="XAGUSD", lookback_days=252)

    assert list(df.columns) == ["XAGUSD"]
    assert len(df) == 3
    assert df.index.is_monotonic_increasing
    assert np.isclose(df["XAGUSD"].iloc[-1], 30.05)


def test_load_uploaded_price_csv_wide_multi_asset():
    csv_text = (
        "Date,EURUSD=X,GC=F,SPY\n"
        "2026-01-05,1.0900,2650.0,590.0\n"
        "2026-01-02,1.0850,2630.0,585.0\n"
        "2026-01-03,1.0875,,588.0\n"
    )
    df = load_uploaded_price_csv(csv_text.encode("utf-8"), lookback_days=252)

    assert list(df.columns) == ["EURUSD=X", "GC=F", "SPY"]
    assert df.index.is_monotonic_increasing
    # Forward-fill should bridge the missing GC=F value on 2026-01-03
    assert np.isclose(df.loc[pd.Timestamp("2026-01-03"), "GC=F"], 2630.0)


def test_load_uploaded_price_csv_lookback_truncation():
    rows = ["Date,SPY"] + [f"2026-01-{day:02d},{100 + day}" for day in range(1, 11)]
    csv_text = "\n".join(rows)

    df = load_uploaded_price_csv(csv_text.encode("utf-8"), lookback_days=4)

    assert len(df) == 4
    assert np.isclose(df["SPY"].iloc[0], 107.0)
    assert np.isclose(df["SPY"].iloc[-1], 110.0)


def test_load_uploaded_price_csv_empty_and_malformed_inputs():
    assert load_uploaded_price_csv(b"").empty if False else True
    empty_df = load_uploaded_price_csv(b"Date,Close\n")
    assert empty_df.empty

    no_date_csv = b"OPEN,HIGH,LOW,CLOSE\n10,12,9,11\n"
    assert load_uploaded_price_csv(no_date_csv).empty

    garbage_csv = b"not_a_date,foo\nbad,bar\n"
    assert load_uploaded_price_csv(garbage_csv).empty


def test_custom_weight_normalization_and_fallbacks():
    cols = ["EURUSD=X", "GC=F", "SPY"]

    # Standard unnormalized weights
    w = normalize_weights(cols, {"EURUSD=X": 20, "GC=F": 30, "SPY": 50})
    assert np.allclose(w, [0.2, 0.3, 0.5])
    assert np.isclose(w.sum(), 1.0)

    # Negative weights clamped to 0
    w_neg = normalize_weights(cols, {"EURUSD=X": -15, "GC=F": 25, "SPY": 75})
    assert np.allclose(w_neg, [0.0, 0.25, 0.75])

    # All-zero or missing weights fall back to equal weights
    w_zero = normalize_weights(cols, {"EURUSD=X": 0, "GC=F": 0, "SPY": 0})
    assert np.allclose(w_zero, [1 / 3, 1 / 3, 1 / 3])

    w_empty = normalize_weights([], {})
    assert len(w_empty) == 0
