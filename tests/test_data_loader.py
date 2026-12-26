from io import BytesIO
import numpy as np
import pandas as pd


def _parse_price_csv(file_bytes: bytes, series_name: str = "UPLOADED") -> pd.DataFrame:
    if not file_bytes or not file_bytes.strip():
        return pd.DataFrame()
    try:
        df = pd.read_csv(BytesIO(file_bytes), sep=None, engine="python")
    except Exception:
        return pd.DataFrame()
    if df.empty:
        return pd.DataFrame()

    raw_cols = [str(c).strip() for c in df.columns]
    norm_cols = [c.strip("<>").upper() for c in raw_cols]
    df.columns = norm_cols

    date_col = next((c for c in ("DATE", "DATETIME", "TIME", "TIMESTAMP") if c in df.columns), None)
    if date_col is None:
        return pd.DataFrame()

    if "DATE" in df.columns and "TIME" in df.columns and date_col == "DATE":
        dt = pd.to_datetime(
            df["DATE"].astype(str).str.strip() + " " + df["TIME"].astype(str).str.strip(),
            errors="coerce",
        )
    else:
        dt = pd.to_datetime(df[date_col], errors="coerce")

    df = df.assign(_dt=dt).dropna(subset=["_dt"]).set_index("_dt").sort_index()
    if df.empty:
        return pd.DataFrame()

    close_col = next((c for c in ("CLOSE", "ADJ CLOSE", "PRICE") if c in df.columns), None)
    if close_col is not None:
        out = df[[close_col]].apply(pd.to_numeric, errors="coerce").rename(columns={close_col: series_name})
    else:
        ignored = {"DATE", "TIME", "DATETIME", "TIMESTAMP", "TICKVOL", "VOL", "SPREAD"}
        cols = [(o, n) for o, n in zip(raw_cols, norm_cols) if n not in ignored]
        if not cols:
            return pd.DataFrame()
        out = df[[n for _, n in cols]].apply(pd.to_numeric, errors="coerce")
        out.columns = [o for o, _ in cols]

    return out.dropna(how="all").ffill().dropna(how="all")


def test_mt5_bracketed_headers():
    raw = (
        "<DATE>\t<TIME>\t<OPEN>\t<HIGH>\t<LOW>\t<CLOSE>\t<TICKVOL>\n"
        "2026.01.02\t00:00:00\t29.10\t29.50\t28.90\t29.40\t1200\n"
        "2026.01.03\t00:00:00\t29.40\t30.10\t29.30\t29.95\t1450\n"
    ).encode("utf-8")

    df = _parse_price_csv(raw, series_name="XAGUSD")
    assert list(df.columns) == ["XAGUSD"]
    assert np.isclose(df["XAGUSD"].iloc[-1], 29.95)


def test_wide_csv_and_empty_inputs():
    raw = (
        "Date,EURUSD=X,GC=F\n"
        "2026-01-03,1.0875,\n"
        "2026-01-02,1.0850,2630.0\n"
    ).encode("utf-8")

    df = _parse_price_csv(raw)
    assert df.index.is_monotonic_increasing
    assert np.isclose(df.loc[pd.Timestamp("2026-01-03"), "GC=F"], 2630.0)

    assert _parse_price_csv(b"").empty
    assert _parse_price_csv(b"OPEN,HIGH,LOW\n1,2,3\n").empty


def test_weight_normalization_math():
    raw = np.array([max(0.0, x) for x in (-10.0, 25.0, 75.0)])
    weights = raw / raw.sum()
    assert np.allclose(weights, [0.0, 0.25, 0.75])
    assert np.isclose(weights.sum(), 1.0)
