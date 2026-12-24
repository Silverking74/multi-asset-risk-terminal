import numpy as np
import pandas as pd
import pytest

from core.risk_metrics import (
    annualized_return,
    annualized_volatility,
    compute_log_returns,
    historical_var,
    max_drawdown,
    parametric_var,
    sharpe_ratio,
)


def test_compute_log_returns_matches_manual_log():
    prices = pd.DataFrame({"A": [100.0, 110.0, 105.0]})
    rets = compute_log_returns(prices)

    assert len(rets) == 2
    assert np.isclose(rets["A"].iloc[0], np.log(1.10))
    assert np.isclose(rets["A"].iloc[1], np.log(105.0 / 110.0))


def test_flat_series_has_zero_vol_and_drawdown():
    returns = pd.Series([0.0] * 100)

    assert annualized_return(returns) == 0.0
    assert annualized_volatility(returns) == 0.0
    assert sharpe_ratio(returns) == 0.0

    mdd, dd_series = max_drawdown(returns)
    assert mdd == 0.0
    assert (dd_series == 0.0).all()


def test_max_drawdown_known_peak_to_trough():
    # +20% then -25% => peak 1.2, trough 0.9 => -25% drawdown from peak
    returns = pd.Series([np.log(1.2), np.log(0.75)])
    mdd, dd_series = max_drawdown(returns)

    assert np.isclose(mdd, -0.25)
    assert len(dd_series) == 2


def test_var_increases_with_confidence_and_handles_empty():
    rng = np.random.default_rng(42)
    returns = pd.Series(rng.normal(0.0005, 0.015, size=500))

    var_95 = historical_var(returns, confidence=0.95)
    var_99 = historical_var(returns, confidence=0.99)
    p_var_95 = parametric_var(returns, confidence=0.95)

    assert 0.0 <= var_95 <= var_99
    assert p_var_95 > 0.0

    empty = pd.Series(dtype=float)
    assert historical_var(empty) == 0.0
    assert parametric_var(empty) == 0.0
