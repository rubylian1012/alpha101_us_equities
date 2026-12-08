"""Tests for src/backtest.py on tiny hand-checkable portfolios."""

import numpy as np
import pandas as pd
import pytest

from src.backtest import equal_weights, max_drawdown, quintile_weights, run_portfolio

IDX = pd.date_range("2024-01-01", periods=3, freq="B")


def frame(rows, cols=("A", "B")):
    return pd.DataFrame(rows, index=IDX[: len(rows)], columns=list(cols), dtype=float)


def test_first_day_turnover_is_initial_purchase():
    w = frame([[0.5, 0.5]])
    r = frame([[0.0, 0.0]])
    res = run_portfolio(w, r, cost_bps=10)
    assert res["turnover"].iloc[0] == pytest.approx(1.0)        # buy $1 of stock
    assert res["cost"].iloc[0] == pytest.approx(0.001)          # 10 bps of $1


def test_drift_creates_small_rebalancing_trade():
    # Hold 50/50. A rises 10%, B flat -> weights drift to 0.55/0.45 of a 1.05
    # portfolio, i.e. 0.5238/0.4762. Going back to 50/50 trades 2 * 0.0238.
    w = frame([[0.5, 0.5], [0.5, 0.5]])
    r = frame([[0.10, 0.0], [0.0, 0.0]])
    res = run_portfolio(w, r, cost_bps=0)
    assert res["gross"].iloc[0] == pytest.approx(0.05)
    assert res["turnover"].iloc[1] == pytest.approx(2 * (0.55 / 1.05 - 0.5))


def test_full_switch_turnover_is_two():
    w = frame([[1.0, 0.0], [0.0, 1.0]])
    r = frame([[0.0, 0.0], [0.0, 0.0]])
    res = run_portfolio(w, r, cost_bps=5)
    assert res["turnover"].iloc[1] == pytest.approx(2.0)        # sell $1 A, buy $1 B
    assert res["net"].iloc[1] == pytest.approx(-2.0 * 5 / 1e4)


def test_missing_return_counts_as_zero():
    w = frame([[0.5, 0.5]])
    r = frame([[0.02, np.nan]])
    assert run_portfolio(w, r, 0)["gross"].iloc[0] == pytest.approx(0.01)


def test_long_short_weights_are_dollar_neutral():
    sig = pd.DataFrame([list(range(10))], columns=[f"S{i}" for i in range(10)], dtype=float)
    w = quintile_weights(sig, long_short=True).iloc[0]
    assert w.sum() == pytest.approx(0)
    assert w[w > 0].sum() == pytest.approx(1) and w[w < 0].sum() == pytest.approx(-1)
    assert list(w[w > 0].index) == ["S8", "S9"] and list(w[w < 0].index) == ["S0", "S1"]


def test_equal_weights_handles_empty_rows():
    m = frame([[False, False], [True, False]]).astype(bool)
    assert equal_weights(m).values.tolist() == [[0, 0], [1, 0]]


def test_max_drawdown():
    # Equity 1.0 -> 1.2 -> 0.9 -> 1.0: worst fall is 0.9 / 1.2 - 1 = -25%
    daily = pd.Series([0.2, 0.9 / 1.2 - 1, 1.0 / 0.9 - 1])
    assert max_drawdown(daily) == pytest.approx(-0.25)
