"""Tests for src/alphas.py: hand-computed values for the simple alphas, and
a no-look-ahead check for every alpha."""

import numpy as np
import pandas as pd
import pytest

from src.alphas import ALPHAS, alpha012, alpha033, alpha042, alpha054, alpha101


def bar(**fields):
    """One-day panel for stocks A and B: bar(open=[o_A, o_B], ...)."""
    idx = pd.DatetimeIndex(["2024-01-02"])
    fields = {"price_factor": [1, 1], "split_factor": [1, 1], **fields}   # no splits
    return {k: pd.DataFrame([v], index=idx, columns=["A", "B"], dtype=float) for k, v in fields.items()}


def test_alpha101():
    p = bar(open=[10, 10], high=[12, 11], low=[9, 8], close=[11.5, 8.5])
    out = alpha101(p).iloc[0]
    assert out["A"] == pytest.approx(1.5 / 3.001)    # ran up during the day: positive
    assert out["B"] == pytest.approx(-1.5 / 3.001)   # fell during the day: negative


def test_alpha054_close_location():
    # A closes at its high, B at its low; open == close removes the ^5 factor.
    p = bar(open=[12, 9], high=[12, 12], low=[9, 9], close=[12, 9])
    out = alpha054(p).iloc[0]
    assert out["A"] == pytest.approx(-1.0)   # close at high -> most negative
    assert out["B"] == pytest.approx(0.0)    # close at low -> zero


def test_alpha054_flat_bar_is_nan():
    p = bar(open=[10, 10], high=[10, 12], low=[10, 9], close=[10, 11])
    assert np.isnan(alpha054(p).iloc[0]["A"])


def test_alpha033_buys_intraday_losers():
    p = bar(open=[10, 10], close=[8, 12])
    out = alpha033(p).iloc[0]
    assert out["A"] > out["B"]   # A fell during the day, so it ranks higher
    assert out["A"] == 1.0 and out["B"] == 0.5


def test_alpha042():
    # vwap - close: A = -1, B = +1 -> ranks 0.5, 1.  vwap + close: A = 21, B = 19 -> ranks 1, 0.5
    p = bar(vwap=[10, 10], close=[11, 9])
    out = alpha042(p).iloc[0]
    assert out["A"] == pytest.approx(0.5) and out["B"] == pytest.approx(2.0)


def test_alpha012():
    idx = pd.date_range("2024-01-01", periods=3, freq="B")
    p = {"close": pd.DataFrame({"A": [10, 11, 10.5]}, index=idx, dtype=float),
         "volume": pd.DataFrame({"A": [100, 200, 150]}, index=idx, dtype=float),
         "price_factor": pd.DataFrame({"A": [1, 1, 1]}, index=idx, dtype=float)}
    out = alpha012(p)["A"].tolist()
    assert np.isnan(out[0])
    assert out[1] == pytest.approx(-1.0)   # volume up, price +1  -> bet against: -1
    assert out[2] == pytest.approx(-0.5)   # volume down, price -0.5 -> follow: -0.5


def random_panels(n_days=40, n_stocks=6, seed=0):
    """Random but valid OHLCV panels (low <= open, close <= high)."""
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2024-01-01", periods=n_days, freq="B")
    cols = [f"S{i}" for i in range(n_stocks)]
    close = pd.DataFrame(100 * np.exp(np.cumsum(rng.normal(0, 0.02, (n_days, n_stocks)), axis=0)), idx, cols)
    open_ = close.shift(1).fillna(close) * np.exp(rng.normal(0, 0.01, (n_days, n_stocks)))
    high = np.maximum(open_, close) * (1 + rng.uniform(0, 0.02, (n_days, n_stocks)))
    low = np.minimum(open_, close) * (1 - rng.uniform(0, 0.02, (n_days, n_stocks)))
    volume = pd.DataFrame(rng.uniform(1e6, 5e6, (n_days, n_stocks)), idx, cols)
    p = {"open": open_, "high": high, "low": low, "close": close, "volume": volume}
    p["vwap"] = (high + low + close) / 3
    p["price_factor"] = pd.DataFrame(1.0, idx, cols)
    p["split_factor"] = pd.DataFrame(1.0, idx, cols)
    return p


@pytest.mark.parametrize("num", ALPHAS)
def test_alpha_no_lookahead(num):
    """Change the last 2 days of every input; earlier alpha values must not change."""
    p = random_panels()
    future = {k: v.copy() for k, v in p.items()}
    for k in future:
        future[k].iloc[-2:] *= 3.0
    f = ALPHAS[num]
    pd.testing.assert_frame_equal(f(p).iloc[:-2], f(future).iloc[:-2])


@pytest.mark.parametrize("num", ALPHAS)
def test_future_split_does_not_change_past(num):
    """A 10-for-1 split of one stock on the LAST day must not change any earlier alpha value.

    This is how the split shows up in Yahoo data: the whole adjusted history
    before the split is divided by 10 (volume multiplied by 10), and our
    factors record that as-traded = adjusted * 10 before the split day.
    """
    p = random_panels()
    split = {k: v.copy() for k, v in p.items()}
    before = split["close"].index[:-1]
    for f in ["open", "high", "low", "close", "vwap"]:
        split[f].loc[before, "S0"] /= 10
    split["volume"].loc[before, "S0"] *= 10
    split["price_factor"].loc[before, "S0"] = 10.0
    split["split_factor"].loc[before, "S0"] = 10.0
    f = ALPHAS[num]
    pd.testing.assert_frame_equal(f(p).iloc[:-1], f(split).iloc[:-1], rtol=1e-9)
