"""Tests for src/evaluate.py."""

import numpy as np
import pandas as pd
import pytest

from src.evaluate import (forward_returns, ic_stats, newey_west_t, quintile_returns,
                          quintiles, rank_ic, turnover)

IDX = pd.date_range("2024-01-01", periods=5, freq="B")


def test_forward_return_alignment():
    """Day t's open-to-open return must be open[t+2] / open[t+1] - 1."""
    p = {"open": pd.DataFrame({"A": [10, 11, 12, 15, 18]}, IDX, dtype=float),
         "close": pd.DataFrame({"A": [10, 20, 10, 20, 10]}, IDX, dtype=float)}
    oo = forward_returns(p, 1, "open")["A"].tolist()
    assert oo[0] == pytest.approx(12 / 11 - 1)   # bought at open of day 1, sold at open of day 2
    assert oo[2] == pytest.approx(18 / 15 - 1)
    assert np.isnan(oo[3]) and np.isnan(oo[4])   # not known yet at the end of the sample
    cc = forward_returns(p, 1, "close")["A"].tolist()
    assert cc[0] == pytest.approx(1.0) and cc[1] == pytest.approx(-0.5)
    oo2 = forward_returns(p, 2, "open")["A"].tolist()
    assert oo2[0] == pytest.approx(15 / 11 - 1)


def make_panel(values):
    return pd.DataFrame(values, index=pd.date_range("2024-01-01", periods=len(values), freq="B"),
                        columns=[f"S{i}" for i in range(len(values[0]))], dtype=float)


def test_rank_ic_perfect_and_inverse():
    rng = np.random.default_rng(0)
    fwd = make_panel(rng.normal(size=(3, 30)))
    assert rank_ic(fwd, fwd).tolist() == pytest.approx([1, 1, 1])
    assert rank_ic(-fwd, fwd).tolist() == pytest.approx([-1, -1, -1])
    # Monotone transform does not change a rank IC
    assert rank_ic(np.exp(fwd), fwd).tolist() == pytest.approx([1, 1, 1])


def test_rank_ic_ignores_missing_pairs():
    rng = np.random.default_rng(1)
    fwd = make_panel(rng.normal(size=(1, 30)))
    sig = fwd.copy()
    sig.iloc[0, :5] = np.nan
    assert rank_ic(sig, fwd).iloc[0] == pytest.approx(1)


def test_newey_west_equals_plain_t_without_lags():
    x = pd.Series(np.random.default_rng(2).normal(0.1, 1, 500))
    plain = x.mean() / x.std(ddof=0) * np.sqrt(len(x))
    assert newey_west_t(x, lags=0) == pytest.approx(plain)


def test_newey_west_shrinks_t_for_overlapping_series():
    # A 5-day moving sum of noise is strongly autocorrelated, like overlapping ICs.
    rng = np.random.default_rng(3)
    x = pd.Series(rng.normal(0.05, 1, 3000)).rolling(5).sum().dropna()
    s = ic_stats(x, h=5)
    assert abs(s["t_stat_nw"]) < abs(s["t_stat"])


def test_quintiles_and_spread():
    sig = make_panel([list(range(10))])           # 10 stocks, signal 0..9
    fwd = make_panel([[0.01 * i for i in range(10)]])
    assert quintiles(sig).iloc[0].tolist() == [1, 1, 2, 2, 3, 3, 4, 4, 5, 5]
    q_mean, spread = quintile_returns(sig, fwd)
    assert q_mean[1] == pytest.approx(0.005) and q_mean[5] == pytest.approx(0.085)
    assert spread.iloc[0] == pytest.approx(0.08)


def test_turnover():
    # Day 1 top quintile {S8, S9}; day 2 {S7, S9}: half changed. Day 3 same as day 2.
    sig = make_panel([list(range(10)),
                      [0, 1, 2, 3, 4, 5, 6, 9, 7, 8],
                      [0, 1, 2, 3, 4, 5, 6, 9, 7, 8]])
    assert turnover(sig, 5) == pytest.approx((0.5 + 0.0) / 2)
