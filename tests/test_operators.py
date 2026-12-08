"""Unit tests for src/operators.py on tiny DataFrames whose answers we can work out by hand.

Run with:  python -m pytest -q
"""

import numpy as np
import pandas as pd
import pytest

from src import operators as op

DATES = pd.date_range("2024-01-01", periods=5, freq="B")


def df(**cols):
    return pd.DataFrame(cols, index=DATES[: len(next(iter(cols.values())))], dtype=float)


# A: steadily rising, B: falling, C: has a missing day
X = df(A=[1, 2, 3, 4, 5], B=[5, 4, 3, 2, 1], C=[2, np.nan, 6, 8, 10])


def col(frame, name):
    return frame[name].tolist()


def same(a, b):
    """List equality that treats NaN == NaN."""
    np.testing.assert_allclose(np.array(a, dtype=float), np.array(b, dtype=float), equal_nan=True)


# ---------------------------------------------------------------- elementwise

def test_abs_sign():
    x = df(A=[-2, 0, 3])
    same(col(op.abs_(x), "A"), [2, 0, 3])
    same(col(op.sign(x), "A"), [-1, 0, 1])


def test_log_nonpositive_is_nan():
    x = df(A=[np.e, 1, 0, -1])
    same(col(op.log(x), "A"), [1, 0, np.nan, np.nan])


def test_signedpower_keeps_sign():
    x = df(A=[-4, 0, 9])
    same(col(op.signedpower(x, 0.5), "A"), [-2, 0, 3])
    same(col(op.signedpower(x, 2), "A"), [-16, 0, 81])


# ---------------------------------------------------------------- cross-sectional

def test_rank_percentile_per_day():
    # Day 1: A=1, B=5, C=2 -> ranks 1/3, 3/3, 2/3
    r = op.rank(X)
    same(r.iloc[0].tolist(), [1 / 3, 1, 2 / 3])
    # Day 2: C is NaN, so only A and B are ranked: A=2 < B=4
    same(r.iloc[1].tolist(), [0.5, 1, np.nan])


def test_rank_ties_average():
    x = pd.DataFrame([[1.0, 1.0, 3.0]], columns=list("ABC"))
    same(op.rank(x).iloc[0].tolist(), [0.5, 0.5, 1])  # ranks 1.5, 1.5, 3 out of 3


def test_scale_sum_abs_equals_a():
    x = pd.DataFrame([[1.0, -3.0, 4.0]], columns=list("ABC"))
    s = op.scale(x)
    same(s.iloc[0].tolist(), [1 / 8, -3 / 8, 4 / 8])
    assert s.abs().sum(axis=1).iloc[0] == pytest.approx(1)
    assert op.scale(x, a=2).abs().sum(axis=1).iloc[0] == pytest.approx(2)


# ---------------------------------------------------------------- time-series: shifts

def test_delay_delta():
    same(col(op.delay(X, 2), "A"), [np.nan, np.nan, 1, 2, 3])
    same(col(op.delta(X, 1), "B"), [np.nan, -1, -1, -1, -1])


def test_noninteger_window_is_floored():
    same(col(op.delay(X, 2.7), "A"), col(op.delay(X, 2), "A"))


# ---------------------------------------------------------------- time-series: rolling stats

def test_ts_sum_mean_full_window_only():
    same(col(op.ts_sum(X, 3), "A"), [np.nan, np.nan, 6, 9, 12])
    same(col(op.ts_mean(X, 3), "A"), [np.nan, np.nan, 2, 3, 4])


def test_nan_in_window_gives_nan():
    # C is missing on day 2, so every 3-day window containing day 2 is NaN.
    same(col(op.ts_sum(X, 3), "C"), [np.nan, np.nan, np.nan, np.nan, 24])


def test_ts_std_sample():
    # std of [1, 2, 3] with n-1 denominator is 1
    same(col(op.ts_std(X, 3), "A"), [np.nan, np.nan, 1, 1, 1])


def test_ts_min_max():
    x = df(A=[3, 1, 4, 1, 5])
    same(col(op.ts_min(x, 3), "A"), [np.nan, np.nan, 1, 1, 1])
    same(col(op.ts_max(x, 3), "A"), [np.nan, np.nan, 4, 4, 5])


def test_ts_argmax_argmin_days_ago():
    x = df(A=[3, 1, 4, 1, 5])
    # windows: [3,1,4] max today (0 days ago); [1,4,1] max 1 day ago; [4,1,5] max today
    same(col(op.ts_argmax(x, 3), "A"), [np.nan, np.nan, 0, 1, 0])
    # [3,1,4] min 1 day ago; [1,4,1] first min is 2 days ago; [4,1,5] min 1 day ago
    same(col(op.ts_argmin(x, 3), "A"), [np.nan, np.nan, 1, 2, 1])


def test_ts_rank():
    x = df(A=[3, 1, 4, 1, 5])
    # [3,1,4]: today 4 is highest -> 3/3; [1,4,1]: today 1 ties lowest -> avg rank 1.5/3; [4,1,5] -> 3/3
    same(col(op.ts_rank(x, 3), "A"), [np.nan, np.nan, 1, 0.5, 1])


def test_ts_corr_against_numpy():
    rng = np.random.default_rng(0)
    a, b = rng.normal(size=5), rng.normal(size=5)
    x, y = df(A=a), df(A=b)
    out = op.ts_corr(x, y, 4)
    same(col(out, "A")[3:], [np.corrcoef(a[0:4], b[0:4])[0, 1], np.corrcoef(a[1:5], b[1:5])[0, 1]])
    # Perfectly related series
    same(col(op.ts_corr(X[["A"]], X[["A"]] * 2 + 1, 3), "A")[2:], [1, 1, 1])
    same(col(op.ts_corr(X[["A"]], X[["B"]].rename(columns={"B": "A"}), 3), "A")[2:], [-1, -1, -1])


def test_ts_corr_constant_window_is_nan():
    x = df(A=[1, 1, 1, 2])
    y = df(A=[1, 2, 3, 4])
    assert np.isnan(op.ts_corr(x, y, 3)["A"].iloc[2])


def test_ts_cov_against_numpy():
    rng = np.random.default_rng(1)
    a, b = rng.normal(size=5), rng.normal(size=5)
    out = op.ts_cov(df(A=a), df(A=b), 5)
    assert out["A"].iloc[4] == pytest.approx(np.cov(a, b, ddof=1)[0, 1])


def test_decay_linear():
    # weights for d=3: today 3/6, yesterday 2/6, two days ago 1/6
    same(col(op.decay_linear(X, 3), "A"), [np.nan, np.nan, (3 * 3 + 2 * 2 + 1 * 1) / 6,
                                           (3 * 4 + 2 * 3 + 1 * 2) / 6, (3 * 5 + 2 * 4 + 1 * 3) / 6])
    # weights sum to 1: a constant series stays constant
    same(col(op.decay_linear(df(A=[7, 7, 7, 7]), 3), "A")[2:], [7, 7])


def test_adv():
    close, volume = df(A=[10, 20, 30]), df(A=[1, 2, 3])
    same(col(op.adv(close, volume, 2), "A"), [np.nan, (10 + 40) / 2, (40 + 90) / 2])


# ---------------------------------------------------------------- no look-ahead

TS_OPS = {
    "delay": lambda x: op.delay(x, 2),
    "delta": lambda x: op.delta(x, 2),
    "ts_sum": lambda x: op.ts_sum(x, 3),
    "ts_mean": lambda x: op.ts_mean(x, 3),
    "ts_std": lambda x: op.ts_std(x, 3),
    "ts_min": lambda x: op.ts_min(x, 3),
    "ts_max": lambda x: op.ts_max(x, 3),
    "ts_argmax": lambda x: op.ts_argmax(x, 3),
    "ts_argmin": lambda x: op.ts_argmin(x, 3),
    "ts_rank": lambda x: op.ts_rank(x, 3),
    "ts_corr": lambda x: op.ts_corr(x, x ** 2, 3),
    "ts_cov": lambda x: op.ts_cov(x, x ** 2, 3),
    "decay_linear": lambda x: op.decay_linear(x, 3),
}


@pytest.mark.parametrize("name", TS_OPS)
def test_no_lookahead(name):
    """Changing the future must not change the past.

    We compute the operator, then replace the last 2 days with wild values and
    recompute. All earlier outputs must be identical.
    """
    rng = np.random.default_rng(42)
    x = pd.DataFrame(rng.normal(size=(30, 3)), index=pd.date_range("2024-01-01", periods=30, freq="B"))
    x_future = x.copy()
    x_future.iloc[-2:] = 1e6
    f = TS_OPS[name]
    pd.testing.assert_frame_equal(f(x).iloc[:-2], f(x_future).iloc[:-2])
