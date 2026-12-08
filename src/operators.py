"""Operators from Appendix A of "101 Formulaic Alphas" (Kakushadze, 2016).

Every operator takes wide DataFrames (index = date, columns = ticker) and is
vectorized: no Python loops over dates or tickers.

Two kinds of operators:
  * cross-sectional (rank, scale): look across stocks on ONE day;
  * time-series (delay, delta, ts_*): look back over the past d days of ONE stock.

Conventions we chose where the paper is silent (all tested in tests/):
  * Windows include today: ts_sum(x, 3) on day t uses t-2, t-1, t.
    Nothing ever uses data after day t, so there is no look-ahead.
  * A window needs d valid values. If any value in the window is NaN (for
    example the stock did not trade), the result is NaN. No partial windows.
  * "d days" means d rows = d trading days. A non-integer d is floored, as
    the paper says.
  * rank and ts_rank return percentiles in (0, 1], ties get the average rank.
  * ts_std and ts_cov use the sample (n-1) denominator. Correlations and
    ranks of these quantities do not depend on this choice.
"""

import numpy as np
import pandas as pd


def _days(d):
    """The paper: non-integer d is converted to floor(d)."""
    d = int(np.floor(d))
    if d < 1:
        raise ValueError("window must be at least 1 day")
    return d


# ---------------------------------------------------------------- elementwise

def abs_(x):
    return x.abs()


def log(x):
    """Natural log. log of a non-positive number is undefined, so it becomes NaN."""
    return np.log(x.where(x > 0))


def sign(x):
    return np.sign(x)


def signedpower(x, a):
    """x^a keeping the sign of x: sign(x) * |x|^a. Plain x^a would give NaN for x<0, a=0.5."""
    return np.sign(x) * x.abs() ** a


# ---------------------------------------------------------------- cross-sectional

def rank(x):
    """Cross-sectional percentile rank on each day: smallest -> 1/n, largest -> 1.

    Ranking removes the scale of the input, so outliers cannot dominate.
    NaN stays NaN and is not counted in n.
    """
    return x.rank(axis=1, pct=True)


def scale(x, a=1):
    """Rescale each day so that sum(|x|) = a. Think: portfolio weights with gross exposure a."""
    return x.mul(a).div(x.abs().sum(axis=1), axis=0)


# ---------------------------------------------------------------- time-series

def delay(x, d):
    """Value of x d days ago."""
    return x.shift(_days(d))


def delta(x, d):
    """Today's value of x minus the value d days ago."""
    return x - delay(x, d)


def ts_sum(x, d):
    d = _days(d)
    return x.rolling(d, min_periods=d).sum()


def ts_mean(x, d):
    d = _days(d)
    return x.rolling(d, min_periods=d).mean()


def ts_std(x, d):
    d = _days(d)
    return x.rolling(d, min_periods=d).std()


def ts_min(x, d):
    d = _days(d)
    return x.rolling(d, min_periods=d).min()


def ts_max(x, d):
    d = _days(d)
    return x.rolling(d, min_periods=d).max()


def ts_argmax(x, d):
    """On which day of the past d days the maximum occurred, as "days ago" (0 = today).

    The paper only says "which day ts_max(x, d) occurred on". Some public code
    instead returns the position in the window (1 = oldest, d = today). None
    of our 10 alphas uses this operator, so the choice does not affect results.
    """
    d = _days(d)
    pos = x.rolling(d, min_periods=d).apply(np.argmax, raw=True)  # 0 = oldest
    return (d - 1) - pos


def ts_argmin(x, d):
    """Like ts_argmax, for the minimum."""
    d = _days(d)
    pos = x.rolling(d, min_periods=d).apply(np.argmin, raw=True)
    return (d - 1) - pos


def ts_rank(x, d):
    """Where today's value ranks among the past d values of the same stock, as a percentile.

    1 = today is the highest of the window, 1/d = the lowest.
    """
    d = _days(d)
    return x.rolling(d, min_periods=d).rank(pct=True)


def ts_corr(x, y, d):
    """Rolling correlation of x and y over the past d days, per stock.

    If one series is constant in the window, the correlation is undefined: NaN.
    """
    d = _days(d)
    out = x.rolling(d, min_periods=d).corr(y)
    # Rounding error on near-constant windows can push values outside [-1, 1]
    # or give inf; treat those as undefined.
    return out.where(out.abs() <= 1 + 1e-9).clip(-1, 1)


def ts_cov(x, y, d):
    d = _days(d)
    return x.rolling(d, min_periods=d).cov(y)


def decay_linear(x, d):
    """Weighted moving average with weights d, d-1, ..., 1 (today gets d), summing to 1.

    Recent days matter more. Built as a sum of shifted copies: vectorized.
    """
    d = _days(d)
    weights = np.arange(d, 0, -1) / (d * (d + 1) / 2)   # today first
    out = sum(w * x.shift(k) for k, w in enumerate(weights))
    return out


def adv(close, volume, d):
    """Average daily dollar volume over the past d days (paper's adv{d})."""
    return ts_mean(close * volume, d)


# Names used in the paper's formulas
correlation = ts_corr
covariance = ts_cov
stddev = ts_std
