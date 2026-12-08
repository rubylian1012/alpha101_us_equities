"""Ten alphas from "101 Formulaic Alphas" (Kakushadze, 2016), Appendix A.1.

Each function takes the dict of clean panels from src/data.py and returns a
wide DataFrame of signal values (index = date, columns = ticker).
Convention: a HIGHER value means we expect a HIGHER future return.

The value on day t only uses data up to the close of day t (tested in
tests/test_alphas.py).

Formulas are copied character for character from the paper (arXiv:1601.00991v3).
Note from the paper, footnote 11: #42 and #54 are "delay-0" alphas, meant to be
traded at the close of the same day. We trade everything at the next open.

Adjusted vs as-traded prices (see src/data.py): comparisons of a stock with
its own past use adjusted prices; comparisons of price or volume LEVELS across
stocks on one day (rank(close), rank(volume), dollar changes) use as-traded
values via pit_price / pit_volume. Otherwise future splits leak into the past.
Affected alphas: #3, #4, #12, #13, #42, and #101 (its +.001 is in dollars).
"""

import numpy as np

from src.operators import correlation, covariance, delay, delta, log, rank, sign, ts_rank


def pit_price(p, field):
    """As-traded (point-in-time) price on each day: adjusted price * price_factor."""
    return p[field] * p["price_factor"]


def pit_volume(p):
    """As-traded share volume on each day: split-adjusted volume / split_factor."""
    return p["volume"] / p["split_factor"]


def _clean(x):
    """Division by zero (e.g. a bar with high == low) gives +-inf: treat as no signal."""
    return x.replace([np.inf, -np.inf], np.nan)


def alpha002(p):
    """Alpha#2: (-1 * correlation(rank(delta(log(volume), 2)), rank(((close - open) / open)), 6))"""
    # Volume-price divergence: if rising volume goes with intraday gains over
    # the past 6 days, bet on a reversal.
    o, c, v = p["open"], p["close"], p["volume"]
    return -1 * correlation(rank(delta(log(v), 2)), rank((c - o) / o), 6)


def alpha003(p):
    """Alpha#3: (-1 * correlation(rank(open), rank(volume), 10))"""
    # Price-volume divergence: short stocks whose (relative) open price and
    # volume have been moving together over 10 days.
    # rank() compares levels across stocks -> as-traded values.
    return -1 * correlation(rank(pit_price(p, "open")), rank(pit_volume(p)), 10)


def alpha004(p):
    """Alpha#4: (-1 * Ts_Rank(rank(low), 9))"""
    # Short-term reversal: short stocks whose low is high relative to their own
    # last 9 days (after ranking across stocks). rank() -> as-traded prices.
    return -1 * ts_rank(rank(pit_price(p, "low")), 9)


def alpha006(p):
    """Alpha#6: (-1 * correlation(open, volume, 10))"""
    # Price-volume divergence on raw levels: price rising on rising volume is
    # treated as overextended.
    return -1 * correlation(p["open"], p["volume"], 10)


def alpha012(p):
    """Alpha#12: (sign(delta(volume, 1)) * (-1 * delta(close, 1)))"""
    # One-day reversal confirmed by volume: if volume rose, bet against
    # today's price change; if volume fell, bet with it.
    # Note: delta(close, 1) is in dollars, not percent, so high-priced stocks
    # get larger values. We keep the paper's formula as written, measured in
    # as-traded dollars of day t: the change is computed on adjusted prices (so
    # a split is not a price change) and then scaled by day t's price_factor.
    dollar_change = delta(p["close"], 1) * p["price_factor"]
    return sign(delta(p["volume"], 1)) * (-1 * dollar_change)


def alpha013(p):
    """Alpha#13: (-1 * rank(covariance(rank(close), rank(volume), 5)))"""
    # Price-volume co-movement: short stocks whose relative price and relative
    # volume moved together over the past 5 days.
    # rank() compares levels across stocks -> as-traded values.
    return -1 * rank(covariance(rank(pit_price(p, "close")), rank(pit_volume(p)), 5))


def alpha033(p):
    """Alpha#33: rank((-1 * ((1 - (open / close))^1)))"""
    # Intraday reversal: -(1 - open/close) = open/close - 1 is high when the
    # stock fell during the day (close < open), so we buy today's intraday losers.
    o, c = p["open"], p["close"]
    return rank(-1 * ((1 - (o / c)) ** 1))


def alpha042(p):
    """Alpha#42: (rank((vwap - close)) / rank((vwap + close)))"""
    # Delay-0 mean reversion (paper's words): close above vwap means the stock
    # ran up late in the day -> low score -> short. The denominator weights
    # down high-priced stocks. Uses our vwap proxy (high + low + close) / 3.
    # Same-day dollar levels compared across stocks -> as-traded prices.
    vw, c = pit_price(p, "vwap"), pit_price(p, "close")
    return rank(vw - c) / rank(vw + c)


def alpha054(p):
    """Alpha#54: ((-1 * ((low - close) * (open^5))) / ((low - high) * (close^5)))"""
    # Close-location reversal: equals -[(close - low) / (high - low)] * (open/close)^5.
    # A close near the day's high gives the most negative value -> short.
    # (Delay-0 in the paper.) High == low gives division by zero -> NaN.
    o, h, l, c = p["open"], p["high"], p["low"], p["close"]
    return _clean((-1 * ((l - c) * (o ** 5))) / ((l - h) * (c ** 5)))


def alpha101(p):
    """Alpha#101: ((close - open) / ((high - low) + .001))"""
    # Delay-1 momentum (paper's words): a stock that ran up during the day
    # (close > open), relative to its daily range, is expected to keep going.
    # The .001 avoids division by zero when high == low. It is in dollars, so
    # it is only negligible at as-traded prices: on split-adjusted prices
    # (NVDA 2012: $0.27, daily range ~half a cent) it would be ~20% of the range.
    o, h, l, c = (pit_price(p, f) for f in ["open", "high", "low", "close"])
    return (c - o) / ((h - l) + .001)


ALPHAS = {
    2: alpha002, 3: alpha003, 4: alpha004, 6: alpha006, 12: alpha012,
    13: alpha013, 33: alpha033, 42: alpha042, 54: alpha054, 101: alpha101,
}


def reversal_control(p):
    """NOT from the paper. Control signal for the publication-decay test.

    Classic 5-day reversal: buy last week's losers, -(close / delay(close, 5) - 1).
    Documented in academic work since 1990 (Jegadeesh 1990, Lehmann 1990), so
    its performance should not depend on the 2016 publication of this paper.
    If it decays after 2016 just like the alphas, the decline is more likely
    market-wide than caused by the paper.
    """
    c = p["close"]
    return -1 * (c / delay(c, 5) - 1)


def compute_all(p):
    """Compute every alpha. Returns {alpha number: DataFrame}."""
    return {k: f(p) for k, f in ALPHAS.items()}


def split_leak_check(p, alphas=(3, 4, 12, 13, 42, 101)):
    """How different is each alpha if we (wrongly) used adjusted prices everywhere?

    Returns the mean daily cross-sectional rank correlation between the correct
    (as-traded) version and the naive version, overall and for two eras.
    1.0 means the bug would not matter; lower means it changes the signal.
    """
    import pandas as pd
    naive = dict(p)
    naive["price_factor"] = p["price_factor"] * 0 + 1   # pretend no adjustment
    naive["split_factor"] = p["split_factor"] * 0 + 1
    rows = {}
    for k in alphas:
        good = ALPHAS[k](p).where(p["universe"]).rank(axis=1)
        bad = ALPHAS[k](naive).where(p["universe"]).rank(axis=1)
        c = good.corrwith(bad, axis=1)
        rows[f"#{k}"] = {"All years": c.mean(), "2010-2015": c[:"2015"].mean(), "2021-2026": c["2021":].mean()}
    return pd.DataFrame(rows).T


if __name__ == "__main__":
    # Quick look: coverage and how similar the alphas are to each other.
    import pandas as pd
    from src.data import load_panels

    p = load_panels()
    uni = p["universe"]
    alphas = compute_all(p)
    print("Share of tradable stock-days with a valid signal:")
    for k, a in alphas.items():
        print(f"  #{k:<4d} {a.where(uni).notna().sum().sum() / uni.sum().sum():.2%}")

    # Average daily cross-sectional Spearman correlation between alpha pairs.
    ranked = {k: a.where(uni).rank(axis=1) for k, a in alphas.items()}
    keys = list(alphas)
    corr = pd.DataFrame(index=keys, columns=keys, dtype=float)
    for i in keys:
        for j in keys:
            corr.loc[i, j] = ranked[i].corrwith(ranked[j], axis=1).mean()
    print("\nMean daily cross-sectional rank correlation between alphas:")
    print(corr.round(2).to_string())
    off = corr.values[~np.eye(len(keys), dtype=bool)]
    print(f"\nAverage pairwise correlation: {off.mean():.3f}, average |correlation|: {np.abs(off).mean():.3f}")

    print("\nCorrelation of as-traded vs naive adjusted-price version (1.0 = no difference):")
    print(split_leak_check(p).round(3).to_string())


# ---------------------------------------------------------------- composite (Stage 7)

def zscore(x, clip=3.0):
    """Cross-sectional z-score on each day: (x - mean) / std across stocks, clipped.

    Puts alphas with very different units (dollars, correlations, ranks) on
    one scale so they can be averaged. Clipping stops a few extreme values
    (e.g. #12's dollar changes on expensive stocks) from dominating.
    """
    z = x.sub(x.mean(axis=1), axis=0).div(x.std(axis=1), axis=0)
    return z.clip(-clip, clip)


def composite(alphas, selected, universe, clip=3.0):
    """Equal-weight average of the z-scored selected alphas, stock by stock.

    z-scores are computed only over stocks in the tradable universe that day.
    A stock missing one alpha gets the average of the alphas it has.
    Uses only same-day cross-sectional information, so nothing is fitted over time.
    """
    zs = [zscore(alphas[k].where(universe), clip) for k in selected]
    total = sum(z.fillna(0) for z in zs)
    count = sum(z.notna().astype(int) for z in zs)
    return (total / count).where(count > 0)


# One-line description of each alpha, used in the results tables.
ALPHA_IDEAS = {
    2: "Volume-price divergence", 3: "Price-volume divergence (cross-section)",
    4: "Short-term reversal", 6: "Price-volume divergence (own history)",
    12: "1-day reversal, volume-confirmed", 13: "Price-volume co-movement",
    33: "Intraday reversal", 42: "Late-day reversal (delay-0)",
    54: "Close-location reversal (delay-0)", 101: "Intraday momentum",
}
