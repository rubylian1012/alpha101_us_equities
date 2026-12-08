"""Signal evaluation: forward returns, rank IC, quintiles, turnover.

Timing (no look-ahead):
  * The alpha on day t uses data up to the close of day t.
  * PRIMARY forward return: buy at the open of t+1, sell at the open of t+1+h.
    This is what we can actually trade after seeing the close of day t.
  * COMPARISON forward return: close of t to close of t+h. This assumes we
    trade at the same close we used to compute the signal, which is not really
    possible (it is the paper's "delay-0" setting). The difference between the
    two is the overnight move from close t to open t+1, which we cannot capture.

All returns use adjusted prices (splits and dividends), so they are total returns.
"""

import numpy as np
import pandas as pd

HORIZONS = [1, 5, 10]


# ---------------------------------------------------------------- forward returns

def forward_returns(p, h, kind="open"):
    """Forward h-day return known only AFTER day t, aligned to day t.

    kind="open":  open[t+1+h] / open[t+1] - 1   (primary, tradable)
    kind="close": close[t+h]  / close[t]   - 1   (comparison)
    """
    if kind == "open":
        o = p["open"]
        return o.shift(-(1 + h)) / o.shift(-1) - 1
    if kind == "close":
        c = p["close"]
        return c.shift(-h) / c - 1
    raise ValueError(kind)


# ---------------------------------------------------------------- IC

def rank_ic(signal, fwd):
    """Daily Spearman rank IC: correlation across stocks between signal and forward return.

    Spearman = Pearson correlation of the ranks. We rank both on the same set
    of stocks (those with both values) so a missing return does not shift ranks.
    """
    both = signal.notna() & fwd.notna()
    s = signal.where(both).rank(axis=1)
    r = fwd.where(both).rank(axis=1)
    ic = s.corrwith(r, axis=1)
    ic[both.sum(axis=1) < 20] = np.nan   # too few stocks for a meaningful correlation
    return ic


def newey_west_t(x, lags):
    """t-stat of the mean of x, robust to autocorrelation up to `lags` days.

    Why: with a 5-day horizon, today's and tomorrow's ICs share 4 of their 5
    return days, so they are strongly correlated. The plain t-stat treats them
    as independent and overstates significance. Newey-West adds the
    autocovariances (with declining weights) to the variance of the mean.
    """
    x = x.dropna().to_numpy()
    n = len(x)
    e = x - x.mean()
    var = e @ e / n
    for lag in range(1, lags + 1):
        weight = 1 - lag / (lags + 1)
        var += 2 * weight * (e[lag:] @ e[:-lag]) / n
    return x.mean() / np.sqrt(var / n)


def ic_stats(ic, h):
    """Summary of a daily IC series for horizon h."""
    ic = ic.dropna()
    mean, std = ic.mean(), ic.std()
    return {
        "mean_ic": mean,
        "ic_std": std,
        "icir": mean / std,                       # per day
        "icir_ann": mean / std * np.sqrt(252),    # annualized
        "t_stat": mean / std * np.sqrt(len(ic)),  # assumes independent days
        "t_stat_nw": newey_west_t(ic, lags=h),    # corrects for overlapping horizons
        "pct_positive": (ic > 0).mean(),
        "n_days": len(ic),
    }


# ---------------------------------------------------------------- quintiles

def quintiles(signal):
    """Quintile 1 (lowest signal) to 5 (highest) on each day; NaN where no signal."""
    pct = signal.rank(axis=1, pct=True)
    return np.ceil(pct * 5).clip(1, 5)


def quintile_returns(signal, fwd):
    """Average forward return of each quintile (equal weight), averaged over days.

    Returns (mean return per quintile, daily Q5 - Q1 spread series).
    """
    q = quintiles(signal.where(fwd.notna()))
    daily = pd.DataFrame({k: fwd.where(q == k).mean(axis=1) for k in range(1, 6)})
    spread = daily[5] - daily[1]
    return daily.mean(), spread


def turnover(signal, k):
    """Average daily fraction of quintile k's names that are new versus yesterday.

    0 = same stocks every day, 1 = completely new stocks every day.
    """
    member = quintiles(signal) == k
    stayed = (member & member.shift(1, fill_value=False)).sum(axis=1)
    size = member.sum(axis=1)
    prev_size = size.shift(1)
    valid = (size > 0) & (prev_size > 0)
    return (1 - stayed[valid] / size[valid]).mean()


# ---------------------------------------------------------------- hidden exposures

def price_level_exposure(signal, price):
    """Mean daily rank correlation between the signal and the as-traded share price.

    Close to 0 = the alpha does not care about price level. Far from 0 = part of
    its return may simply be a "cheap stocks vs expensive stocks" bet.
    """
    return signal.rank(axis=1).corrwith(price.where(signal.notna()).rank(axis=1), axis=1).mean()


# ---------------------------------------------------------------- everything for one alpha

def evaluate_alpha(signal, p, fwd_cache):
    """All Stage 4 statistics for one alpha. `signal` must already be masked to the universe."""
    rows = []
    for kind in ["open", "close"]:
        for h in HORIZONS:
            ic = rank_ic(signal, fwd_cache[(kind, h)])
            rows.append({"return": kind, "horizon": h, **ic_stats(ic, h)})
    ic_table = pd.DataFrame(rows)

    q_mean, spread = quintile_returns(signal, fwd_cache[("open", 1)])
    _, spread_cc = quintile_returns(signal, fwd_cache[("close", 1)])
    extra = {
        **{f"q{k}": q_mean[k] for k in range(1, 6)},
        "ls_spread": spread.mean(),          # mean daily Q5 - Q1, open-to-open
        "ls_spread_t": spread.mean() / spread.std() * np.sqrt(spread.count()),
        "ls_spread_cc": spread_cc.mean(),    # same with close-to-close returns
        "turnover_q5": turnover(signal, 5),
        "turnover_q1": turnover(signal, 1),
        "price_exposure": price_level_exposure(signal, p["close"] * p["price_factor"]),
    }
    return ic_table, extra


def evaluate_all(alphas, p):
    """Run evaluate_alpha for every alpha. Returns (long IC table, per-alpha table, daily ICs)."""
    fwd_cache = {(kind, h): forward_returns(p, h, kind) for kind in ["open", "close"] for h in HORIZONS}
    ic_tables, extras, daily_ic = [], {}, {}
    for k, a in alphas.items():
        signal = a.where(p["universe"])
        ic_table, extra = evaluate_alpha(signal, p, fwd_cache)
        ic_tables.append(ic_table.assign(alpha=k))
        extras[k] = extra
        daily_ic[k] = rank_ic(signal, fwd_cache[("open", 1)])   # kept for plots / decay test
    return pd.concat(ic_tables, ignore_index=True), pd.DataFrame(extras).T, pd.DataFrame(daily_ic)


# ---------------------------------------------------------------- publication decay (Stage 6)

def ic_difference_t(pre, post, lags=1):
    """t-stat for "mean IC after minus mean IC before", Newey-West standard errors.

    The two periods do not overlap, so the variance of the difference is the
    sum of the two variances of the means.
    """
    se = [abs(x.dropna().mean() / newey_west_t(x, lags)) for x in (pre, post)]
    return (post.dropna().mean() - pre.dropna().mean()) / np.sqrt(se[0] ** 2 + se[1] ** 2)


def period_comparison(daily_ic, bt, periods):
    """Signal and portfolio statistics of one alpha in each period.

    daily_ic: daily 1-day open-to-open rank IC
    bt:       backtest_alpha() output at the chosen cost level
    periods:  {label: (first year, last year)}
    """
    rows = {}
    for label, (a, b) in periods.items():
        ic = daily_ic.loc[a:b].dropna()
        ls = bt["long_short"].loc[a:b]
        lo = bt["long_only"].loc[a:b]
        bench = bt["benchmark"].loc[a:b]
        active = (bt["long_only"]["net"] - bt["benchmark"]).loc[a:b].dropna()
        rows[label] = {
            "mean_ic": ic.mean(),
            "icir_ann": ic.mean() / ic.std() * np.sqrt(252),
            "t_stat_nw": newey_west_t(ic, lags=1),
            "ls_gross_sharpe": ls["gross"].mean() / ls["gross"].std() * np.sqrt(252),
            "ls_net_sharpe": ls["net"].mean() / ls["net"].std() * np.sqrt(252),
            "lo_excess_ir_net": active.mean() / active.std() * np.sqrt(252),
            "lo_net_sharpe": lo["net"].mean() / lo["net"].std() * np.sqrt(252),
            "lo_excess_ann_return": active.mean() * 252,
            "ls_turnover": ls["turnover"].mean(),
            "lo_turnover": lo["turnover"].mean(),
            "benchmark_sharpe": bench.mean() / bench.std() * np.sqrt(252),
            "n_days": len(ic),
        }
    return pd.DataFrame(rows).T


# ---------------------------------------------------------------- composite selection (Stage 7)

def select_alphas(daily_ic, in_sample_end, min_icir):
    """Choose alphas using IN-SAMPLE data only.

    daily_ic: DataFrame of daily 1-day rank ICs, one column per alpha.
    Rule: mean IC > 0 and annualized ICIR >= min_icir, both measured up to
    in_sample_end. Returns (list of selected alphas, in-sample stats table).
    """
    ic = daily_ic.loc[:in_sample_end]   # nothing after this date is ever looked at
    stats = pd.DataFrame({
        "is_mean_ic": ic.mean(),
        "is_icir_ann": ic.mean() / ic.std() * np.sqrt(252),
    })
    stats["selected"] = (stats["is_mean_ic"] > 0) & (stats["is_icir_ann"] >= min_icir)
    return list(stats.index[stats["selected"]]), stats
