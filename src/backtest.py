"""Daily portfolio backtest with transaction costs.

Timeline for signal day t:
  close of t   -> compute signal, pick quintiles
  open of t+1  -> trade to the new target weights (pay costs on what changes)
  open of t+2  -> next rebalance; the day's return is open[t+2] / open[t+1] - 1
Everything is indexed by the signal day t.

Two portfolios per alpha:
  (a) long-short: +$1 spread equally over Q5, -$1 over Q1 (dollar neutral).
      A clean measure of whether the signal separates winners from losers.
  (b) long-only: +$1 over Q5, compared with an equal-weighted portfolio of the
      whole universe. Many investors cannot short, so this is the more
      practical version: does the alpha beat just holding everything?

Costs: `cost_bps` per side on traded value, for commission + slippage.
Turnover on day t = sum over stocks of |target weight - yesterday's weight
after it drifted with prices|. Buying $1 of new stocks and selling $1 of old
ones is a turnover of 2.
"""

import numpy as np
import pandas as pd

from src.evaluate import forward_returns, quintiles


# ---------------------------------------------------------------- weights

def equal_weights(member):
    """Equal weights summing to 1 over the True cells of each row (0 elsewhere)."""
    member = member.fillna(False).astype(float)
    return member.div(member.sum(axis=1), axis=0).fillna(0.0)


def quintile_weights(signal, long_short=True):
    """Target weights from a signal already masked to the tradable universe."""
    q = quintiles(signal)
    w = equal_weights(q == 5)
    if long_short:
        w = w - equal_weights(q == 1)
    return w


# ---------------------------------------------------------------- simulation

def run_portfolio(weights, ret, cost_bps):
    """Simulate a daily-rebalanced portfolio.

    weights: target weights decided at the close of day t (rows = t)
    ret:     open-to-open return of each stock earned by holding from t+1 to t+2
    Returns a DataFrame with gross return, turnover, cost and net return per day.
    """
    # A position whose next return is missing (stock halted) earns 0 that day.
    # We do not drop it: knowing in advance that the price will be missing
    # would be look-ahead.
    ret = ret.reindex_like(weights).fillna(0.0)
    gross = (weights * ret).sum(axis=1)

    # Yesterday's weights after one day of price moves, as a fraction of the
    # portfolio's value now. Comparing them with today's targets tells us
    # how much we actually need to trade.
    drifted = (weights * (1 + ret)).div(1 + gross, axis=0).shift(1).fillna(0.0)
    turnover = (weights - drifted).abs().sum(axis=1)

    cost = turnover * cost_bps / 1e4
    return pd.DataFrame({"gross": gross, "turnover": turnover, "cost": cost, "net": gross - cost})


def active_period(weights, ret):
    """Days on which the portfolio holds something and next-day returns exist."""
    has_pos = weights.abs().sum(axis=1) > 0
    has_ret = ret.notna().any(axis=1)
    return has_pos & has_ret


# ---------------------------------------------------------------- statistics

def max_drawdown(daily):
    """Largest peak-to-trough fall of the compounded equity curve (a negative number)."""
    equity = (1 + daily).cumprod()
    return (equity / equity.cummax() - 1).min()


def perf_stats(daily):
    """Annualized statistics of a daily return series (no risk-free rate subtracted)."""
    daily = daily.dropna()
    mean, std = daily.mean(), daily.std()
    return {
        "ann_return": mean * 252,                    # arithmetic, mean daily x 252
        "ann_vol": std * np.sqrt(252),
        "sharpe": mean / std * np.sqrt(252) if std > 0 else np.nan,
        "max_dd": max_drawdown(daily),
    }


def backtest_alpha(signal, p, cost_bps, ret=None):
    """Long-short and long-only backtests for one universe-masked signal.

    Returns {"long_short": daily DataFrame, "long_only": daily DataFrame,
             "benchmark": daily Series (equal-weight universe, gross),
             "benchmark_turnover": daily Series}.
    """
    if ret is None:
        ret = forward_returns(p, 1, "open")
    out = {}
    for name, ls in [("long_short", True), ("long_only", False)]:
        w = quintile_weights(signal, long_short=ls)
        res = run_portfolio(w, ret, cost_bps)
        out[name] = res[active_period(w, ret)]
    bench_w = equal_weights(signal.notna())
    bench = run_portfolio(bench_w, ret, 0)[active_period(bench_w, ret)]
    # The benchmark is shown before costs. Its turnover is reported so the
    # reader can see how small that cost would be (it only rebalances drift
    # and universe changes).
    out["benchmark"] = bench["gross"]
    out["benchmark_turnover"] = bench["turnover"]
    return out


def summarize_backtest(bt):
    """One row of statistics for one alpha's backtest at one cost level."""
    row = {}
    for name in ["long_short", "long_only"]:
        d = bt[name]
        for label, series in [("gross", d["gross"]), ("net", d["net"])]:
            for k, v in perf_stats(series).items():
                row[f"{name}_{label}_{k}"] = v
        row[f"{name}_turnover"] = d["turnover"].mean()
        # Cost per side (bps) at which the net return would be exactly zero.
        row[f"{name}_breakeven_bps"] = d["gross"].mean() / d["turnover"].mean() * 1e4

    # Long-only relative to the equal-weight universe: active return.
    active = (bt["long_only"]["net"] - bt["benchmark"]).dropna()
    row["long_only_excess_ann_return"] = active.mean() * 252
    row["long_only_tracking_error"] = active.std() * np.sqrt(252)
    row["long_only_info_ratio"] = active.mean() / active.std() * np.sqrt(252)
    for k, v in perf_stats(bt["benchmark"]).items():
        row[f"benchmark_{k}"] = v
    row["benchmark_turnover"] = bt["benchmark_turnover"].iloc[1:].mean()   # skip initial purchase
    return row


def backtest_all(alphas, p, cost_bps_grid):
    """Summary table for every alpha and cost level, plus daily results at each cost."""
    ret = forward_returns(p, 1, "open")
    rows, daily = [], {}
    for k, a in alphas.items():
        signal = a.where(p["universe"])
        for c in cost_bps_grid:
            bt = backtest_alpha(signal, p, c, ret)
            rows.append({"alpha": k, "cost_bps": c, **summarize_backtest(bt)})
            daily[(k, c)] = bt
    return pd.DataFrame(rows), daily
