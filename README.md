# 101 Formulaic Alphas on US Equities: Replication and Publication Decay

Replication of 10 alphas from Kakushadze (2016), "101 Formulaic Alphas"
(arXiv:1601.00991), on current S&P 500 constituents from 2010 to 2026, with a
test of whether they decayed after the paper was published. *Work in progress.*

## Data

| Item | Choice |
|---|---|
| Universe | S&P 500 members as of the snapshot in `universe_sp500.csv` (scraped from Wikipedia). Configurable in `src/config.py` (`UNIVERSE = "tsx"` for the S&P/TSX Composite). |
| Period | 2010-01-01 to 2026-11-30, daily |
| Source | yfinance unadjusted bars, `Adj Close` and split events; adjustment done in `src/data.py` (see below) |
| Storage | Wide DataFrames (index = date, columns = ticker), cached as parquet in `data/` (not committed) |

### Adjusted vs as-traded prices (avoiding a hidden look-ahead)

Adjusted prices are needed to compare a stock with its own past: without
them, a 2-for-1 split looks like a 50% crash. But adjusted prices are
rescaled using splits that happen *later*. On 2012-06-01, NVDA's adjusted
close is **$0.27** (it really traded at **$11.98**) because of its 2021 and 2024
splits. Ranking price levels across stocks with adjusted data would therefore
make NVDA the cheapest stock in the S&P 500 in 2012, which uses information
nobody had in 2012.

So the pipeline keeps two views of each price:

- **adjusted** (splits and dividends), for anything that compares a stock with
  its own history (returns, `delta`, `ts_corr`, ...);
- **as-traded** (point-in-time), for anything that compares price or volume
  *levels* across stocks on one day (`rank(close)`, `rank(volume)`, dollar
  price changes). As-traded price = Yahoo's split-adjusted close times the
  product of all splits after that day. Checks: AAPL 2014-06-05 gives $647.35
  and NVDA 2024-06-07 gives $1,208.88, both matching the actual closes.

`tests/test_alphas.py` simulates a 10-for-1 split on the last day and checks
that no earlier alpha value changes. This test also caught a subtle case:
Alpha #101's `+ .001` is in dollars, so it is only negligible at as-traded prices.

How much this matters (mean daily rank correlation between the as-traded and
the naive adjusted-price version of each alpha; reproduced by `python -m src.alphas`):

| Alpha | All years | 2010-2015 | 2021-2026 |
|---|---|---|---|
| #3  | 0.736 | 0.681 | 0.807 |
| #4  | 0.717 | 0.665 | 0.789 |
| #12 | 0.972 | 0.955 | 0.989 |
| #13 | 0.717 | 0.665 | 0.782 |
| #42 | 0.859 | 0.765 | 0.957 |
| #101 | 1.000 | 1.000 | 1.000 |

The naive version distorts three alphas substantially, and the distortion is
larger in early years (more future splits to leak). That would bias the
before/after-2016 decay comparison.

### Cleaning

- **Missing data stays NaN**, never zero and never forward-filled. A stale
  price would create fake zero returns.
- **Bars removed:** non-positive prices, high < low, or zero volume. The
  zero-volume bars come mostly from SW, FERG and AMCR. Before their US
  listings, Yahoo shows flat placeholder bars with no trading.
- **Known data errors, found by inspecting every overnight gap above 25%:**
  - DHR: the Fortive spin-off (2016-07-05) is not adjusted in Yahoo's
    history, which shows a fake +55% jump. DHR data before the spin-off is dropped.
  - HWM: a bad opening print on the Arconic split day (2020-04-01) is dropped.

  All other large gaps came with volume 5 to 40 times normal and match real
  news (earnings, drug trials, the March 2020 oil crash). They are kept.
  The exclusions are listed with reasons in `src/config.py`.
- **Tradable universe:** on day t a stock is included only if it has at least
  20 days of history and its 20-day median dollar volume (as-traded price times
  as-traded shares) is at least $5M.
  This removes new listings and thin "when-issued" trading before spin-offs
  (e.g. LITE in 2015, HONA in 2026). Alphas are computed on all data, but
  evaluation only uses stocks inside the universe on that day.

### VWAP approximation

Several alphas use the daily vwap (volume-weighted average price).
yfinance does not provide traded dollar amount, so the true vwap
(amount / volume) is not available. We use the **typical price**,
(high + low + close) / 3, as a proxy. This proxy ignores where in the day the
volume traded, so any alpha that uses vwap (among our 10, Alpha #42) may
behave differently from the paper's version.

### Known data limitations

- **Survivorship bias.** We use *today's* S&P 500 members for the whole
  history. Companies that were in the index in 2010 but later shrank, were
  acquired or went bankrupt are missing. Companies that grew into the index
  (often because they performed well) are included in years when they were
  not yet members. The data shows this directly: the stocks most often
  excluded by the liquidity screen in 2010 to 2015 (ERIE, TPL, FIX, SMCI) were
  small companies then that became large later. Effects: the equal-weight
  benchmark return is biased upward, and signals that tilt toward past
  winners or losers can look better or worse than they really were. The fix
  is point-in-time index membership, which needs a paid data source.
- **Corporate actions.** Yahoo's adjustment for spin-offs is not always
  correct (see DHR). We checked gaps above 25% by hand, but smaller errors
  may remain.

## Operators

`src/operators.py` implements the operators from Appendix A of the paper on
wide DataFrames: rank, scale, delay, delta, ts_sum, ts_mean, ts_std, ts_min,
ts_max, ts_argmin, ts_argmax, ts_rank, ts_corr, ts_cov, decay_linear,
signedpower, sign, log, abs, adv. Conventions where the paper is silent:

- Windows include today and need d valid values (any NaN in the window gives NaN).
- rank and ts_rank are percentiles in (0, 1]; ties get the average rank.
- ts_argmax / ts_argmin return "days ago" (0 = today). The paper's wording
  is ambiguous; none of the 10 alphas here uses them.
- ts_std and ts_cov use the n-1 denominator.

`tests/test_operators.py` checks each operator against hand-computed values,
and checks that no time-series operator looks ahead: changing the last two
days of input must not change any earlier output. Run `python -m pytest -q`.

## Alphas

Ten alphas from Appendix A of the paper that need no industry data. Formulas
are copied from the paper (arXiv:1601.00991v3) into each function's docstring
in `src/alphas.py`. A higher value means a higher expected return.

| # | Formula (paper) | Idea |
|---|---|---|
| 2 | `-1 * correlation(rank(delta(log(volume), 2)), rank(((close - open) / open)), 6)` | Volume-price divergence |
| 3 | `-1 * correlation(rank(open), rank(volume), 10)` | Price-volume divergence (cross-sectional levels) |
| 4 | `-1 * Ts_Rank(rank(low), 9)` | Short-term reversal |
| 6 | `-1 * correlation(open, volume, 10)` | Price-volume divergence (own history) |
| 12 | `sign(delta(volume, 1)) * (-1 * delta(close, 1))` | One-day reversal, confirmed by volume |
| 13 | `-1 * rank(covariance(rank(close), rank(volume), 5))` | Price-volume co-movement |
| 33 | `rank((-1 * ((1 - (open / close))^1)))` | Intraday reversal |
| 42 | `rank((vwap - close)) / rank((vwap + close))` | Late-day mean reversion (paper: delay-0) |
| 54 | `(-1 * ((low - close) * (open^5))) / ((low - high) * (close^5))` | Close-location reversal (paper: delay-0) |
| 101 | `(close - open) / ((high - low) + .001)` | Intraday momentum (paper: delay-1) |

Notes:

- **Delay-0 alphas.** The paper (footnote 11) says #42 and #54 are meant to
  be traded at the close of the same day. We trade every alpha at the next
  open, so these two may look weaker than in the paper.
- **The paper's own sample (Jan 2010 to Dec 2013) is inside our pre-2016
  period.** If the authors chose alphas that worked then, pre-publication
  results partly reflect their selection, not only the market.
- **#33 and #101 are near opposites** (mean daily rank correlation -0.94):
  both look at today's open-to-close move, but #33 bets on reversal and #101
  on continuation.
- Across all pairs the mean daily rank correlation is 0.053 (mean absolute
  value 0.167). #3 and #6 (0.54) are similar, as are #33, #42 and #54.
- Formulas with a division by zero (e.g. #54 when high = low) give NaN.

## Evaluation method

`src/evaluate.py`, run by `python run_all.py` (results in `reports/ic_summary.csv`
and `reports/quintiles_turnover.csv`). Signals are evaluated only on stocks in the
tradable universe that day.

- **Timing.** The signal on day t uses data up to the close of day t.
  - *Primary* forward return: buy at the open of t+1, sell at the open of t+1+h.
    This is what can actually be traded after seeing day t's close.
  - *Comparison*: close of t to close of t+h. This assumes trading at the same
    close used to compute the signal, which is not really possible (the paper's
    "delay-0" setting). The gap between the two is the overnight move from
    close t to open t+1, which a next-open trader cannot capture. Short-term
    reversal signals often earn much of their return in that overnight move.
- **Rank IC.** Each day, the Spearman correlation across stocks between the
  signal and the forward return, for h = 1, 5 and 10 days. Reported: mean IC,
  IC standard deviation, ICIR (mean / std, and times sqrt(252) annualized),
  t-stat, share of days with positive IC.
- **Two t-stats.** The plain t-stat (ICIR x sqrt(number of days)) assumes
  daily ICs are independent. For h = 5 or 10 they are not: consecutive days
  share most of their return window. We also report a Newey-West t-stat
  (lags = h), which accounts for this autocorrelation and is the one to trust
  for multi-day horizons.
- **Quintiles.** Each day, stocks are split into 5 equal groups by signal.
  We report the average next-day (open-to-open) return of each group, and the
  long-short spread Q5 minus Q1.
- **Turnover.** Average daily fraction of the top (and bottom) quintile's
  stocks that were not in it the day before.
- **Price-level exposure.** Mean daily rank correlation between the signal
  and the as-traded share price, to catch alphas that are really a
  "cheap stock" bet.

## Backtest method

`src/backtest.py`; results in `reports/backtest_summary.csv`.

- **Timing.** Signal at the close of day t, trade at the open of t+1, hold
  until the open of t+2, rebalance daily.
- **(a) Long-short:** +$1 equally over the top quintile (Q5), -$1 over the
  bottom quintile (Q1). Dollar neutral, so it isolates the signal from the
  market's direction. This measures signal quality.
- **(b) Long-only:** +$1 equally over Q5, compared with an equal-weighted
  portfolio of the whole universe. Many investors cannot short (or shorting
  is expensive), so this is the practical question: does holding the top
  quintile beat simply holding everything?
- **Costs.** `COST_BPS` per side (default 5 bps for commission and slippage)
  on traded value, with 0 and 10 bps as sensitivity checks. Turnover is the
  sum of |target weight - yesterday's weight after it drifted with prices|.
  Fully replacing a $1 book costs turnover 2 (sell $1, buy $1).
- **Breakeven cost** = average gross return / average turnover: the cost per
  side at which the net return would be zero.
- **Statistics.** Annualized return (mean daily return x 252), volatility,
  Sharpe (mean / std x sqrt(252)), maximum drawdown of the compounded equity
  curve. No risk-free rate is subtracted; this overstates long-only Sharpe
  ratios in years with high interest rates. The benchmark is shown before
  costs; its own rebalancing turnover is reported and is small.
- **Missing prices.** A held stock with no next-day price earns 0 that day.
  It is not dropped in advance, since knowing a price will be missing would
  be look-ahead.
- **Simplifications:** no short-borrow fees, no market impact beyond the flat
  cost, no capacity limits, fills exactly at the open price.

## Publication decay test

The paper was posted in January 2016. We compare each alpha before
(2010-2015) and after (2016-2026), using the 1-day open-to-open rank IC and
the 5 bps backtests. Results: `reports/decay_summary.csv` and the figure below.

![Rolling 1-year rank IC](reports/rolling_ic.png)

Design choices:

- **The pre-period is split** into 2010-2013 (the paper's own sample, per its
  Section 3) and 2014-2015 (before publication, outside the paper's sample).
  An alpha that was strong in 2010-2013 but already weak in 2014-2015 looks
  more like *selection* (the authors published what worked in their sample)
  than like decay caused by publication.
- **Control signal.** A classic 5-day reversal (buy last week's losers),
  documented in academic work since 1990 and not from this paper. If the
  control changes after 2016 as much as the alphas do, the change is more
  likely market-wide.
- **Test of the change.** t-stat of (mean IC after - mean IC before) with
  Newey-West standard errors. With 10 alphas tested, some |t| > 2 is expected
  by chance, so we also apply a Bonferroni threshold (|t| > 2.807 for 10 tests
  at 5%, computed in `run_all.py`).

What a drop after 2016 can and cannot tell us. A lower IC after publication
is *consistent with* investors trading the published formulas away, but the
same pattern could come from:

- **Market regime changes:** 2016-2026 includes the 2020 crash, zero rates
  then fast hikes, and the rise of retail and options-driven trading, all of
  which change how short-term price moves reverse or continue.
- **Lower trading costs and more competition in general:** commission-free
  trading and more systematic funds compete away short-term signals whether
  or not they appear in a paper. Many of these signals were likely known to
  practitioners before 2016 (they were in production at WorldQuant).
- **Selection in the paper:** the authors chose alphas that worked in their
  2010-2013 sample, so some pre-2016 strength is in-sample luck that would
  have faded anyway.
- **Survivorship bias that changes over time:** our universe is today's
  S&P 500, so the earlier years contain more "future winners" that were small
  at the time, while recent years are closer to the real index.

Publication cannot be isolated from these with one market and one date; the
control signal helps but does not prove causation.

## Composite with an out-of-sample test

In sample: 2010 to 2018. Out of sample: 2019 to 2026-11. Results:
`reports/composite_summary.csv` and the figure below.

- **Selection uses in-sample data only.** An alpha is included if its
  2010-2018 mean 1-day rank IC is positive and its annualized ICIR is at least
  0.5 (`SELECT_MIN_ICIR` in `src/config.py`). The project brief said "positive
  net IC"; IC is a before-cost measure, and requiring a positive *net* Sharpe
  would have selected nothing (see the backtest), so the rule is on IC and
  ICIR. A test checks that flipping the sign of every out-of-sample IC does not
  change the selection.
- **Combination.** Each selected alpha is z-scored across stocks each day
  (clipped at +-3 so a few extreme values, e.g. #12's dollar changes on
  expensive stocks, cannot dominate) and the z-scores are averaged. Nothing
  is fitted over time.
- **No sign flipping.** Alphas with negative in-sample IC are dropped, not
  reversed; flipping would be one more choice fitted to the data.
- **Comparison: all 10 alphas, unselected.** If selection adds value, the
  selected composite should beat this out of sample.
- Portfolios and costs are the same as in the backtest section.

![Composite equity curve](reports/composite_equity.png)
