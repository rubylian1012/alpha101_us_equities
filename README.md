# 101 Formulaic Alphas on US Equities: Replication and Publication Decay

Replication of 10 alphas from Kakushadze (2016), "101 Formulaic Alphas"
(arXiv:1601.00991), on current S&P 500 constituents from 2010 to 2026, with a
test of whether they decayed after the paper was published. *Work in progress.*

## Data

| Item | Choice |
|---|---|
| Universe | S&P 500 members as of the snapshot in `universe_sp500.csv` (scraped from Wikipedia). Configurable in `src/config.py` (`UNIVERSE = "tsx"` for the S&P/TSX Composite). |
| Period | 2010-01-01 to 2026-11-30, daily |
| Source | yfinance with `auto_adjust=True`: open/high/low/close adjusted for splits and dividends; volume split-adjusted |
| Storage | Wide DataFrames (index = date, columns = ticker), cached as parquet in `data/` (not committed) |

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
  20 days of history and its 20-day median dollar volume is at least $5M.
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
- **Dividend-adjusted prices** make early-year dollar volumes slightly too
  low, which only matters for the liquidity screen's $5M floor.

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
