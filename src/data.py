"""Download and clean daily OHLCV data for the configured universe.

Output: wide DataFrames (index = trading date, columns = ticker), cached as
parquet in data/clean/<universe>/.

Two kinds of prices, for two kinds of operations:

* ADJUSTED prices (open/high/low/close/vwap panels): adjusted for splits and
  dividends, volume adjusted for splits. Use these for anything that compares
  a stock with its own past (returns, delta, ts_corr...). Without adjustment a
  2-for-1 split would look like a 50% crash.

* POINT-IN-TIME (as-traded) prices: what the price actually was on that day.
  Use these when comparing price LEVELS across stocks on one day (rank(close)).
  Adjusted prices would leak the future here: NVDA's adjusted 2012 price is
  $0.27 only because it split 4-for-1 in 2021 and 10-for-1 in 2024, so in 2012
  it would wrongly rank as the cheapest stock in the index.

  as-traded price  = adjusted price  * price_factor
  as-traded volume = adjusted volume / split_factor

How we get them from Yahoo (checked on AAPL, 2014-06-05): Yahoo's "Close" is
split-adjusted ($23.12) and "Adj Close" is split- and dividend-adjusted. The
as-traded close is Close times the product of all splits AFTER that day:
23.12 * 7 (2014) * 4 (2020) = $647, the real close.
"""

import io
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import requests
import yfinance as yf

from src import config

ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT / "data" / "raw" / config.UNIVERSE      # one parquet per ticker
CLEAN_DIR = ROOT / "data" / "clean" / config.UNIVERSE  # one parquet per field
# Snapshot of the constituent list. Committed to git, so results stay
# reproducible after the index changes.
UNIVERSE_FILE = ROOT / f"universe_{config.UNIVERSE}.csv"

FIELDS = ["open", "high", "low", "close", "volume"]
PANEL_NAMES = FIELDS + ["vwap", "price_factor", "split_factor", "universe"]
RAW_COLUMNS = ["open", "high", "low", "close", "adj_close", "volume", "splits"]


# ---------------------------------------------------------------- universe

def to_yahoo(symbol, suffix):
    """Wikipedia symbol -> Yahoo ticker. Yahoo uses '-' for share classes: BRK.B -> BRK-B."""
    return symbol.strip().replace(".", "-") + suffix


def get_constituents():
    """Current index members as Yahoo tickers (cached in UNIVERSE_FILE)."""
    if not UNIVERSE_FILE.exists():
        u = config.UNIVERSES[config.UNIVERSE]
        # Wikipedia rejects requests without a browser-like User-Agent.
        html = requests.get(u["wiki_url"], headers={"User-Agent": "Mozilla/5.0"}, timeout=30).text
        table = pd.read_html(io.StringIO(html))[u["table_index"]]
        out = pd.DataFrame({"symbol": table[u["symbol_column"]].astype(str)})
        out["ticker"] = [to_yahoo(s, u["yahoo_suffix"]) for s in out["symbol"]]
        out["snapshot_date"] = date.today().isoformat()
        out.to_csv(UNIVERSE_FILE, index=False)
    return sorted(pd.read_csv(UNIVERSE_FILE)["ticker"].unique().tolist())


# ---------------------------------------------------------------- download

def download_batch(tickers):
    """Download one batch with yfinance and cache each ticker separately.

    We download UNADJUSTED bars plus split events (actions=True) and do the
    adjustment ourselves. We download up to today, not just to END: Yahoo
    adjusts history for every split up to today, so we need those splits too
    to undo the adjustment. Data after END is dropped in build_panels().

    Returns the list of tickers that came back with no data at all.
    """
    df = yf.download(tickers, start=config.START, auto_adjust=False, actions=True,
                     group_by="ticker", progress=False, threads=True)
    failed = []
    for t in tickers:
        sub = df[t] if t in df.columns.get_level_values(0) else pd.DataFrame()
        sub = sub.dropna(subset=["Close"])
        if sub.empty:
            failed.append(t)   # not cached, so a rerun will try again
            continue
        sub = sub.rename(columns={"Open": "open", "High": "high", "Low": "low", "Close": "close",
                                  "Adj Close": "adj_close", "Volume": "volume",
                                  "Stock Splits": "splits"})[RAW_COLUMNS]
        sub.index.name = "date"
        sub.to_parquet(RAW_DIR / f"{t}.parquet")
    return failed


def future_split_factor(splits):
    """For each day t: product of all split ratios strictly AFTER t (1 if none).

    Yahoo records a split on its ex-date, the first day the price trades
    post-split, so that day's price is already in post-split units.
    """
    ratio = splits.fillna(0).replace(0, 1.0)            # 0 means "no split that day"
    including_today = ratio[::-1].cumprod()[::-1]        # product over dates >= t
    return including_today / ratio                       # product over dates > t


def download_all(tickers):
    """Download every ticker not already cached, in batches. Returns failed tickers."""
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    todo = [t for t in tickers if not (RAW_DIR / f"{t}.parquet").exists()]
    print(f"{len(tickers)} tickers, {len(tickers) - len(todo)} cached, {len(todo)} to download")
    failed = []
    for i in range(0, len(todo), config.BATCH_SIZE):
        batch = todo[i:i + config.BATCH_SIZE]
        failed += download_batch(batch)
        print(f"  downloaded {min(i + config.BATCH_SIZE, len(todo))}/{len(todo)}")
    if failed:  # one retry, one ticker at a time
        failed = [t for t in failed if download_batch([t])]
    return failed


# ---------------------------------------------------------------- clean

def build_panels(force=False):
    """Download (if needed) and build the clean wide panels. Returns (panels, failed)."""
    if not force and all((CLEAN_DIR / f"{n}.parquet").exists() for n in PANEL_NAMES):
        return load_panels(), []

    tickers = get_constituents()
    failed = download_all(tickers)
    ok = [t for t in tickers if (RAW_DIR / f"{t}.parquet").exists()]
    raw = {t: pd.read_parquet(RAW_DIR / f"{t}.parquet") for t in ok}

    def wide(field):
        return pd.DataFrame({t: raw[t][field] for t in ok}).sort_index()

    # Adjustment factors, computed on the full download (including any splits
    # after END) before cutting the sample at END.
    split_factor = pd.DataFrame({t: future_split_factor(raw[t]["splits"]) for t in ok}).sort_index()
    div_factor = wide("adj_close") / wide("close")   # Yahoo's dividend adjustment (<= 1)

    p = {}
    for f in ["open", "high", "low", "close"]:
        p[f] = wide(f) * div_factor        # split-adjusted * dividend factor = fully adjusted
    p["volume"] = wide("volume")           # Yahoo volume is already split-adjusted
    # Factor that turns a fully adjusted price back into the as-traded price.
    p["price_factor"] = split_factor / div_factor
    p["split_factor"] = split_factor

    # Keep dates in [START, END] on which at least one stock traded.
    p = {f: df.loc[config.START:config.END] for f, df in p.items()}
    days = p["close"].dropna(how="all").index
    p = {f: df.loc[days] for f, df in p.items()}

    # A stock-day is unusable if the price is missing or non-positive, the bar is
    # inconsistent (high < low), or nothing traded (volume 0, e.g. a halt).
    # Mark the whole bar NaN. We never fill with zeros or forward-fill prices:
    # a stale price would create fake zero returns.
    bad = (p["close"].isna() | (p["close"] <= 0) | (p["open"] <= 0) | (p["low"] <= 0)
           | (p["high"] < p["low"]) | (p["volume"] <= 0) | p["volume"].isna())
    n_cleaned = int((bad & p["close"].notna()).sum().sum())  # bars that had a price
    for f in FIELDS:
        p[f] = p[f].mask(bad)

    # Known data errors found by inspection (listed with reasons in config.py).
    for ticker, start, end in config.MANUAL_EXCLUSIONS[config.UNIVERSE]:
        if ticker in p["close"].columns:
            for f in FIELDS:
                p[f].loc[start:end, ticker] = np.nan

    # yfinance has no traded amount, so the true vwap (amount / volume) is not
    # available. We use the typical price as a proxy (see README).
    p["vwap"] = (p["high"] + p["low"] + p["close"]) / 3

    # Liquidity screen on true dollar volume: as-traded price * as-traded shares.
    dollar_volume = (p["close"] * p["price_factor"]) * (p["volume"] / p["split_factor"])
    p["universe"] = tradable_universe(p["close"], dollar_volume)

    CLEAN_DIR.mkdir(parents=True, exist_ok=True)
    for n in PANEL_NAMES:
        p[n].to_parquet(CLEAN_DIR / f"{n}.parquet")
    p["_n_cleaned"] = n_cleaned
    return p, failed


def tradable_universe(close, dollar_volume):
    """Boolean panel: which stocks can be traded on day t (uses data up to t only)."""
    history = close.notna().cumsum()
    dollar_vol = dollar_volume.rolling(20, min_periods=config.MIN_HISTORY_DAYS).median()
    return close.notna() & (history >= config.MIN_HISTORY_DAYS) & (dollar_vol >= config.MIN_DOLLAR_VOLUME)


def load_panels():
    """Load cached clean panels."""
    return {n: pd.read_parquet(CLEAN_DIR / f"{n}.parquet") for n in PANEL_NAMES}


# ---------------------------------------------------------------- summary

def summarize(p, failed):
    """Print a data summary and sanity checks. Every number is computed here."""
    close = p["close"]
    listed = close.notna().cummax()      # True from a ticker's first valid day on
    n_cells = close.size
    pre = (~listed).sum().sum()
    gaps = (listed & close.isna()).sum().sum()
    first_day = close.apply(lambda s: s.first_valid_index())
    late = (first_day > close.index[0]).sum()

    print("=" * 62)
    print(f"DATA SUMMARY ({config.UNIVERSES[config.UNIVERSE]['name']})")
    print("=" * 62)
    print(f"Tickers in universe file:   {len(get_constituents())}")
    print(f"Tickers with data:          {close.shape[1]}")
    print(f"Tickers failed to download: {len(failed)} {failed}")
    print(f"Date range:                 {close.index[0].date()} to {close.index[-1].date()}")
    print(f"Trading days:               {close.shape[0]}")
    print(f"Missing close values:       {(pre + gaps) / n_cells:.2%} of {n_cells:,} ticker-days")
    print(f"  - before first trade:     {pre / n_cells:.2%}  ({late} tickers start after {close.index[0].date()})")
    print(f"  - gaps after first trade: {gaps / n_cells:.2%}")
    if "_n_cleaned" in p:
        print(f"Bars set to NaN by cleaning (bad price or zero volume): {p['_n_cleaned']:,}")

    # How much history do the late starters have?
    years = (close.index[-1] - first_day).dt.days / 365.25
    print(f"Tickers with < 3 years of data: {(years < 3).sum()}")

    uni = p["universe"]
    size = uni.sum(axis=1)
    print(f"Tradable universe size:     min {size.min()}, median {int(size.median())}, max {size.max()} stocks/day")
    print(f"Ticker-days with data but outside universe: {int((close.notna() & ~uni).sum().sum()):,}")

    # Sanity: extreme moves usually mean a data error. We list them so each one
    # can be checked by hand (most are real news: earnings, trials, bankruptcies).
    ret = close.pct_change(fill_method=None)
    gap = p["open"] / close.shift(1) - 1
    for name, x in [("close-to-close", ret), ("overnight gap", gap)]:
        big = x.where(x.abs() > 0.5).stack().dropna()
        print(f"|{name} return| > 50%: {len(big)} ticker-days")
        print("  ", [(d.date(), t, round(r, 3)) for (d, t), r in big.items()])
    print("=" * 62)


if __name__ == "__main__":
    panels, failed = build_panels(force=True)
    summarize(panels, failed)
