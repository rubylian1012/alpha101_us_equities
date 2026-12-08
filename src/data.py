"""Download and clean daily OHLCV data for the configured universe.

Output: wide DataFrames (index = trading date, columns = ticker), cached as
parquet in data/clean/<universe>/.

Prices come from yfinance with auto_adjust=True: open/high/low/close are
adjusted for splits AND dividends, and volume is split adjusted (checked on
AAPL's 7-for-1 split, 2014-06-09: no jump in price or volume).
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
PANEL_NAMES = FIELDS + ["vwap", "universe"]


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

    Returns the list of tickers that came back with no data at all.
    """
    end_exclusive = (pd.Timestamp(config.END) + pd.Timedelta(days=1)).strftime("%Y-%m-%d")
    df = yf.download(tickers, start=config.START, end=end_exclusive, auto_adjust=True,
                     group_by="ticker", progress=False, threads=True)
    failed = []
    for t in tickers:
        sub = df[t] if t in df.columns.get_level_values(0) else pd.DataFrame()
        sub = sub.dropna(how="all")
        if sub.empty:
            failed.append(t)   # not cached, so a rerun will try again
            continue
        sub = sub.rename(columns=str.lower)[FIELDS]
        sub.index.name = "date"
        sub.to_parquet(RAW_DIR / f"{t}.parquet")
    return failed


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

    p = {}
    for f in FIELDS:
        p[f] = pd.DataFrame({t: raw[t][f] for t in ok}).sort_index()
    # Keep only dates on which at least one stock traded (drops any empty rows).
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

    p["universe"] = tradable_universe(p["close"], p["volume"])

    CLEAN_DIR.mkdir(parents=True, exist_ok=True)
    for n in PANEL_NAMES:
        p[n].to_parquet(CLEAN_DIR / f"{n}.parquet")
    p["_n_cleaned"] = n_cleaned
    return p, failed


def tradable_universe(close, volume):
    """Boolean panel: which stocks can be traded on day t (uses data up to t only).

    Dollar volume uses adjusted prices, so it is slightly understated in early
    years for dividend payers; for S&P 500 stocks the $5M floor is far below
    normal trading, so this only bites on new or very thin listings.
    """
    history = close.notna().cumsum()
    dollar_vol = (close * volume).rolling(20, min_periods=config.MIN_HISTORY_DAYS).median()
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
