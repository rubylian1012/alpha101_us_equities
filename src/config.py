"""All project settings in one place: universe, dates, costs.

To run the whole pipeline on Canadian stocks, change UNIVERSE to "tsx".
"""

# ---------------------------------------------------------------- universe
# Each universe says where to find the constituent list (a Wikipedia table)
# and how to turn the listed symbol into a Yahoo Finance ticker.
UNIVERSES = {
    "sp500": {
        "name": "S&P 500",
        "wiki_url": "https://en.wikipedia.org/wiki/List_of_S%26P_500_companies",
        "table_index": 0,         # first table on the page
        "symbol_column": "Symbol",
        "yahoo_suffix": "",       # US tickers have no suffix
    },
    "tsx": {
        "name": "S&P/TSX Composite",
        "wiki_url": "https://en.wikipedia.org/wiki/S%26P/TSX_Composite_Index",
        "table_index": 3,         # the constituents table on that page
        "symbol_column": "Ticker",
        "yahoo_suffix": ".TO",    # Toronto Stock Exchange tickers end in .TO
    },
}
UNIVERSE = "sp500"

# ---------------------------------------------------------------- dates
START = "2010-01-01"
END = "2026-11-30"              # inclusive
PUBLICATION_DATE = "2016-01-01"  # paper posted on arXiv in January 2016
IN_SAMPLE_END = "2018-12-31"     # composite: in sample 2010-2018, out of sample after

# ---------------------------------------------------------------- download
BATCH_SIZE = 50                  # tickers per yfinance request

# ---------------------------------------------------------------- cleaning
# Data errors found by inspecting large overnight gaps (see README).
# Bars in [start, end] are set to NaN.
MANUAL_EXCLUSIONS = {
    "sp500": [
        # Fortive spin-off: Yahoo did not adjust older prices, so the series
        # shows a fake +55% jump at the open on 2016-07-05.
        ("DHR", "2010-01-01", "2016-07-04"),
        # Arconic split day: open printed at the high (+25%) on low volume,
        # while close-to-close was +7%. A bad print.
        ("HWM", "2020-04-01", "2020-04-01"),
    ],
    "tsx": [],
}

# Tradable universe on day t: the stock needs at least MIN_HISTORY_DAYS of
# data and a 20-day median dollar volume of at least MIN_DOLLAR_VOLUME.
# This removes new listings and thin "when-issued" trading before a spin-off.
MIN_HISTORY_DAYS = 20
MIN_DOLLAR_VOLUME = 5e6

# ---------------------------------------------------------------- costs
COST_BPS = 5                     # per side, commission + slippage, in basis points
COST_BPS_GRID = [0, 5, 10]       # sensitivity analysis

# ---------------------------------------------------------------- misc
SEED = 42

# ---------------------------------------------------------------- composite (Stage 7)
# An alpha enters the composite if, IN SAMPLE ONLY, its mean 1-day rank IC is
# positive and its annualized ICIR is at least this value.
SELECT_MIN_ICIR = 0.5
ZSCORE_CLIP = 3.0                # clip cross-sectional z-scores at +-3 to limit outliers
