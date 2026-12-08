"""Figures for the README (static PNGs, matplotlib)."""

import matplotlib
import matplotlib.ticker

matplotlib.use("Agg")  # no screen needed
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# Colors: one data hue, everything else neutral so the data stands out.
SURFACE = "#fcfcfb"
TEXT = "#0b0b0b"
TEXT_2 = "#52514e"
GRID = "#e6e5e0"
SERIES = "#2a78d6"
SERIES_2 = "#eb6834"
SHADE = "#efeee9"


def _style(ax):
    ax.set_facecolor(SURFACE)
    ax.set_axisbelow(True)   # gridlines behind the data
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.tick_params(which="both", colors=TEXT_2, labelsize=8, length=0)
    for side in ["top", "right", "left"]:
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(GRID)


def rolling_ic_grid(daily_ic, path, publication="2016-01-01", paper_sample=("2010-01-04", "2013-12-31"),
                    window=252):
    """Small multiples: 1-year rolling mean of the daily rank IC, one panel per signal.

    daily_ic: DataFrame, one column per signal (column name is the panel title).
    """
    rolling = daily_ic.rolling(window, min_periods=int(window * 0.8)).mean()
    n = rolling.shape[1]
    ncols = 3
    nrows = int(np.ceil(n / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(12, 2.4 * nrows), sharex=True, sharey=True)
    fig.patch.set_facecolor(SURFACE)
    axes = axes.ravel()
    pub = pd.Timestamp(publication)
    for ax, name in zip(axes, rolling.columns):
        _style(ax)
        ax.axvspan(pd.Timestamp(paper_sample[0]), pd.Timestamp(paper_sample[1]), color=SHADE, linewidth=0)
        ax.axhline(0, color=TEXT_2, linewidth=0.8)
        ax.axvline(pub, color=TEXT_2, linewidth=1, linestyle=(0, (4, 3)))
        ax.plot(rolling.index, rolling[name], color=SERIES, linewidth=1.6)
        ax.set_title(str(name), loc="left", fontsize=10, color=TEXT, fontweight="bold")
    for i in range(n, len(axes)):
        axes[i].set_visible(False)
        axes[i - ncols].xaxis.set_tick_params(labelbottom=True)   # the panel above needs year labels
    # Explain the reference marks once, on the first panel.
    first = axes[0]
    ymax = first.get_ylim()[1]
    first.text(pd.Timestamp(paper_sample[0]), ymax, " paper's data", fontsize=7, color=TEXT_2, va="top")
    first.text(pub, ymax, " published", fontsize=7, color=TEXT_2, va="top")
    fig.text(0.01, 0.985, "Rolling 1-year mean rank IC (1-day, open-to-open)", ha="left", va="top",
             fontsize=13, color=TEXT, fontweight="bold")
    fig.text(0.01, 0.958, "Shaded: 2010-2013, the paper's own sample.  Dashed line: publication, January 2016.  "
             "Above 0 = the signal predicted returns in the right direction.",
             fontsize=8.5, color=TEXT_2, ha="left", va="top")
    fig.tight_layout(rect=(0, 0, 1, 0.945))
    fig.savefig(path, dpi=150, facecolor=SURFACE)
    plt.close(fig)


def equity_curve(strategy, benchmark, path, split_date, strategy_label, benchmark_label, title):
    """Growth of $1 (log scale) for a strategy and its benchmark, plus their ratio.

    Two panels sharing the x-axis, each with its own single y-scale:
      top:    growth of $1 for both portfolios
      bottom: strategy / benchmark (above 1 = the strategy is ahead)
    """
    both = pd.concat([strategy, benchmark], axis=1, keys=["s", "b"]).dropna()
    growth = (1 + both).cumprod()
    ratio = growth["s"] / growth["b"]
    split = pd.Timestamp(split_date)

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(11, 6.5), sharex=True,
                                   gridspec_kw={"height_ratios": [2.2, 1]})
    fig.patch.set_facecolor(SURFACE)
    for ax in (ax1, ax2):
        _style(ax)
        ax.axvline(split, color=TEXT_2, linewidth=1, linestyle=(0, (4, 3)))

    ax1.plot(growth.index, growth["b"], color=TEXT_2, linewidth=1.4)
    ax1.plot(growth.index, growth["s"], color=SERIES, linewidth=2)
    ax1.set_yscale("log")
    ax1.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"${v:g}"))
    ax1.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    # Direct labels at the right end instead of a legend box.
    end = growth.index[-1]
    for col, label, color in [("s", strategy_label, SERIES), ("b", benchmark_label, TEXT_2)]:
        ax1.annotate(f"{label}  ${growth[col].iloc[-1]:.2f}", (end, growth[col].iloc[-1]),
                     xytext=(6, 0), textcoords="offset points", va="center", fontsize=9, color=TEXT)
    ymax = ax1.get_ylim()[1]
    ax1.text(split, ymax, "  out of sample →", fontsize=8, color=TEXT_2, va="top")
    ax1.text(split, ymax, "← in sample  ", fontsize=8, color=TEXT_2, va="top", ha="right")
    ax1.set_ylabel("Growth of $1 (log scale)", fontsize=9, color=TEXT_2)

    ax2.axhline(1, color=TEXT_2, linewidth=0.8)
    ax2.plot(ratio.index, ratio, color=SERIES, linewidth=1.6)
    ax2.set_ylabel("Strategy / benchmark", fontsize=9, color=TEXT_2)

    fig.text(0.01, 0.985, title, ha="left", va="top", fontsize=13, color=TEXT, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 0.86, 0.95))
    fig.savefig(path, dpi=150, facecolor=SURFACE)
    plt.close(fig)


def quintile_bars(per_alpha, path):
    """Small multiples: mean next-day (open-to-open) return of each quintile, in bps.

    One panel per alpha, shared y-axis starting at 0. The dashed line is the
    average of the five quintiles, so you can see which groups beat the average.
    """
    q = per_alpha[["q1", "q2", "q3", "q4", "q5"]].astype(float) * 1e4
    n = len(q)
    ncols = 5
    nrows = int(np.ceil(n / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(13, 2.9 * nrows), sharey=True)
    fig.patch.set_facecolor(SURFACE)
    axes = axes.ravel()
    x = np.arange(1, 6)
    for ax, (alpha, row) in zip(axes, q.iterrows()):
        _style(ax)
        ax.bar(x, row.values, width=0.8, color=SERIES, edgecolor=SURFACE, linewidth=2)
        ax.axhline(row.mean(), color=TEXT_2, linewidth=1, linestyle=(0, (4, 3)))
        ax.set_xticks(x, [f"Q{i}" for i in x])
        # Same number as the tables: the average of the daily Q5 - Q1 spread.
        spread = float(per_alpha.loc[alpha, "ls_spread"]) * 1e4
        ax.set_title(f"Alpha #{alpha}", loc="left", fontsize=10, color=TEXT, fontweight="bold")
        ax.text(0.02, 0.97, f"Q5-Q1: {spread:+.2f} bps/day", transform=ax.transAxes, fontsize=8,
                color=TEXT_2, va="top")
    for ax in axes[n:]:
        ax.set_visible(False)
    axes[0].set_ylabel("Mean daily return (bps)", fontsize=9, color=TEXT_2)
    axes[ncols].set_ylabel("Mean daily return (bps)", fontsize=9, color=TEXT_2)
    fig.text(0.01, 0.985, "Next-day return by signal quintile (open-to-open, before costs)", ha="left",
             va="top", fontsize=13, color=TEXT, fontweight="bold")
    fig.text(0.01, 0.93, "Q1 = lowest signal, Q5 = highest. Dashed line: average of the five quintiles. "
             "A working alpha rises from Q1 to Q5.", ha="left", va="top", fontsize=8.5, color=TEXT_2)
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    fig.savefig(path, dpi=150, facecolor=SURFACE)
    plt.close(fig)
