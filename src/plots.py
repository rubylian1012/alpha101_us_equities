"""Figures for the README (static PNGs, matplotlib)."""

import matplotlib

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
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.tick_params(colors=TEXT_2, labelsize=8, length=0)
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
