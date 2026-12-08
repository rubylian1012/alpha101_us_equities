"""Reproduce every result in the README with one command:

    python run_all.py

Data is downloaded on the first run and cached in data/ afterwards.
"""

import random

import numpy as np
import pandas as pd

from src import config
from src.alphas import compute_all
from src.data import ROOT, build_panels, summarize
from src.evaluate import evaluate_all

REPORTS = ROOT / "reports"


def main():
    random.seed(config.SEED)
    np.random.seed(config.SEED)
    REPORTS.mkdir(exist_ok=True)
    pd.set_option("display.width", 200)

    # Stage 1: data
    panels, failed = build_panels()
    summarize(panels, failed)

    # Stage 3: alphas
    alphas = compute_all(panels)

    # Stage 4: evaluation
    ic_table, per_alpha, daily_ic = evaluate_all(alphas, panels)
    ic_table.to_csv(REPORTS / "ic_summary.csv", index=False, float_format="%.6f")
    per_alpha.to_csv(REPORTS / "quintiles_turnover.csv", float_format="%.6f")

    primary = ic_table[(ic_table["return"] == "open")].pivot(index="alpha", columns="horizon")
    print("\nRANK IC, open-to-open forward returns (primary)")
    cols = ["mean_ic", "icir_ann", "t_stat", "t_stat_nw", "pct_positive"]
    for h in [1, 5, 10]:
        print(f"\n  horizon {h} day(s)")
        print(primary.xs(h, axis=1, level="horizon")[cols + ["ic_std"]].round(4).to_string())

    cc = ic_table[(ic_table["return"] == "close") & (ic_table["horizon"] == 1)].set_index("alpha")
    oo = ic_table[(ic_table["return"] == "open") & (ic_table["horizon"] == 1)].set_index("alpha")
    print("\nOpen-to-open vs close-to-close (1 day)")
    print(pd.DataFrame({"ic_open": oo["mean_ic"], "ic_close": cc["mean_ic"],
                        "t_nw_open": oo["t_stat_nw"], "t_nw_close": cc["t_stat_nw"]}).round(4).to_string())

    print("\nQUINTILES (mean daily open-to-open return, 1 day) and TURNOVER")
    q = per_alpha.copy()
    for c in ["q1", "q2", "q3", "q4", "q5", "ls_spread", "ls_spread_cc"]:
        q[c] = q[c] * 1e4   # in basis points
    print(q.round(2).rename(columns=lambda c: c + ("_bps" if c.startswith(("q", "ls_spread")) and c != "ls_spread_t" else "")).to_string())


if __name__ == "__main__":
    main()
