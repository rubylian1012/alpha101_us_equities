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
from src.backtest import backtest_all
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

    # Stage 5: backtest with costs
    bt_table, bt_daily = backtest_all(alphas, panels, config.COST_BPS_GRID)
    bt_table.to_csv(REPORTS / "backtest_summary.csv", index=False, float_format="%.6f")
    main_cost = bt_table[bt_table["cost_bps"] == config.COST_BPS].set_index("alpha")

    print(f"\nBACKTEST, full sample, {config.COST_BPS} bps per side")
    for side in ["long_short", "long_only"]:
        cols = {f"{side}_gross_ann_return": "gross_ret", f"{side}_net_ann_return": "net_ret",
                f"{side}_net_ann_vol": "net_vol", f"{side}_gross_sharpe": "gross_SR",
                f"{side}_net_sharpe": "net_SR", f"{side}_net_max_dd": "net_maxDD",
                f"{side}_turnover": "turnover", f"{side}_breakeven_bps": "breakeven_bps"}
        print(f"\n  {side}")
        print(main_cost[list(cols)].rename(columns=cols).round(3).to_string())

    print("\n  long_only vs equal-weight universe (net)")
    print(main_cost[["long_only_excess_ann_return", "long_only_tracking_error", "long_only_info_ratio"]]
          .rename(columns=lambda c: c.replace("long_only_", "")).round(3).to_string())
    b = main_cost.iloc[0]
    print(f"\n  equal-weight universe benchmark: ann_return {b['benchmark_ann_return']:.3f}, "
          f"ann_vol {b['benchmark_ann_vol']:.3f}, sharpe {b['benchmark_sharpe']:.3f}, max_dd {b['benchmark_max_dd']:.3f}, "
          f"daily turnover {b['benchmark_turnover']:.4f}")

    print("\nNET SHARPE by cost (bps per side)")
    for side in ["long_short", "long_only"]:
        print(f"\n  {side}")
        print(bt_table.pivot(index="alpha", columns="cost_bps", values=f"{side}_net_sharpe").round(3).to_string())


if __name__ == "__main__":
    main()
