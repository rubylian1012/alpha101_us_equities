"""Reproduce every result in the README with one command:

    python run_all.py

Data is downloaded on the first run and cached in data/ afterwards.
"""

import random

import numpy as np
import pandas as pd
from scipy.stats import norm

from src import config
from src.alphas import ALPHA_IDEAS, composite, compute_all, reversal_control
from src.data import ROOT, build_panels, summarize
from src.backtest import backtest_all, backtest_alpha
from src.evaluate import (evaluate_all, forward_returns, ic_difference_t, period_comparison, rank_ic,
                          select_alphas)
from src.plots import equity_curve, quintile_bars, rolling_ic_grid
from src.report import composite_table, results_markdown, summary_table, update_readme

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

    # Stage 6: publication decay
    periods = {"2010-2013": ("2010", "2013"), "2014-2015": ("2014", "2015"),
               "pre 2010-2015": ("2010", "2015"), "post 2016-2026": ("2016", "2026")}
    control = reversal_control(panels).where(panels["universe"])
    fwd1 = forward_returns(panels, 1, "open")
    daily_ic["control"] = rank_ic(control, fwd1)
    bt_at_cost = {k: bt_daily[(k, config.COST_BPS)] for k in alphas}
    bt_at_cost["control"] = backtest_alpha(control, panels, config.COST_BPS, fwd1)

    decay_rows = []
    for k in list(alphas) + ["control"]:
        comp = period_comparison(daily_ic[k], bt_at_cost[k], periods)
        pre, post = daily_ic[k].loc["2010":"2015"], daily_ic[k].loc["2016":"2026"]
        row = {"alpha": k}
        for period in comp.index:
            for col in comp.columns:
                row[f"{col}|{period}"] = comp.loc[period, col]
        row["ic_change_t"] = ic_difference_t(pre, post)
        decay_rows.append(row)
    decay = pd.DataFrame(decay_rows).set_index("alpha")
    decay.to_csv(REPORTS / "decay_summary.csv", float_format="%.6f")

    def view(metric):
        return decay[[f"{metric}|{p}" for p in periods]].rename(columns=lambda c: c.split("|")[1])

    print("\nPUBLICATION DECAY ('control' = 5-day reversal, known since 1990, not from the paper)")
    print("\n  mean rank IC (1-day open-to-open)")
    print(view("mean_ic").assign(change_t_stat=decay["ic_change_t"]).round(4).to_string())
    # Multiple testing: with 10 alphas, some |t| > 2 appear by luck. Bonferroni
    # keeps the chance of ANY false positive at 5% by testing each at 5% / 10.
    n_tests = len(alphas)
    t_crit = norm.ppf(1 - 0.05 / 2 / n_tests)
    changed = decay.loc[list(alphas), "ic_change_t"]
    print(f"\n  Bonferroni critical |t| for {n_tests} tests at 5%: {t_crit:.3f}")
    print(f"  alphas with |change t| > 2:      {list(changed[changed.abs() > 2].index)}")
    print(f"  alphas with |change t| > {t_crit:.2f}:   {list(changed[changed.abs() > t_crit].index)}")

    print("\n  annualized ICIR")
    print(view("icir_ann").round(3).to_string())
    print(f"\n  long-short Sharpe, gross")
    print(view("ls_gross_sharpe").round(3).to_string())
    print(f"\n  long-short Sharpe, net of {config.COST_BPS} bps")
    print(view("ls_net_sharpe").round(3).to_string())
    print(f"\n  long-only information ratio vs equal-weight universe, net of {config.COST_BPS} bps")
    print(view("lo_excess_ir_net").round(3).to_string())

    # Stage 7: composite with an out-of-sample test
    oos_start = str(pd.Timestamp(config.IN_SAMPLE_END) + pd.Timedelta(days=1))[:10]
    selected, is_stats = select_alphas(daily_ic[list(alphas)], config.IN_SAMPLE_END, config.SELECT_MIN_ICIR)
    print(f"\nCOMPOSITE: selection on {config.START[:4]}-{config.IN_SAMPLE_END[:4]} only "
          f"(mean IC > 0 and annualized ICIR >= {config.SELECT_MIN_ICIR})")
    # Out-of-sample IC of each alpha, computed AFTER selection, for reporting only.
    is_stats["oos_mean_ic (not used)"] = daily_ic[list(alphas)].loc[oos_start:].mean()
    print(is_stats.round(4).to_string())
    print(f"  selected: {selected}")

    composites = {"selected": composite(alphas, selected, panels["universe"], config.ZSCORE_CLIP),
                  "all 10": composite(alphas, list(alphas), panels["universe"], config.ZSCORE_CLIP)}
    split = {"in sample": (config.START, config.IN_SAMPLE_END), "out of sample": (oos_start, config.END)}
    comp_rows, comp_bt = [], {}
    for name, sig in composites.items():
        sig = sig.where(panels["universe"])
        ic = rank_ic(sig, fwd1)
        for c in config.COST_BPS_GRID:
            bt = backtest_alpha(sig, panels, c, fwd1)
            comp_bt[(name, c)] = bt
            stats = period_comparison(ic, bt, split)
            for period, r in stats.iterrows():
                comp_rows.append({"composite": name, "cost_bps": c, "period": period, **r.to_dict()})
    comp = pd.DataFrame(comp_rows)
    comp.to_csv(REPORTS / "composite_summary.csv", index=False, float_format="%.6f")

    show = comp[comp["cost_bps"] == config.COST_BPS].set_index(["composite", "period"])
    print(f"\n  signal and portfolio statistics at {config.COST_BPS} bps per side")
    print(show[["mean_ic", "icir_ann", "t_stat_nw", "ls_gross_sharpe", "ls_net_sharpe", "ls_turnover"]]
          .round(4).to_string())
    print()
    print(show[["lo_net_sharpe", "benchmark_sharpe", "lo_excess_ann_return", "lo_excess_ir_net", "lo_turnover"]]
          .round(4).to_string())
    print("\n  net Sharpe by cost, selected composite")
    sel = comp[comp["composite"] == "selected"]
    for col in ["ls_net_sharpe", "lo_net_sharpe", "lo_excess_ir_net"]:
        print(f"\n  {col}")
        print(sel.pivot(index="period", columns="cost_bps", values=col).round(3).to_string())

    bt_sel = comp_bt[("selected", config.COST_BPS)]
    equity_curve(bt_sel["long_only"]["net"], bt_sel["benchmark"], REPORTS / "composite_equity.png",
                 split_date=oos_start, strategy_label="Composite, long-only, net",
                 benchmark_label="Equal-weight universe",
                 title=f"Composite (alphas {', '.join(f'#{k}' for k in selected)}) vs benchmark, "
                       f"net of {config.COST_BPS} bps per side")
    print(f"\nSaved {REPORTS / 'composite_equity.png'}")

    ic_plot = daily_ic.rename(columns=lambda k: "Control: 5-day reversal" if k == "control" else f"Alpha #{k}")
    rolling_ic_grid(ic_plot, REPORTS / "rolling_ic.png")
    print(f"\nSaved {REPORTS / 'rolling_ic.png'}")

    # Stage 8: report. Tables are written from the results above, never by hand.
    quintile_bars(per_alpha, REPORTS / "quintile_returns.png")
    md = results_markdown(ic_table, per_alpha, bt_table, decay, comp, selected, is_stats, config.COST_BPS,
                          ALPHA_IDEAS)
    (REPORTS / "results.md").write_text(md + "\n")
    readme_block = ("### All alphas (full sample 2010-2026)\n\n"
                    + summary_table(ic_table, per_alpha, bt_table, decay, config.COST_BPS, ALPHA_IDEAS)
                    + "\n\n### Composite: selected on 2010-2018, tested on 2019-2026\n\n"
                    + f"Selected alphas: {', '.join(f'#{k}' for k in selected)}. "
                    + "\"all 10\" averages every alpha with no selection.\n\n"
                    + composite_table(comp, config.COST_BPS))
    update_readme(ROOT / "README.md", readme_block)
    print(f"Saved {REPORTS / 'quintile_returns.png'}, {REPORTS / 'results.md'}; README tables updated")


if __name__ == "__main__":
    main()
