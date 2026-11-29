"""Run the whole study: data -> walk-forward (static vs Kalman) -> baselines ->
market regimes -> robustness -> charts. Everything lands in results/.

    .venv/bin/python run_all.py
"""
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.ticker
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from statsmodels.tsa.stattools import coint

from pairs.config import Config
from pairs.data import BENCHMARK, candidate_pairs, load_prices, universe_tickers
from pairs.hedge import kalman, ols
from pairs.metrics import max_drawdown, sharpe, summarize
from pairs.walkforward import METHODS, build_windows, run_walkforward

ROOT = Path(__file__).parent
OUT = ROOT / "results"
OUT.mkdir(exist_ok=True)

# chart palette (validated default categorical slots + neutral ink)
C = {"kalman": "#2a78d6", "static": "#eb6834", "SPY": "#8b8a86",
     "ink": "#0b0b0b", "ink2": "#52514e", "grid": "#e4e3df", "bg": "#fcfcfb"}
LABEL = {"static": "Static hedge (OLS)", "kalman": "Kalman hedge"}
plt.rcParams.update({
    "figure.facecolor": C["bg"], "axes.facecolor": C["bg"], "savefig.facecolor": C["bg"],
    "axes.edgecolor": C["grid"], "axes.labelcolor": C["ink2"], "xtick.color": C["ink2"],
    "ytick.color": C["ink2"], "axes.grid": True, "grid.color": C["grid"],
    "grid.linewidth": 0.6, "axes.spines.top": False, "axes.spines.right": False,
    "font.size": 10, "axes.titlesize": 12, "axes.titleweight": "bold",
    "axes.titlecolor": C["ink"], "legend.frameon": False, "lines.linewidth": 2,
})

REGIMES = {
    "2008 crisis (Sep 08 - Mar 09)": ("2008-09-01", "2009-03-31"),
    "Euro crisis (Jul - Oct 2011)": ("2011-07-01", "2011-10-31"),
    "COVID crash (Feb 19 - Apr 30 2020)": ("2020-02-19", "2020-04-30"),
    "2022 rate shock (full year)": ("2022-01-01", "2022-12-31"),
}


def stats_table(results, prices, spy):
    rows = {}
    for name, r in results.items():
        rows[name] = summarize(r["net"], r["trades"], r["traded"], 0 + CFG.max_pairs,
                               r["in_market"], spy)
        rows[name + " (before costs)"] = summarize(r["gross"], benchmark=spy)
    return pd.DataFrame(rows).T


def fmt(df, pct=(), dec=2):
    out = df.copy().astype(object)
    for c in df.columns:
        if c in pct:
            out[c] = df[c].map(lambda v: "" if pd.isna(v) else f"{v:.1%}")
        else:
            out[c] = df[c].map(lambda v: "" if pd.isna(v) else
                               (f"{v:,.0f}" if abs(v) >= 1000 else f"{v:.{dec}f}"))
    return out.to_markdown()


def main():
    t0 = time.time()
    global CFG
    CFG = Config()
    prices = load_prices(CFG.start, CFG.end, ROOT / "data" / "prices.csv")
    print(f"prices: {prices.index[0].date()} -> {prices.index[-1].date()}, "
          f"{len(prices)} days, {prices.shape[1]} tickers")

    windows = build_windows(prices, CFG)
    print(f"{len(windows)} walk-forward windows built ({time.time()-t0:.0f}s)")

    # ---------------- main walk-forward ----------------
    res = {m: run_walkforward(prices, windows, m, CFG) for m in METHODS}
    oos = res["static"]["net"].index
    spy = prices[BENCHMARK].pct_change().reindex(oos)
    ew = prices[universe_tickers()].pct_change().mean(axis=1).reindex(oos)
    for m in METHODS:
        res[m]["trades"].to_csv(OUT / f"trades_{m}.csv", index=False)
        res[m]["log"].to_csv(OUT / f"windows_{m}.csv", index=False)

    main_tbl = stats_table({LABEL[m]: res[m] for m in METHODS}, prices, spy)
    for name, r in [("Buy & hold SPY", spy), ("Equal-weight universe, long only", ew)]:
        main_tbl.loc[name] = pd.Series(summarize(r, benchmark=spy))
    main_tbl.to_csv(OUT / "summary_metrics.csv")

    # ---------------- selection diagnostics ----------------
    tested = pd.concat([w.tested.assign(window=w.k) for w in windows])
    n_tests = len(tested) * 2                               # both orderings per pair
    n_pass = int((tested.pvalue < CFG.pvalue_threshold).sum())
    n_bonf = int((tested.pvalue < CFG.pvalue_threshold / n_tests * len(windows)).sum())
    n_traded = sum(len(w.chosen) for w in windows)
    persist = []
    for w in windows:
        span = prices.iloc[w.fe:w.te]
        for p in w.chosen:
            persist.append(coint(span[p["y"]].values, span[p["x"]].values)[1])
    persist = np.array(persist)
    sel_counts = pd.Series([f"{p['y']}/{p['x']}" for w in windows for p in w.chosen]).value_counts()
    groups = pd.Series([p["group"] for w in windows for p in w.chosen]).value_counts()

    # ---------------- regimes ----------------
    allr = {LABEL["static"]: res["static"]["net"], LABEL["kalman"]: res["kalman"]["net"],
            "SPY": spy}
    reg = {}
    for name, (a, b) in REGIMES.items():
        reg[name] = {k: float((1 + v.loc[a:b]).prod() - 1) for k, v in allr.items()}
    reg = pd.DataFrame(reg).T
    yearly = pd.DataFrame({k: v.groupby(v.index.year).apply(lambda r: (1 + r).prod() - 1)
                           for k, v in allr.items()})
    yearly_sharpe = pd.DataFrame({k: v.groupby(v.index.year).apply(sharpe)
                                  for k, v in allr.items() if k != "SPY"})
    yearly.to_csv(OUT / "yearly_returns.csv")

    # ---------------- robustness ----------------
    print(f"main runs done ({time.time()-t0:.0f}s); robustness ...")
    entries, lookbacks = (1.0, 1.5, 2.0, 2.5, 3.0), (10, 20, 40, 60, 90)
    grid = {}
    for m in METHODS:
        g = pd.DataFrame(index=pd.Index(entries, name="entry z"),
                         columns=pd.Index(lookbacks, name="lookback"), dtype=float)
        for e in entries:
            for L in lookbacks:
                r = run_walkforward(prices, windows, m, CFG,
                                    fixed_params=(e, L, 1e-4 if m == "kalman" else None))
                g.loc[e, L] = sharpe(r["net"])
        grid[m] = g
        g.to_csv(OUT / f"robustness_grid_{m}.csv")

    costs = (0, 2, 5, 10, 20, 40)
    cost_curve = pd.DataFrame(index=pd.Index(costs, name="cost per side (bps)"), columns=METHODS,
                              dtype=float)
    for c in costs:
        cfg_c = CFG.with_(cost_bps=c, slippage_bps=0)
        for m in METHODS:
            cost_curve.loc[c, m] = sharpe(run_walkforward(prices, windows, m, cfg_c)["net"])
    cost_curve.to_csv(OUT / "robustness_costs.csv")

    deltas = (1e-6, 1e-5, 1e-4, 1e-3, 1e-2)
    delta_rows = {}
    for dlt in deltas:
        r = run_walkforward(prices, windows, "kalman", CFG, fixed_params=(2.0, 40, dlt))
        delta_rows[f"{dlt:g}"] = summarize(r["net"], r["trades"], r["traded"], CFG.max_pairs)
    st = run_walkforward(prices, windows, "static", CFG, fixed_params=(2.0, 40, None))
    delta_rows["static (reference)"] = summarize(st["net"], st["trades"], st["traded"],
                                                 CFG.max_pairs)
    delta_tbl = pd.DataFrame(delta_rows).T
    delta_tbl.index.name = "Kalman delta"
    delta_tbl.to_csv(OUT / "robustness_delta.csv")

    lag_rows = {}
    for lag in (0, 1):
        for m in METHODS:
            r = run_walkforward(prices, windows, m, CFG.with_(execution_lag=lag))
            lag_rows[f"{LABEL[m]}, lag {lag}"] = {"Sharpe": sharpe(r["net"]),
                                                  "CAGR": (1 + r["net"]).prod() ** (252 / len(r["net"])) - 1}
    lag_tbl = pd.DataFrame(lag_rows).T

    # half-split: does the edge hold in both halves of the sample?
    mid = oos[len(oos) // 2]
    halves = pd.DataFrame({k: {f"{v.index[0].year}-{mid.year}": sharpe(v.loc[:mid]),
                               f"{mid.year}-{v.index[-1].year}": sharpe(v.loc[mid:])}
                           for k, v in allr.items()}).T

    # in-sample vs out-of-sample (overfitting check on the parameter choice)
    isos = pd.DataFrame({LABEL[m]: {
        "mean in-sample Sharpe of chosen settings": res[m]["log"].in_sample_sharpe.mean(),
        "mean out-of-sample Sharpe, same windows": res[m]["log"].oos_sharpe.mean(),
        "corr(in-sample, out-of-sample) across windows":
            res[m]["log"][["in_sample_sharpe", "oos_sharpe"]].corr().iloc[0, 1],
        "% windows with positive OOS return": (res[m]["log"].oos_return > 0).mean() * 100,
    } for m in METHODS}).T

    # ---------------- charts ----------------
    charts(prices, windows, res, spy, grid, cost_curve, sel_counts)

    # ---------------- summary.md ----------------
    pct = ("CAGR", "ann_vol", "max_drawdown", "pct_days_in_market", "hit_rate", "pct_stopped_out")
    cols = ["CAGR", "ann_vol", "Sharpe", "Sharpe_tstat", "max_drawdown", "corr_to_SPY",
            "n_trades", "hit_rate", "avg_hold_days", "avg_trade_net_bps", "pct_stopped_out",
            "turnover_per_year", "pct_days_in_market"]
    L = [f"# Results (generated by run_all.py on {pd.Timestamp.today().date()})", "",
         f"Out-of-sample period: **{oos[0].date()} to {oos[-1].date()}** "
         f"({len(oos)/252:.1f} years, {len(windows)} walk-forward windows of "
         f"{CFG.trading_days} trading days, each preceded by {CFG.formation_days} days of formation).",
         f"Costs: {CFG.cost_bps + CFG.slippage_bps:g} bps per side on every unit of notional "
         f"traded (both legs), {CFG.borrow_bps_annual:g} bps/yr borrow on the short leg, "
         f"trades executed {CFG.execution_lag} day after the signal.", "",
         "## Headline (net of costs unless labelled)", "",
         fmt(main_tbl[[c for c in cols if c in main_tbl]], pct), "",
         "Turnover = notional traded per year / capital (5 slots of $1). "
         "`Sharpe_tstat` ~ Sharpe x sqrt(years).", "",
         "## Pair selection and multiple testing", "",
         f"* Candidate pairs per window: {len(candidate_pairs())} (within-group only), "
         f"each tested in both orderings, over {len(windows)} windows = **{n_tests:,} Engle-Granger tests**.",
         f"* Pair-windows with p < {CFG.pvalue_threshold}: **{n_pass}** of {len(tested)} "
         f"({n_pass/len(tested):.1%}). Under pure chance you'd expect roughly "
         f"{CFG.pvalue_threshold:.0%} per test, i.e. a bit under 10% when keeping the better of two orderings.",
         f"* Surviving a Bonferroni correction within each window: **{n_bonf}**.",
         f"* Pairs actually traded (after half-life and beta>0 filters, top {CFG.max_pairs}): {n_traded} pair-windows; "
         f"windows with no tradeable pair: {sum(1 for w in windows if not w.chosen)}.",
         f"* Ex-post check: of the selected pairs, **{(persist < 0.05).mean():.0%}** were still "
         f"cointegrated (p<0.05) over the 6-month window they were traded in "
         f"(median p = {np.median(persist):.2f}). Low power on 126 days, but it shows how often the relationship breaks.",
         "", "Most frequently selected pairs:", "",
         sel_counts.head(10).rename("windows selected").to_frame().to_markdown(), "",
         "By group:", "", groups.rename("pair-windows").to_frame().to_markdown(), "",
         "## Market regimes (cumulative return over the period)", "",
         fmt(reg, pct=reg.columns), "",
         "## Calendar years", "", fmt(yearly, pct=yearly.columns), "",
         "Sharpe by year:", "", fmt(yearly_sharpe), "",
         "## Robustness", "",
         "### Fixed settings, no in-sample selection: out-of-sample Sharpe (net)", "",
         "Static hedge:", "", fmt(grid["static"]), "",
         "Kalman hedge (delta = 1e-4):", "", fmt(grid["kalman"]), "",
         "### Cost sensitivity (Sharpe, walk-forward selection re-run at each cost)", "",
         fmt(cost_curve), "",
         "### Kalman adaptation speed (entry 2.0, lookback 40)", "",
         fmt(delta_tbl[["CAGR", "Sharpe", "max_drawdown", "n_trades", "hit_rate",
                        "avg_hold_days", "turnover_per_year"]],
             pct=("CAGR", "max_drawdown", "hit_rate")), "",
         "### Execution timing", "", fmt(lag_tbl, pct=("CAGR",)), "",
         "### First half vs second half (Sharpe)", "", fmt(halves), "",
         "### Parameter choice: in-sample vs out-of-sample", "", fmt(isos), "",
         ]
    (OUT / "summary.md").write_text("\n".join(L))
    print(f"done in {time.time()-t0:.0f}s -> results/summary.md")


def charts(prices, windows, res, spy, grid, cost_curve, sel_counts):
    # 1. equity + drawdown
    fig, (ax, ax2) = plt.subplots(2, 1, figsize=(10, 6.5), sharex=True,
                                  gridspec_kw={"height_ratios": [2.2, 1]})
    series = [("SPY", spy, C["SPY"], "Buy & hold SPY"),
              ("static", res["static"]["net"], C["static"], LABEL["static"]),
              ("kalman", res["kalman"]["net"], C["kalman"], LABEL["kalman"])]
    for _, r, col, lab in series:
        eq = (1 + r.fillna(0)).cumprod()
        ax.plot(eq.index, eq.values, color=col, label=lab, lw=1.6 if lab.startswith("Buy") else 2)
        ax.annotate(f"{lab}  {eq.iloc[-1]:.2f}x", (eq.index[-1], eq.iloc[-1]),
                    xytext=(6, 0), textcoords="offset points", va="center",
                    color=C["ink2"], fontsize=9)
        dd = eq / eq.cummax() - 1
        ax2.plot(dd.index, dd.values * 100, color=col, lw=1.4)
    ax.set_yscale("log")
    ticks = [0.5, 0.75, 1, 1.5, 2, 3, 4, 6, 8]
    ax.yaxis.set_major_locator(matplotlib.ticker.FixedLocator(ticks))
    ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}x"))
    ax.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.set_ylabel("Growth of $1 (log scale, net of costs)")
    ax.set_title("Out-of-sample equity: pairs trading vs. the market")
    ax.legend(loc="upper left")
    ax2.set_ylabel("Drawdown (%)")
    fig.tight_layout()
    fig.subplots_adjust(right=0.8)
    fig.savefig(OUT / "equity_curves.png", dpi=150)
    plt.close(fig)

    # 2. gross vs net
    fig, ax = plt.subplots(figsize=(10, 4.2))
    for m in METHODS:
        for key, ls in (("gross", "--"), ("net", "-")):
            eq = (1 + res[m][key]).cumprod()
            ax.plot(eq.index, eq.values, color=C[m], ls=ls, lw=1.8,
                    label=f"{LABEL[m]}, {'before' if key == 'gross' else 'after'} costs")
    ax.axhline(1, color=C["ink2"], lw=0.8)
    ax.set_ylabel("Growth of $1")
    ax.set_title("What trading costs take away")
    ax.legend(loc="upper left", ncol=2)
    fig.tight_layout()
    fig.savefig(OUT / "gross_vs_net.png", dpi=150)
    plt.close(fig)

    # 3. robustness heatmaps (diverging around 0)
    vmax = max(np.nanmax(np.abs(g.values)) for g in grid.values())
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2))
    for ax, m in zip(axes, METHODS):
        g = grid[m].astype(float)
        im = ax.imshow(g.values, cmap="RdBu", vmin=-vmax, vmax=vmax, aspect="auto")
        ax.set_xticks(range(g.shape[1]), g.columns)
        ax.set_yticks(range(g.shape[0]), g.index)
        ax.set_xlabel("z-score lookback (days)")
        ax.set_ylabel("entry threshold |z|")
        ax.set_title(LABEL[m])
        ax.grid(False)
        for i in range(g.shape[0]):
            for j in range(g.shape[1]):
                v = g.values[i, j]
                ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=9,
                        color="white" if abs(v) > 0.6 * vmax else C["ink"])
    fig.colorbar(im, ax=axes, shrink=0.85, label="Out-of-sample Sharpe (net)")
    fig.suptitle("Robustness: Sharpe across fixed settings", fontweight="bold",
                 color=C["ink"])
    fig.savefig(OUT / "robustness_heatmap.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    # 4. cost sensitivity
    fig, ax = plt.subplots(figsize=(7, 4))
    for m in METHODS:
        ax.plot(cost_curve.index, cost_curve[m], color=C[m], marker="o", ms=6, label=LABEL[m])
    ax.axhline(0, color=C["ink2"], lw=0.8)
    ax.axvline(10, color=C["grid"], lw=1.5, zorder=0)
    ax.text(10.5, ax.get_ylim()[1], "main run", va="top", color=C["ink2"], fontsize=9)
    ax.set_xlabel("Cost per side (bps of notional traded)")
    ax.set_ylabel("Out-of-sample Sharpe")
    ax.set_title("Sensitivity to trading costs")
    ax.legend()
    fig.tight_layout()
    fig.savefig(OUT / "cost_sensitivity.png", dpi=150)
    plt.close(fig)

    # 5. hedge ratio through time for the most-selected pair, in shares of x per share of y
    y, x = sel_counts.index[0].split("/")
    py, px = prices[y].to_numpy(float), prices[x].to_numpy(float)
    _, _, resid = ols(py[:CFG.formation_days] / py[0], px[:CFG.formation_days] / px[0])
    kf = kalman(py / py[0], px / px[0], delta=1e-4, obs_var=resid.var(ddof=1))
    fig, ax = plt.subplots(figsize=(10, 4))
    k_hr = kf["beta_post"] * py[0] / px[0]
    ax.plot(prices.index[63:], k_hr[63:], color=C["kalman"], lw=1.6, label="Kalman (delta 1e-4)")
    first = True
    for w in windows:
        span = prices.iloc[w.fs:w.fe]
        a, b, _ = ols(span[y].values / span[y].iloc[0], span[x].values / span[x].iloc[0])
        hr = b * span[y].iloc[0] / span[x].iloc[0]
        d = prices.index[w.fe:w.te]
        ax.plot([d[0], d[-1]], [hr, hr], color=C["static"], lw=2.2,
                label="Static OLS, refit each window" if first else None)
        first = False
    ax.set_ylabel(f"Shares of {x} per share of {y}")
    ax.set_title(f"The hedge ratio drifts: {y} vs {x}")
    ax.legend(loc="best")
    fig.tight_layout()
    fig.savefig(OUT / "hedge_ratio_example.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()
