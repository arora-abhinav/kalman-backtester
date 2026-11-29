# Kalman Backtester: pairs trading with a static vs. Kalman-filter hedge ratio

A walk-forward statistical-arbitrage backtester. It picks pairs of related stocks/ETFs by
**cointegration**, trades the **z-score of their spread**, and compares a **static OLS
hedge ratio** with a **Kalman-filter hedge ratio** that adapts every day, after
**transaction costs, slippage and borrow fees**, with **no look-ahead**.

**Bottom line:** across 18.5 years of out-of-sample trading (2008–2026), the strategy has a
small edge *before costs* (static Sharpe 0.27) that is mostly eaten by realistic costs
(net Sharpe 0.09, t-stat 0.4, i.e. not distinguishable from zero). The Kalman hedge did
**worse** than the static one (net Sharpe −0.18), because the adaptive ratio absorbs part
of the very divergence the strategy is trying to trade, which leads to short, frequent,
cost-heavy trades. Neither version makes money after costs. The rest of this README
explains how the backtest was built, why the results came out this way, and how I checked
that the numbers aren't an artifact of the backtest.

![equity](results/equity_curves.png)

---

## Results

Out-of-sample: **2008-01-04 → 2026-06-30**, 37 walk-forward windows. Costs: 10 bps per side on
every dollar traded (5 commission/half-spread + 5 slippage), 50 bps/yr borrow on shorts,
execution one day after the signal. Full tables: [`results/summary.md`](results/summary.md).

| | CAGR | Vol | Sharpe | t-stat | Max DD | Corr. to SPY | Trades | Hit rate | Avg hold | Turnover/yr |
|---|---|---|---|---|---|---|---|---|---|---|
| **Static hedge** (net) | 0.4% | 5.8% | **0.09** | 0.41 | −18.0% | 0.05 | 416 | 58.9% | 18.9 d | 9.1× |
| Static hedge (before costs) | 1.4% | 5.8% | 0.27 | 1.14 | −14.1% | | | | | |
| **Kalman hedge** (net) | −0.7% | 3.5% | **−0.18** | −0.78 | −24.0% | 0.01 | 469 | 48.6% | 5.1 d | 10.2× |
| Kalman hedge (before costs) | 0.4% | 3.5% | 0.12 | 0.51 | −10.4% | | | | | |
| Buy & hold SPY | 11.3% | 19.8% | 0.64 | 2.75 | −51.5% | 1.00 | | | | |
| Equal-weight universe (long only) | 9.6% | 20.7% | 0.55 | 2.35 | −50.7% | 0.88 | | | | |

### What the numbers say

1. **It is genuinely market-neutral.** Correlation to SPY is 0.05 (static) and 0.01 (Kalman).
   In the 2008 crisis (Sep 08–Mar 09) the static book made **+14%** while SPY lost 37%; in
   the COVID crash it lost 2.4% vs. SPY's −13%. That's what a pairs book is for, but
   see the survivorship caveat below: the 2008 number is flattered.
2. **Costs decide everything.** The static strategy's Sharpe goes 0.42 → 0.19 → 0.09 → −0.02
   as costs rise 0 → 5 → 10 → 20 bps per side. Its break-even is around 18 bps, which a
   retail trader would not beat and a desk could. ![costs](results/cost_sensitivity.png)
3. **The Kalman filter hurts here.** It holds trades for 5 days instead of 19, is in
   the market 10% of the time instead of 34%, and wins 49% of trades instead of 59%. The
   reason: when the two prices diverge, the filter partly reads the divergence as a *new
   hedge ratio* and moves beta toward it, so the spread looks smaller than it is and
   reverts "early". What's left is short-horizon noise, plus daily rebalancing of the
   hedge leg, and costs eat it. The `delta` sweep confirms it: the faster the filter
   adapts, the shorter the trades and the worse the result (Sharpe −0.04 at δ=1e-6 down to
   −0.97 at δ=1e-2; static reference +0.24 at the same settings).
4. **The relationship breaks down often.** Only **12%** of pairs selected as cointegrated
   on the 2-year formation window were still cointegrated (p<0.05) over the 6 months they
   were traded in (median p = 0.37). The test has low power on 126 days, but this is the
   main way pairs trading fails, and it shows up clearly. The static OLS hedge ratio for the
   most-selected pair (EOG/COP) swings between 0.2 and 2.0 from window to window:
   ![hedge](results/hedge_ratio_example.png)
5. **The edge decayed.** Static Sharpe was 0.21 in 2008–2017 and −0.19 in 2017–2026. That
   fits a widely known, widely traded strategy getting arbitraged away.
6. **In-sample tuning didn't help.** The settings chosen each window had an average
   in-sample Sharpe of 1.77 and an out-of-sample Sharpe of −0.12 in the same windows, with
   correlation −0.14 between the two. Picking the best-looking settings on past data
   selected noise. Fixed, sensible settings (entry 2.0, lookback 40) did better (0.24)
   than the tuned ones (0.09), but I only know that *after* looking, so the honest
   number is the walk-forward one.

### Robustness

![robustness](results/robustness_heatmap.png)

* **Static:** a weak positive region around entry |z| 2.0–2.5 with lookback 20–60 (Sharpe
  0.15–0.24), negative at entry 1.0–1.5. It isn't a single lucky cell, but it's thin.
* **Kalman:** negative almost everywhere. The two `0.00` cells at entry 3.0 / lookback 10
  are not a bug: with a 10-day window the rolling z-score is mathematically capped at
  9/√10 ≈ 2.85, so it never trades.
* **Execution timing:** trading at the *same* close as the signal (lag 0) lifts static
  net Sharpe from 0.09 to 0.29. That gap is the size of the error a backtest makes if it
  assumes you can trade at the price you just used to decide. The main results use lag 1.

---

## How it works

```
prices ─► for each 6-month step:
            formation window (2 yrs) ─► cointegration tests ─► top-5 pairs
                                    └─► grid-search entry/lookback/(delta) in-sample
            trading window (6 mo)    ─► z-score signals ─► backtest with costs
          stitch the trading windows ─► metrics, regimes, robustness, charts
```

### 1. Data — `pairs/data.py`
Daily adjusted closes (total-return, split/dividend-adjusted) from Yahoo Finance via
`yfinance`, 2006-01-03 to 2026-06-30, cached in `data/prices.csv`. 25 instruments in 5
groups, with pairs formed **only within a group** so each one has an economic reason to
co-move:

| Group | Tickers |
|---|---|
| Banks | JPM BAC C WFC USB PNC |
| Energy | XOM CVX COP EOG OXY |
| Consumer staples | KO PEP PG CL KMB |
| Utilities | DUK SO AEP XEL ED |
| Country ETFs | EWA EWC EWU EWG |

That gives 51 candidate pairs per window. SPY is the benchmark.

### 2. Pair selection — `pairs/selection.py`
On the **formation window only**, each candidate pair is tested with the **Engle-Granger**
cointegration test (`statsmodels.tsa.stattools.coint`) in **both orderings** (the test isn't
symmetric), keeping the stronger one. A pair qualifies if p < 0.05, the hedge ratio is
positive, and the spread's **half-life** of mean reversion (from an AR(1) fit) is between
1 and 126 days. The 5 lowest p-values are traded.

**Multiple testing, stated plainly:** 51 pairs × 2 orderings × 37 windows = **3,774 tests**.
12.4% of pair-windows passed at p < 0.05. Pure chance would give a bit under 10% (it's the
better of two tests), so the cointegration signal is only modestly above noise. Only
**10** pair-windows survive a Bonferroni correction. Some of the traded pairs are false
positives, and that is part of why out-of-sample performance is weak.

### 3. Hedge ratio, two ways — `pairs/hedge.py`
Prices are normalised to 1.0 on the first formation day, so alpha and beta share one scale.
The model is `y_t = α + β·x_t + ε_t`.

* **Static:** OLS on the formation window, then frozen for the 6-month trading window.
* **Kalman filter:** `[β_t, α_t]` follows a random walk with noise `δ/(1−δ)·I`. Observation
  noise = the OLS residual variance from the formation window. Each day the filter
  predicts, observes, and updates. The **spread** on day *t* is the one-step forecast error
  using β and α estimated **through day t−1**, so the spread is never fitted to the day it
  describes. `δ` is chosen from {1e-5, 1e-4, 1e-3} in-sample.

Shares of x per share of y = β × y₀/x₀ (undoing the normalisation).

### 4. Signals — `pairs/signals.py`
`z_t = (spread_t − rolling mean) / rolling std` over a trailing lookback window ending at *t*.

* **Enter** long the spread (buy y, sell x) when z < −entry; short when z > +entry.
* **Exit** when z comes back inside ±0.5.
* **Stop-loss** when |z| > 4. After a stop, the pair is blocked until |z| falls back below
  the entry level, so the same blow-out isn't re-entered the next day.
* Entry ∈ {1.5, 2.0, 2.5} and lookback ∈ {20, 40, 60} days are chosen per window by
  in-sample Sharpe on the formation period.

### 5. Backtester — `pairs/backtest.py`, `pairs/walkforward.py`
* **No look-ahead.** Decide at the close of day *t* with data up to *t*; execute at the
  close of *t+1*; P&L on day *t* = shares held at *t−1* × price change from *t−1* to *t*.
  Pairs, hedge ratios and settings come only from the formation window.
* **Sizing.** Each trade gets $1 of gross notional at entry, and capital is 5 slots of $1.
  Unused slots sit in cash at 0%, which is conservative. Shares of y stay fixed during a
  trade; shares of x follow the hedge ratio (constant for static, updated daily for
  Kalman, so the Kalman version **pays for its own rebalancing**).
* **Costs.** 10 bps × notional traded on both legs, on every entry, exit and rebalance,
  plus 50 bps/yr borrow on the short leg.
* **Walk-forward.** 504-day formation → 126-day trading → roll 126 days. Every position is
  force-closed on the last day of its window, so windows don't leak into each other.

### 6. Evaluation — `pairs/metrics.py`, `run_all.py`
Sharpe (with an approximate t-stat = Sharpe × √years), CAGR, volatility, max drawdown,
correlation to SPY, number of trades, hit rate, holding period, stop-out rate, turnover,
and % of days in the market. Each is computed net and gross, against SPY and an
equal-weight long-only universe, by calendar year, for named stress periods (2008, 2011,
COVID-2020, 2022), and for each half of the sample.

### 7. Robustness
Fixed-setting grid (5 entries × 5 lookbacks, both models), cost sweep (0–40 bps), Kalman
δ sweep (1e-6 to 1e-2), execution lag 0 vs. 1, first vs. second half, and in-sample vs.
out-of-sample Sharpe of the chosen settings.

---

## How I checked the backtest isn't fooling me — `tests/test_pairs.py`

`10 passed`. The key test is **`test_no_lookahead_end_to_end`**: it runs the *entire*
walk-forward (selection, parameter search, Kalman filter, signals, P&L) on a synthetic
price panel, then randomly scrambles every price **after** a cut-off date and runs it again.
Every daily return up to the cut-off must be bit-for-bit identical, for both the static and
Kalman models. If any step peeked at the future, this would fail. The other tests check:

* OLS and the Kalman filter recover a known beta; the Kalman *prior* and spread ignore the
  current and future observations.
* Half-life matches the theoretical value for a simulated AR(1) process.
* Engle-Granger accepts a built cointegrated pair and rejects two independent random walks.
* Entry / exit / stop / re-entry-block rules on a hand-written z path.
* Backtest P&L, costs and trade accounting match a hand calculation exactly.
* All positions are flat at the end of every trading window.

---

## Limitations (what would make these numbers wrong)

* **Survivorship bias.** The universe is companies that exist *today*. Lehman, Wachovia,
  WaMu, Bear Stearns and Countrywide aren't in it, and pairs involving them would have been
  among the worst trades of 2008. The +14% in the 2008 crisis is therefore optimistic.
* **Universe chosen with hindsight.** I picked familiar, liquid, related names, which a
  2006 trader could mostly also have done, but not perfectly.
* **Costs are modelled, not observed.** 10 bps per side is reasonable for these large caps
  but is an assumption, which is why the cost sweep is there. Borrow fees are flat;
  hard-to-borrow names in 2008 would have cost more, and short-sale bans (Sep 2008 for
  financials) are ignored.
* **Close-to-close only.** No intraday fills, no market impact model, no limit on size.
* **Yahoo data** is revised over time; the reported numbers come from the download cached on
  2026-11-28 (`data/prices.csv`, not committed; `run_all.py` re-downloads if missing).
* **Statistical power.** 18.5 years, t-stat 0.4. Even the static result cannot be told apart
  from zero.

## What I'd try next

* Select pairs on more than one p-value: e.g. require cointegration in *several*
  sub-periods, or rank by out-of-sample stability, to reduce false positives.
* Trade the Kalman filter's *own* standardised innovation `e_t/√Q_t` and slow δ further, or
  freeze the hedge ratio during a trade and only adapt between trades, to stop the filter
  absorbing the divergence.
* A cost-aware entry rule: enter only when the expected reversion (|z| × spread σ) exceeds
  the round-trip cost.
* Larger, point-in-time universes (e.g. with delisted stocks) to remove survivorship bias.
* Port the backtest loop to C++ (or numba) to make a much larger universe/grid feasible.

---

## Run it

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/python -m pytest          # 10 tests, ~15 s
.venv/bin/python run_all.py         # full study, ~45 s; writes results/
```

## Layout

```
pairs/
  config.py       every setting, fixed before seeing out-of-sample results
  data.py         universe, download + cache
  selection.py    Engle-Granger + half-life pair selection
  hedge.py        OLS and Kalman-filter hedge ratios
  signals.py      rolling z-score and entry/exit/stop rules
  backtest.py     single-pair P&L with lag, costs, slippage, borrow
  walkforward.py  rolling formation/trading windows, in-sample parameter choice
  metrics.py      Sharpe, drawdown, turnover, hit rate, ...
run_all.py        the full study -> results/
tests/            correctness + no-look-ahead tests
results/          summary.md, charts, per-trade and per-window CSVs
```
