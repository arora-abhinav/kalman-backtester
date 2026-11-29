# Kalman Backtester

I wanted to know whether a classic pairs trade still works once you account for real
trading costs, and whether a Kalman filter makes it better. So I built a backtester that
tries hard not to fool itself, and ran it on 18 years of data.

**Short answer: not really, and no.** There's a small edge before costs, but most of it
goes to trading costs. The Kalman filter actually made things worse.

![equity](results/equity_curves.png)

## The idea

Some stocks move together: Coke and Pepsi, two big banks, two oil majors. When the gap
between them stretches unusually far, you buy the cheap one, short the expensive one, and
wait for the gap to close.

The hard part is deciding *how much* of one to hold against the other (the hedge ratio).
I tried two ways:

- **Static:** fit a regression on the past two years and keep that ratio fixed.
- **Kalman filter:** let the ratio adjust a little every day as the relationship drifts.

## How it works

1. Download daily prices for 25 stocks and ETFs in 5 groups (banks, energy, consumer
   staples, utilities, country ETFs), 2006–2026. Pairs only come from the same group.
2. Every 6 months, look back at the previous 2 years and test all 51 pairs for
   cointegration (do they really move together?). Keep the 5 best.
3. Trade those 5 pairs for the next 6 months: enter when the gap's z-score passes a
   threshold, exit when it closes, stop out if it blows up.
4. Roll forward and repeat. That gives 37 out-of-sample windows from 2008 to 2026.

To keep it honest, every decision uses only data from before that day, and trades happen
at the *next* day's close. Every trade pays 10 bps per side, and shorts pay a borrowing
fee. A test reruns the whole pipeline after scrambling future prices and checks that no
past result changes.

## What I found

| | Sharpe after costs | Sharpe before costs | Avg trade length | Win rate |
|---|---|---|---|---|
| Static hedge | 0.09 | 0.27 | 19 days | 59% |
| Kalman hedge | −0.18 | 0.12 | 5 days | 49% |
| S&P 500 (buy & hold) | 0.64 | | | |

- **It's truly market-neutral.** Correlation with the S&P 500 is about zero. In the 2008
  crisis the static version made +14% while the market fell 37%. That number is too
  rosy, though: my stock list only has companies that survived, so banks like Lehman
  aren't in it.
- **Costs decide everything.** The static version breaks even at about 18 bps per side.
  Below that it makes a little money; above that it loses.
- **The Kalman filter hurts.** When two prices pull apart, the filter partly decides the
  relationship has changed and moves the hedge ratio to match. The gap looks like it
  closed when it really didn't. That means shorter, noisier trades, and costs eat them.
- **Relationships break.** Only 12% of the pairs picked as "moving together" still did
  during the 6 months they were traded.
- **Tuning on past data didn't help.** The settings that looked best on training data
  averaged a 1.77 Sharpe there and −0.12 on the next 6 months.

![costs](results/cost_sensitivity.png)

## Caveats

- Only companies that exist today are included (survivorship bias), which flatters 2008.
- Costs are an estimate, not real fills.
- With a t-stat around 0.4, even the static result can't be told apart from zero.

## If I kept going

- Require pairs to stay cointegrated across several periods before trading them.
- Freeze the Kalman hedge ratio while a trade is open, so it can't absorb the gap.
- Only enter when the expected move is bigger than the cost of the trade.
- Use a universe that includes delisted stocks.

## Run it

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/python -m pytest      # 10 tests
.venv/bin/python run_all.py     # full study, ~45 s, writes results/
```

The code is in `pairs/`, one file per step. All the tables (yearly returns, the
parameter grid, cost sweep, and more) are in [`results/summary.md`](results/summary.md).
