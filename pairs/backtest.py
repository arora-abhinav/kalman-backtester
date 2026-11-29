"""Single-pair backtest with an execution lag, costs, slippage and borrow fees.

Timing (this is the part that keeps it honest):
  * the target position for day t is decided from data up to the close of day t;
  * it is executed `lag` days later at that day's close (default lag=1);
  * P&L for day t comes from shares held at the close of t-1 times the price change
    from t-1 to t, minus the cost of trades made at the close of t.

Sizing: each new trade is sized so its gross notional at entry is $1 (one capital slot).
Shares of y are fixed for the life of the trade; shares of x follow the hedge ratio,
which is constant for the static model and updated daily for the Kalman model, so the
Kalman version pays for its own rebalancing.
"""
import numpy as np

from .signals import END, EXIT


def run_pair(py, px, direction, hedge, reasons, first, last, cfg):
    """Backtest one pair over days first..last (inclusive) of the arrays.

    py, px     actual prices of y and x
    direction  target spread direction from signals.target_direction
    hedge      shares of x per share of y, known at each close
    Returns a dict of daily arrays over first..last plus a list of round-trip trades.
    """
    n, lag = len(py), cfg.execution_lag
    ty, tx = np.zeros(n), np.zeros(n)
    units = 0.0
    for t in range(n):
        d = direction[t]
        if d == 0:
            continue
        if t == 0 or direction[t - 1] != d:           # new trade: size to $1 gross
            units = 1.0 / (py[t] + abs(hedge[t]) * px[t])
        ty[t] = d * units
        tx[t] = -d * units * hedge[t]

    # executed holdings: what was decided `lag` closes ago
    sy, sx = np.zeros(n), np.zeros(n)
    sy[lag:], sx[lag:] = ty[:n - lag], tx[:n - lag]
    ed = np.zeros(n)
    ed[lag:] = direction[:n - lag]

    days = np.arange(first, last + 1)
    prev = days - 1
    hold = sy[prev] * (py[days] - py[prev]) + sx[prev] * (px[days] - px[prev])
    traded = (np.abs(sy[days] - sy[prev]) * py[days]
              + np.abs(sx[days] - sx[prev]) * px[days])
    cost = traded * cfg.cost_rate
    short = (np.clip(sy[prev], None, 0) * py[prev] + np.clip(sx[prev], None, 0) * px[prev])
    borrow = -short * cfg.borrow_bps_annual / 1e4 / 252
    net = hold - cost - borrow

    # round trips: day t's P&L belongs to the trade held at t-1, or, on an entry day,
    # to the trade being opened (its entry cost)
    why = {t + lag: r for t, r in reasons}
    trades, cur = [], None
    for i, t in enumerate(days):
        if ed[t - 1] == 0 and ed[t] != 0:
            cur = {"entry": t, "direction": int(ed[t]), "net": 0.0, "gross": 0.0}
        if cur is not None:
            cur["net"] += net[i]
            cur["gross"] += hold[i]
            if ed[t] == 0:
                cur["exit"] = t
                cur["reason"] = why.get(t, END if t == last else EXIT)
                trades.append(cur)
                cur = None
    if cur is not None:                               # cannot happen if last is forced flat
        raise AssertionError("trade left open at end of backtest")

    return {"days": days, "net": net, "gross": hold, "cost": cost, "borrow": borrow,
            "traded": traded, "in_market": ed[days] != 0, "trades": trades}
