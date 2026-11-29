"""Walk-forward engine.

For each window k:
  formation = trading days [k*T, k*T + F)       -> pick pairs (and settings)
  trading   = trading days [k*T + F, k*T + F + T) -> trade them out-of-sample
then roll forward by T. Trading windows never overlap, and every position is closed by
the last day of its window, so the out-of-sample returns stitch into one series.
"""
from dataclasses import dataclass, field
from itertools import product

import numpy as np
import pandas as pd

from .backtest import run_pair
from .data import candidate_pairs, universe_tickers
from .hedge import kalman
from .metrics import sharpe
from .selection import select_pairs
from .signals import rolling_z, target_direction

METHODS = ("static", "kalman")


@dataclass
class Window:
    k: int
    fs: int          # formation start (index into prices)
    fe: int          # formation end, exclusive == first trading day
    te: int          # trading end, exclusive
    chosen: list
    tested: pd.DataFrame
    _cache: dict = field(default_factory=dict, repr=False)


def build_windows(prices: pd.DataFrame, cfg) -> list[Window]:
    """Pair selection for every window. Uses only each window's formation prices."""
    universe = prices[universe_tickers()]
    F, T, n = cfg.formation_days, cfg.trading_days, len(prices)
    windows, k = [], 0
    while True:
        fs = k * T
        fe, te = fs + F, min(fs + F + T, n)
        if te - fe < cfg.min_trading_days:
            break
        chosen, tested = select_pairs(universe.iloc[fs:fe], candidate_pairs(), cfg)
        windows.append(Window(k, fs, fe, te, chosen, tested))
        k += 1
    return windows


def _series(prices, w: Window, pair: dict, method: str, delta: float | None):
    """Prices, spread and hedge ratio (shares of x per share of y) over the window's
    formation + trading span. Cached per window."""
    key = (pair["y"], pair["x"], method, delta)
    if key in w._cache:
        return w._cache[key]
    span = prices.iloc[w.fs:w.te]
    py, px = span[pair["y"]].to_numpy(float), span[pair["x"]].to_numpy(float)
    y0, x0 = py[0], px[0]
    ny, nx = py / y0, px / x0
    if method == "static":
        spread = ny - pair["alpha"] - pair["beta"] * nx
        hedge = np.full(len(py), pair["beta"] * y0 / x0)
    else:
        kf = kalman(ny, nx, delta=delta, obs_var=pair["resid_var"])
        spread, hedge = kf["spread"], kf["beta_post"] * y0 / x0
    w._cache[key] = (py, px, spread, hedge)
    return w._cache[key]


def _z(w, spread_key, spread, lookback):
    key = ("z", spread_key, lookback)
    if key not in w._cache:
        w._cache[key] = rolling_z(spread, lookback)
    return w._cache[key]


def _run_window_pairs(prices, w, method, params, first, last, cfg):
    """Backtest every chosen pair of window w on days first..last (span indices)."""
    entry, lookback, delta = params
    results = []
    for pair in w.chosen:
        py, px, spread, hedge = _series(prices, w, pair, method, delta)
        z = _z(w, (pair["y"], pair["x"], method, delta), spread, lookback)
        stop_at = last - cfg.execution_lag          # target flat from here => executed
        d, reasons = target_direction(z, entry, cfg.exit_z, cfg.stop_z,  # flat on `last`
                                      start=first, stop_at=stop_at)
        results.append((pair, run_pair(py, px, d, hedge, reasons, first, last, cfg)))
    return results


def param_grid(method, cfg):
    deltas = cfg.delta_grid if method == "kalman" else (None,)
    return list(product(cfg.entry_grid, cfg.lookback_grid, deltas))


def choose_params(prices, w, method, cfg):
    """Best in-sample net Sharpe on the formation window. Note the static model's
    in-sample spread uses a beta fitted to that same window, so in-sample Sharpes are
    optimistic; they are only used to rank settings, never reported as performance."""
    best, best_s = None, -np.inf
    first, last = cfg.in_sample_start, w.fe - w.fs - 1
    for params in param_grid(method, cfg):
        res = _run_window_pairs(prices, w, method, params, first, last, cfg)
        daily = sum(r["net"] for _, r in res) / cfg.max_pairs
        s = sharpe(daily)
        if s > best_s:
            best, best_s = params, s
    return best, best_s


def run_walkforward(prices, windows, method, cfg, fixed_params=None):
    """Stitch together the out-of-sample trading windows.

    fixed_params=(entry, lookback, delta) skips in-sample selection (robustness grid).
    Returns daily net returns, gross returns, costs, traded notional, in-market
    fraction, the trade list and a per-window log.
    """
    assert method in METHODS
    idx = prices.index
    parts = {k: [] for k in ("net", "gross", "cost", "traded", "in_market")}
    trades, log = [], []
    for w in windows:
        dates = idx[w.fe:w.te]
        first, last = w.fe - w.fs, w.te - w.fs - 1
        if not w.chosen:
            params, is_s, res = None, np.nan, []
        elif fixed_params is not None:
            params, is_s = fixed_params, np.nan
            res = _run_window_pairs(prices, w, method, params, first, last, cfg)
        else:
            params, is_s = choose_params(prices, w, method, cfg)
            res = _run_window_pairs(prices, w, method, params, first, last, cfg)
        m = cfg.max_pairs
        zeros = np.zeros(len(dates))
        for key in ("net", "gross", "cost", "traded"):
            arr = sum((r[key] for _, r in res), zeros.copy())
            parts[key].append(pd.Series(arr / (m if key != "traded" else 1), dates))
        inm = sum((r["in_market"].astype(float) for _, r in res), zeros.copy()) / m
        parts["in_market"].append(pd.Series(inm, dates))
        for pair, r in res:
            for tr in r["trades"]:
                trades.append({
                    "window": w.k, "pair": f"{pair['y']}/{pair['x']}",
                    "entry_date": idx[w.fs + tr["entry"]], "exit_date": idx[w.fs + tr["exit"]],
                    "direction": tr["direction"], "hold_days": tr["exit"] - tr["entry"],
                    "net": tr["net"], "gross": tr["gross"], "reason": tr["reason"],
                })
        oos = parts["net"][-1]
        log.append({
            "window": w.k, "formation_start": idx[w.fs].date(), "trade_start": dates[0].date(),
            "trade_end": dates[-1].date(), "pairs_tested": len(w.tested),
            "pairs_passing": int((w.tested.pvalue < cfg.pvalue_threshold).sum()),
            "pairs_traded": ", ".join(f"{p['y']}/{p['x']}" for p in w.chosen),
            "entry_z": params[0] if params else np.nan,
            "lookback": params[1] if params else np.nan,
            "delta": params[2] if params else np.nan,
            "in_sample_sharpe": is_s, "oos_sharpe": sharpe(oos),
            "oos_return": float((1 + oos).prod() - 1),
        })
    out = {k: pd.concat(v) for k, v in parts.items()}
    out["trades"] = pd.DataFrame(trades)
    out["log"] = pd.DataFrame(log)
    return out
