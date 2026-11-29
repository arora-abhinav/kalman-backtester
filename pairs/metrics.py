"""Performance statistics on daily returns."""
import numpy as np
import pandas as pd

DAYS = 252


def sharpe(r) -> float:
    r = np.asarray(r, dtype=float)
    sd = r.std(ddof=1) if len(r) > 1 else 0.0
    return float(r.mean() / sd * np.sqrt(DAYS)) if sd > 0 else 0.0


def max_drawdown(r: pd.Series) -> float:
    equity = (1 + r).cumprod()
    return float((equity / equity.cummax() - 1).min())


def summarize(r: pd.Series, trades: pd.DataFrame | None = None,
              traded: pd.Series | None = None, capital: float = 1.0,
              in_market: pd.Series | None = None,
              benchmark: pd.Series | None = None) -> dict:
    """Sharpe, drawdown, etc. `traded` is daily notional traded (for turnover) and
    `capital` the notional it is measured against; returns are on that capital."""
    years = len(r) / DAYS
    s = sharpe(r)
    out = {
        "CAGR": float((1 + r).prod() ** (1 / years) - 1) if years > 0 else np.nan,
        "ann_vol": float(r.std(ddof=1) * np.sqrt(DAYS)),
        "Sharpe": s,
        # Sharpe t-stat ~ SR * sqrt(years): roughly, > 2 is unlikely to be pure luck
        # for a single pre-specified strategy (it ignores the grid search and fat tails)
        "Sharpe_tstat": s * np.sqrt(years),
        "max_drawdown": max_drawdown(r),
        "years": years,
    }
    if benchmark is not None:
        out["corr_to_SPY"] = float(r.corr(benchmark.reindex(r.index)))
    if traded is not None:
        out["turnover_per_year"] = float(traded.sum() / capital / years)
    if in_market is not None:
        out["pct_days_in_market"] = float(in_market.mean())
    if trades is not None:
        out["n_trades"] = int(len(trades))
        out["hit_rate"] = float((trades.net > 0).mean()) if len(trades) else np.nan
        out["avg_hold_days"] = float(trades.hold_days.mean()) if len(trades) else np.nan
        out["avg_trade_net_bps"] = float(trades.net.mean() * 1e4) if len(trades) else np.nan
        out["pct_stopped_out"] = float((trades.reason == "stop").mean()) if len(trades) else np.nan
    return out
