"""Pair selection on the formation window: Engle-Granger cointegration + half-life."""
import numpy as np
import pandas as pd
from statsmodels.tsa.stattools import coint

from .hedge import ols


def half_life(spread: np.ndarray) -> float:
    """Days for a deviation to halve, from the AR(1) fit  ds_t = c + lam * s_{t-1}."""
    lagged, ds = spread[:-1], np.diff(spread)
    X = np.column_stack([np.ones_like(lagged), lagged])
    (_, lam), *_ = np.linalg.lstsq(X, ds, rcond=None)
    return float(-np.log(2) / lam) if lam < 0 else np.inf


def test_pair(norm: pd.DataFrame, a: str, b: str) -> dict:
    """Engle-Granger in both orderings (the test is not symmetric); keep the stronger.

    That is two tests per pair, which the multiple-testing count in the README reflects.
    """
    pa = coint(norm[a].values, norm[b].values)[1]
    pb = coint(norm[b].values, norm[a].values)[1]
    y, x, p = (a, b, pa) if pa <= pb else (b, a, pb)
    alpha, beta, resid = ols(norm[y].values, norm[x].values)
    return {"y": y, "x": x, "pvalue": float(p), "alpha": alpha, "beta": beta,
            "half_life": half_life(resid), "resid_var": float(resid.var(ddof=1))}


def select_pairs(formation: pd.DataFrame, candidates, cfg) -> tuple[list[dict], pd.DataFrame]:
    """Test every candidate on formation-window prices only; return the chosen pairs
    (best p-values first, at most cfg.max_pairs) and the full table of tests."""
    complete = formation.columns[formation.notna().all()]
    norm = formation[complete] / formation[complete].iloc[0]
    rows = []
    for group, a, b in candidates:
        if a in complete and b in complete:
            rows.append({"group": group, **test_pair(norm, a, b)})
    tested = pd.DataFrame(rows)
    ok = tested[(tested.pvalue < cfg.pvalue_threshold)
                & (tested.beta > 0)
                & tested.half_life.between(cfg.min_half_life, cfg.max_half_life)]
    chosen = ok.sort_values("pvalue").head(cfg.max_pairs).to_dict("records")
    return chosen, tested
