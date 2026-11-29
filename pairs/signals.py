"""Z-score of the spread and the entry / exit / stop-loss rules."""
import numpy as np
import pandas as pd

EXIT, STOP, END = "exit", "stop", "window_end"


def rolling_z(spread: np.ndarray, lookback: int) -> np.ndarray:
    """z_t = (s_t - mean) / std over the trailing `lookback` days *ending at t*.
    Uses only data up to and including t; NaN until the window is full."""
    s = pd.Series(spread)
    roll = s.rolling(lookback)
    return ((s - roll.mean()) / roll.std(ddof=1)).to_numpy()


def target_direction(z: np.ndarray, entry: float, exit_: float, stop: float,
                     start: int, stop_at: int) -> tuple[np.ndarray, list]:
    """Desired spread position decided at each close, from z up to that day only.

    +1 = long spread (buy y, sell x) when z < -entry; -1 = short spread when z > entry.
    Exit when z returns inside +/- exit_; stop out when |z| > stop. After a stop the
    pair is blocked until |z| falls back below `entry`, so we do not re-enter the same
    blow-out the next day. Active only for start <= t < stop_at; flat everywhere else.
    `reasons` lists (t, why) for every decision to go flat.
    """
    n = len(z)
    d = np.zeros(n)
    reasons = []
    cur, blocked = 0, False
    for t in range(start, min(stop_at, n)):
        zt = z[t]
        if np.isnan(zt):
            if cur != 0:
                reasons.append((t, EXIT))
            cur = 0
        elif cur == 0:
            if blocked and abs(zt) < entry:
                blocked = False
            if not blocked and entry < abs(zt) < stop:
                cur = -1 if zt > 0 else 1
        elif abs(zt) > stop:
            cur, blocked = 0, True
            reasons.append((t, STOP))
        elif (cur == 1 and zt >= -exit_) or (cur == -1 and zt <= exit_):
            cur = 0
            reasons.append((t, EXIT))
        d[t] = cur
    if 0 <= stop_at < n and stop_at > start and d[stop_at - 1] != 0:
        reasons.append((stop_at, END))
    return d, reasons
