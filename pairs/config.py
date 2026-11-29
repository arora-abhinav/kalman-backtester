"""All tunable settings in one place.

Every number here was fixed *before* looking at out-of-sample results. The walk-forward
picks entry threshold, lookback and Kalman delta from the grids below using only the
formation (training) window; the robustness study then sweeps them to show sensitivity.
"""
from dataclasses import dataclass, replace


@dataclass(frozen=True)
class Config:
    # ---- data ----
    start: str = "2006-01-01"
    end: str = "2026-07-01"          # exclusive; fixed so the run is reproducible

    # ---- walk-forward ----
    formation_days: int = 504        # ~2 years to select pairs and settings
    trading_days: int = 126          # ~6 months to trade them, then roll forward
    min_trading_days: int = 20       # drop a final partial window shorter than this

    # ---- pair selection (formation window only) ----
    max_pairs: int = 5               # capital slots per window; unused slots sit in cash
    pvalue_threshold: float = 0.05   # Engle-Granger p-value cut-off
    min_half_life: float = 1.0       # days; faster than this is noise
    max_half_life: float = 126.0     # days; slower than the trading window is untradeable

    # ---- signal grids (chosen in-sample each window) ----
    entry_grid: tuple = (1.5, 2.0, 2.5)
    lookback_grid: tuple = (20, 40, 60)
    delta_grid: tuple = (1e-5, 1e-4, 1e-3)   # Kalman only
    exit_z: float = 0.5              # close when z comes back inside +/- this band
    stop_z: float = 4.0              # stop-loss when |z| blows out past this
    in_sample_start: int = 126       # first formation day eligible for in-sample trading
                                     # (lets rolling stats and the Kalman filter warm up)

    # ---- frictions ----
    cost_bps: float = 5.0            # commission + half bid-ask, per unit notional traded
    slippage_bps: float = 5.0        # extra adverse fill, per unit notional traded
    borrow_bps_annual: float = 50.0  # stock-loan fee on the short leg
    execution_lag: int = 1           # decide at close t, trade at close t+1

    @property
    def cost_rate(self) -> float:
        return (self.cost_bps + self.slippage_bps) / 1e4

    def with_(self, **kw) -> "Config":
        return replace(self, **kw)
