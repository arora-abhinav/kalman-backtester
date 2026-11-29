"""Correctness tests. The most important one is test_no_lookahead_end_to_end: changing
prices after a date must not change a single return on or before that date."""
import numpy as np
import pandas as pd
import pytest

from pairs.backtest import run_pair
from pairs.config import Config
from pairs.data import UNIVERSE, universe_tickers, BENCHMARK
from pairs.hedge import kalman, ols
from pairs.selection import half_life, test_pair as eg_test
from pairs.signals import STOP, rolling_z, target_direction
from pairs.walkforward import build_windows, run_walkforward


def test_ols_and_kalman_recover_constant_beta():
    rng = np.random.default_rng(0)
    x = 1 + np.cumsum(rng.normal(0, 0.01, 2000))
    y = 0.2 + 1.5 * x + rng.normal(0, 0.01, 2000)
    a, b, _ = ols(y, x)
    assert abs(b - 1.5) < 0.02 and abs(a - 0.2) < 0.03
    kf = kalman(y, x, delta=1e-6, obs_var=1e-4)
    assert abs(kf["beta_post"][-1] - 1.5) < 0.05


def test_kalman_prior_uses_only_past():
    rng = np.random.default_rng(1)
    x = 1 + np.cumsum(rng.normal(0, 0.01, 300))
    y = 1 + np.cumsum(rng.normal(0, 0.01, 300))
    base = kalman(y, x, 1e-4, 1e-3)
    y2 = y.copy(); y2[200:] += 5.0
    alt = kalman(y2, x, 1e-4, 1e-3)
    # prior at t=200 and spread at t<200 must be identical; spread at 200 must differ
    assert base["beta_prior"][200] == alt["beta_prior"][200]
    assert np.array_equal(base["spread"][:200], alt["spread"][:200])
    assert base["spread"][200] != alt["spread"][200]


def test_half_life_of_ar1():
    rng = np.random.default_rng(2)
    phi, s = 0.9, np.zeros(20000)
    for t in range(1, len(s)):
        s[t] = phi * s[t - 1] + rng.normal()
    assert abs(half_life(s) - np.log(2) / -np.log(phi)) < 1.0


def test_engle_granger_separates_cointegrated_from_independent():
    rng = np.random.default_rng(3)
    x = np.exp(np.cumsum(rng.normal(0, 0.01, 750)))
    noise = np.zeros(750)
    for t in range(1, 750):
        noise[t] = 0.9 * noise[t - 1] + rng.normal(0, 0.01)
    df = pd.DataFrame({"x": x, "y": 0.8 * x + 0.3 + noise,
                       "w": np.exp(np.cumsum(rng.normal(0, 0.01, 750)))})
    assert eg_test(df, "y", "x")["pvalue"] < 0.01
    assert eg_test(df, "w", "x")["pvalue"] > 0.05


def test_signal_rules():
    z = np.array([0, 2.5, 1.0, 0.4, 0, -2.5, -4.5, -2.5, -1.0, -2.5, -0.2, 0])
    d, reasons = target_direction(z, entry=2.0, exit_=0.5, stop=4.0, start=0, stop_at=len(z))
    #            short spread, exit at 0.4 | long, stopped | blocked at -2.5 | unblocked, re-enter
    assert list(d) == [0, -1, -1, 0, 0, 1, 0, 0, 0, 1, 0, 0]
    assert (6, STOP) in reasons


def test_rolling_z_uses_only_past():
    s = np.arange(50, dtype=float) ** 1.3
    s2 = s.copy(); s2[30:] = -100
    assert np.array_equal(rolling_z(s, 10)[:30], rolling_z(s2, 10)[:30], equal_nan=True)


def test_backtest_accounting_by_hand():
    cfg = Config(cost_bps=5, slippage_bps=5, borrow_bps_annual=0, execution_lag=1)
    py = np.array([10, 10, 11, 12, 12, 12.0])
    px = np.array([20, 20, 20, 21, 21, 21.0])
    hedge = np.full(6, 0.5)                    # 0.5 shares of x per share of y
    d = np.array([1, 1, 1, 0, 0, 0.0])         # long spread decided at closes 0..2
    r = run_pair(py, px, d, hedge, [(3, "exit")], 1, 5, cfg)
    units = 1 / (10 + 0.5 * 20)                # $1 gross at decision close 0 -> 0.05
    # executed at closes 1..3 (lag 1): buy 0.05 y, sell 0.025 x at close 1, close at close 4
    hold = [0, units * 1, units * 1 - 0.5 * units * 1, 0, 0]
    cost = np.array([units * 10 + 0.5 * units * 20, 0, 0, units * 12 + 0.5 * units * 21, 0]) * 1e-3
    np.testing.assert_allclose(r["gross"], hold)
    np.testing.assert_allclose(r["cost"], cost)
    np.testing.assert_allclose(r["net"], np.array(hold) - cost)
    assert len(r["trades"]) == 1
    np.testing.assert_allclose(r["trades"][0]["net"], sum(hold) - cost.sum())


def _synthetic_panel(n=900, seed=7):
    """Random-walk prices with a shared factor per group, so some pairs cointegrate."""
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2010-01-01", periods=n)
    cols = {}
    for g, names in UNIVERSE.items():
        factor = np.cumsum(rng.normal(0, 0.01, n))
        for i, t in enumerate(names):
            ou = np.zeros(n)
            for s in range(1, n):
                ou[s] = 0.95 * ou[s - 1] + rng.normal(0, 0.01)
            idio = np.cumsum(rng.normal(0, 0.003 * i, n))
            cols[t] = 50 * np.exp(factor + ou + idio)
    cols[BENCHMARK] = 100 * np.exp(np.cumsum(rng.normal(0, 0.01, n)))
    return pd.DataFrame(cols, index=dates)[sorted(cols)]


@pytest.mark.parametrize("method", ["static", "kalman"])
def test_no_lookahead_end_to_end(method):
    cfg = Config(formation_days=252, trading_days=63, entry_grid=(1.5, 2.0),
                 lookback_grid=(20,), delta_grid=(1e-4,), in_sample_start=63)
    prices = _synthetic_panel()
    cut = 600                                   # perturb everything after this day
    shocked = prices.copy()
    rng = np.random.default_rng(99)
    shocked.iloc[cut + 1:] *= np.exp(np.cumsum(
        rng.normal(0, 0.03, (len(prices) - cut - 1, prices.shape[1])), axis=0))
    a = run_walkforward(prices, build_windows(prices, cfg), method, cfg)
    b = run_walkforward(shocked, build_windows(shocked, cfg), method, cfg)
    d = prices.index[cut]
    assert a["net"].loc[:d].abs().sum() > 0, "test is vacuous: no trading before cut"
    pd.testing.assert_series_equal(a["net"].loc[:d], b["net"].loc[:d])
    assert not a["net"].loc[d:].equals(b["net"].loc[d:])


def test_positions_closed_at_window_end():
    cfg = Config(formation_days=252, trading_days=63, entry_grid=(1.0,),
                 lookback_grid=(20,), delta_grid=(1e-4,), in_sample_start=63)
    prices = _synthetic_panel()
    windows = build_windows(prices, cfg)
    out = run_walkforward(prices, windows, "static", cfg)
    for w in windows:
        assert out["in_market"].loc[prices.index[w.te - 1]] == 0
    assert out["trades"].exit_date.max() <= prices.index[windows[-1].te - 1]
