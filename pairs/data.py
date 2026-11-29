"""Daily adjusted close prices from Yahoo Finance (free), cached to CSV.

Known limitations (see README):
* Survivorship bias: the universe is a list of companies that exist *today*. Banks that
  failed or were absorbed in 2008 (Lehman, Wachovia, WaMu) are not in it, which makes
  2008 look safer for a bank-pairs strategy than it really was.
* Adjusted closes fold in dividends and splits, so returns are total returns. Yahoo
  revises them retroactively, so a fresh download can shift numbers slightly; the
  cached CSV is what the reported results were computed from.
* Close prices only: no bid/ask, no intraday data. Costs are modelled, not observed.
"""
from itertools import combinations
from pathlib import Path

import pandas as pd

# Groups of economically related instruments. Pairs are only formed *within* a group,
# so every candidate has a reason to move together beyond chance.
UNIVERSE = {
    "banks": ["JPM", "BAC", "C", "WFC", "USB", "PNC"],
    "energy": ["XOM", "CVX", "COP", "EOG", "OXY"],
    "staples": ["KO", "PEP", "PG", "CL", "KMB"],
    "utilities": ["DUK", "SO", "AEP", "XEL", "ED"],
    "country_etfs": ["EWA", "EWC", "EWU", "EWG"],
}
BENCHMARK = "SPY"


def universe_tickers() -> list[str]:
    return sorted({t for names in UNIVERSE.values() for t in names})


def all_tickers() -> list[str]:
    return sorted(set(universe_tickers()) | {BENCHMARK})


def candidate_pairs() -> list[tuple[str, str, str]]:
    """(group, a, b) for every within-group pair."""
    return [(g, a, b) for g, names in UNIVERSE.items() for a, b in combinations(names, 2)]


def load_prices(start: str, end: str, cache: Path) -> pd.DataFrame:
    cache = Path(cache)
    if cache.exists():
        prices = pd.read_csv(cache, index_col=0, parse_dates=True)
    else:
        import yfinance as yf

        raw = yf.download(all_tickers(), start=start, end=end,
                          auto_adjust=True, progress=False)
        prices = raw["Close"].dropna(how="all")
        cache.parent.mkdir(parents=True, exist_ok=True)
        prices.to_csv(cache)
    prices = prices.sort_index()
    prices.index.name = "Date"
    missing = set(all_tickers()) - set(prices.columns)
    if missing:
        raise RuntimeError(f"tickers missing from download: {sorted(missing)}")
    # Carry the last price over short gaps only (exchange holidays, data hiccups).
    return prices[all_tickers()].ffill(limit=5)
