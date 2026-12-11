"""Download daily adjusted close prices for NSE stocks from Yahoo Finance and cache them as CSV."""
import json
import urllib.request
from pathlib import Path

import pandas as pd

CHART_URL = "https://query2.finance.yahoo.com/v8/finance/chart/{ticker}?period1={start}&period2={end}&interval=1d"


def fetch_one(ticker: str, start: pd.Timestamp, end: pd.Timestamp) -> pd.Series:
    """Daily adjusted close for one ticker (e.g. 'TCS.NS'), indexed by trading date."""
    url = CHART_URL.format(ticker=ticker, start=int(start.timestamp()), end=int(end.timestamp()))
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=30) as resp:
        result = json.load(resp)["chart"]["result"][0]
    dates = pd.to_datetime(result["timestamp"], unit="s", utc=True).tz_convert("Asia/Kolkata").normalize().tz_localize(None)
    adj = result["indicators"]["adjclose"][0]["adjclose"]
    return pd.Series(adj, index=dates, name=ticker.replace(".NS", ""), dtype=float).groupby(level=0).last()


def load_prices(tickers, start, end, cache: Path) -> pd.DataFrame:
    """Return a price table (dates x tickers). Uses the cached CSV if it exists, so results are reproducible."""
    if cache.exists():
        return pd.read_csv(cache, index_col=0, parse_dates=True)
    start, end = pd.Timestamp(start, tz="UTC"), pd.Timestamp(end, tz="UTC")
    prices = pd.concat([fetch_one(t, start, end) for t in tickers], axis=1)
    prices = prices.dropna(how="all").ffill().dropna()  # keep only dates where every stock has a price
    cache.parent.mkdir(parents=True, exist_ok=True)
    prices.to_csv(cache, float_format="%.4f")
    return prices
