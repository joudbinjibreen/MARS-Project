"""Data loaders: Yahoo Finance (stocks/forex/gold), Binance (crypto).

Falls back to a locally cached CSV, then to synthetic demo data
(clearly flagged) if no network is available.
"""
import json
import time
import numpy as np
import pandas as pd

from config import DATA_DIR

COLUMNS = ["time", "open", "high", "low", "close", "volume"]


def _cache_path(name: str, interval: str):
    return DATA_DIR / f"{name}_{interval.replace('=','')}.csv"


def fetch_yahoo(symbol: str, interval: str) -> pd.DataFrame:
    import yfinance as yf
    if interval == "1d":
        df = yf.Ticker(symbol).history(period="5y", interval="1d")
    else:
        # Yahoo intraday limits: ~60d for 15m, ~8d for 1m
        period = "1d" if interval == "1m" else "60d"
        # prepost=True: include pre/post-market bars so 1m keeps moving outside RTH
        df = yf.Ticker(symbol).history(period=period, interval=interval,
                                       prepost=(interval == "1m"))
    df = df.reset_index()
    tcol = "Date" if "Date" in df.columns else "Datetime"
    out = pd.DataFrame({
        "time": pd.to_datetime(df[tcol], utc=True).astype("int64") // 10**9,
        "open": df["Open"], "high": df["High"], "low": df["Low"],
        "close": df["Close"], "volume": df["Volume"].fillna(0),
    })
    return out.dropna().reset_index(drop=True)


def fetch_binance(symbol: str, interval: str) -> pd.DataFrame:
    """interval: '1d' or '15m'. Pages back to ~1500*3 bars."""
    import urllib.request
    frames, end = [], int(time.time() * 1000)
    for _ in range(3):
        url = (f"https://api.binance.com/api/v3/klines?symbol={symbol}"
               f"&interval={interval}&limit=1000&endTime={end}")
        with urllib.request.urlopen(url, timeout=20) as r:
            rows = json.loads(r.read())
        if not rows:
            break
        frames = [rows] + frames
        end = rows[0][0] - 1
    rows = [r for chunk in frames for r in chunk]
    df = pd.DataFrame(rows, columns=[
        "t", "open", "high", "low", "close", "volume",
        "ct", "qv", "n", "tb", "tq", "ig"])
    out = pd.DataFrame({
        "time": df["t"] // 1000,
        "open": df["open"].astype(float), "high": df["high"].astype(float),
        "low": df["low"].astype(float), "close": df["close"].astype(float),
        "volume": df["volume"].astype(float),
    })
    return out.drop_duplicates("time").sort_values("time").reset_index(drop=True)


def synthetic(name: str, interval: str, n: int = 1500, seed: int = None) -> pd.DataFrame:
    """Regime-switching GBM demo data. FOR PIPELINE TESTING ONLY."""
    rng = np.random.default_rng(abs(hash((name, interval))) % 2**32 if seed is None else seed)
    step = 86400 if interval == "1d" else 900
    t0 = int(time.time()) - n * step
    price = {"NVDA": 150, "BTCUSD": 100000, "ETHUSD": 3500, "EURUSD": 1.08, "GOLD": 3300}.get(name, 100)
    price0 = price
    mu, closes = 0.0002, []
    vol = 0.02 if interval == "1d" else 0.004
    for i in range(n):
        if rng.random() < 0.02:  # regime switch
            mu = rng.normal(0.0002, 0.004)
        price *= np.exp(rng.normal(mu, vol))
        closes.append(price)
    c = np.array(closes)
    # anchor the LAST close to the reference price so daily and intraday
    # demo series agree with each other
    c *= price0 / c[-1]
    o = np.roll(c, 1); o[0] = c[0]
    spread = np.abs(rng.normal(0, vol / 2, n))
    return pd.DataFrame({
        "time": t0 + np.arange(n) * step,
        "open": o, "high": np.maximum(o, c) * (1 + spread),
        "low": np.minimum(o, c) * (1 - spread), "close": c,
        "volume": rng.lognormal(15, 0.5, n),
    })


def load(name: str, asset: dict, interval: str, force_synthetic=False) -> tuple[pd.DataFrame, str]:
    """Returns (df, provenance) where provenance is 'live', 'cache' or 'synthetic'."""
    cache = _cache_path(name, interval)
    if not force_synthetic:
        try:
            if asset["source"] == "binance":
                df = fetch_binance(asset["symbol"], interval)
            else:
                df = fetch_yahoo(asset["symbol"], interval)
            if len(df) > 200:
                df.to_csv(cache, index=False)
                return df, "live"
        except Exception as e:
            print(f"  [warn] live fetch failed for {name} {interval}: {e}")
        if cache.exists():
            return pd.read_csv(cache), "cache"
    print(f"  [warn] using SYNTHETIC demo data for {name} {interval}")
    return synthetic(name, interval), "synthetic"
