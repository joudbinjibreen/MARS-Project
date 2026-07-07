"""Technical-indicator feature engineering. Each feature is named so the
explanation engine can attribute predictions back to human concepts."""
import numpy as np
import pandas as pd

FEATURE_NAMES = [
    "ret_1", "ret_5", "ret_20",          # momentum at 3 scales
    "rsi_14",                            # overbought/oversold
    "macd_hist",                         # trend acceleration
    "bb_pos",                            # position inside Bollinger bands
    "atr_norm",                          # volatility
    "ema_gap_20", "ema_gap_50",          # price vs trend lines
    "vol_z",                             # unusual volume
    "hl_range",                          # bar range
    "sentiment",                         # news sentiment (appended later)
]

# Human-readable templates used by the explanation engine
FEATURE_STORIES = {
    "ret_1":      ("short-term momentum", "the last bar moved {dir}"),
    "ret_5":      ("recent momentum", "price momentum over the last 5 bars is {dir}"),
    "ret_20":     ("medium-term momentum", "the 20-bar trend is {dir}"),
    "rsi_14":     ("RSI", "RSI is at {val:.0f} ({state})"),
    "macd_hist":  ("MACD", "MACD histogram is {dir}, suggesting the trend is {accel}"),
    "bb_pos":     ("Bollinger position", "price sits in the {state} of its Bollinger band"),
    "atr_norm":   ("volatility", "volatility (ATR) is {state}"),
    "ema_gap_20": ("20-EMA", "price is {dir_above} its 20-bar average"),
    "ema_gap_50": ("50-EMA", "price is {dir_above} its 50-bar average"),
    "vol_z":      ("volume", "trading volume is {state}"),
    "hl_range":   ("bar range", "bar ranges are {state}"),
    "sentiment":  ("news sentiment", "recent news sentiment is {state}"),
}


def _rsi(close: pd.Series, n=14):
    d = close.diff()
    up = d.clip(lower=0).ewm(alpha=1 / n, adjust=False).mean()
    dn = (-d.clip(upper=0)).ewm(alpha=1 / n, adjust=False).mean()
    rs = up / dn.replace(0, np.nan)
    return (100 - 100 / (1 + rs)).fillna(50)


def compute(df: pd.DataFrame, sentiment: float = 0.0) -> pd.DataFrame:
    c, h, l, v = df["close"], df["high"], df["low"], df["volume"]
    f = pd.DataFrame(index=df.index)
    f["ret_1"] = c.pct_change()
    f["ret_5"] = c.pct_change(5)
    f["ret_20"] = c.pct_change(20)
    f["rsi_14"] = _rsi(c) / 100.0
    ema12, ema26 = c.ewm(span=12).mean(), c.ewm(span=26).mean()
    macd = ema12 - ema26
    f["macd_hist"] = (macd - macd.ewm(span=9).mean()) / c
    ma20, sd20 = c.rolling(20).mean(), c.rolling(20).std()
    f["bb_pos"] = ((c - ma20) / (2 * sd20)).clip(-1.5, 1.5)
    tr = pd.concat([h - l, (h - c.shift()).abs(), (l - c.shift()).abs()], axis=1).max(axis=1)
    f["atr_norm"] = tr.rolling(14).mean() / c
    f["ema_gap_20"] = c / c.ewm(span=20).mean() - 1
    f["ema_gap_50"] = c / c.ewm(span=50).mean() - 1
    f["vol_z"] = ((v - v.rolling(20).mean()) / v.rolling(20).std()).clip(-4, 4).fillna(0)
    f["hl_range"] = (h - l) / c
    f["sentiment"] = sentiment  # constant across window; latest news applies to "now"
    return f


def make_windows(feat: pd.DataFrame, close: pd.Series, lookback: int,
                 horizon: int, flat_band: float):
    """Returns X [n, lookback, F], y [n] (0=down 1=flat 2=up), fwd_ret [n]."""
    f = feat.to_numpy(dtype=np.float32)
    c = close.to_numpy(dtype=np.float64)
    X, y, fwd = [], [], []
    band = flat_band * np.sqrt(horizon)
    for i in range(lookback, len(f) - horizon):
        w = f[i - lookback:i]
        if np.isnan(w).any():
            continue
        r = c[i + horizon] / c[i] - 1
        X.append(w)
        y.append(0 if r < -band else (2 if r > band else 1))
        fwd.append(r)
    return np.array(X), np.array(y), np.array(fwd, dtype=np.float32)
