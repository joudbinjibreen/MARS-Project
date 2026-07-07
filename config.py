"""Central configuration for MARS."""
import json as _json
import pathlib as _pl

ASSETS_FILE = _pl.Path(__file__).parent / "assets.json"

DEFAULT_ASSETS = {
    # name: dict(source, symbol, kind)
    "NVDA":    {"source": "yahoo",   "symbol": "NVDA",      "kind": "stock"},
    "BTCUSD":  {"source": "binance", "symbol": "BTCUSDT",   "kind": "crypto"},
    "ETHUSD":  {"source": "binance", "symbol": "ETHUSDT",   "kind": "crypto"},
    "EURUSD":  {"source": "yahoo",   "symbol": "EURUSD=X",  "kind": "forex"},
    "GOLD":    {"source": "yahoo",   "symbol": "GC=F",      "kind": "commodity"},
}


def load_assets():
    """Assets are editable at runtime: the dashboard 'request asset' feature
    (serve.py) appends to assets.json."""
    if ASSETS_FILE.exists():
        try:
            return _json.loads(ASSETS_FILE.read_text())
        except Exception:
            pass
    return dict(DEFAULT_ASSETS)


ASSETS = load_assets()

# Horizons
DAILY_LOOKBACK = 60          # bars fed to LSTM
TREND_HORIZON = 10           # predict direction of next 10 daily bars
INTRADAY_INTERVAL = "15m"    # intraday bar size
INTRADAY_LOOKBACK = 64       # 64 x 15m = 16 hours of context
INTRADAY_HORIZON = 8         # predict next 8 x 15m = 2 hours

# Model
HIDDEN_SIZE = 64
NUM_LAYERS = 2
DROPOUT = 0.25
import os
EPOCHS = int(os.environ.get("ORACLE_EPOCHS", 40))
BATCH_SIZE = 64
LR = 1e-3
FLAT_BAND = 0.0015           # |return| below this = "flat" class (per bar, scaled by horizon)

# News
NEWS_QUERIES = {
    "NVDA":   "Nvidia NVDA stock",
    "BTCUSD": "Bitcoin BTC price",
    "ETHUSD": "Ethereum ETH price",
    "EURUSD": "EUR USD euro dollar forex",
    "GOLD":   "gold price XAU",
}
NEWS_MAX_ITEMS = 25
NEWS_HALF_LIFE_HOURS = 24    # recency weighting for sentiment

# Paths
import pathlib
ROOT = pathlib.Path(__file__).parent
DATA_DIR = ROOT / "data"
MODEL_DIR = ROOT / "models"
DASHBOARD_DATA = ROOT / "dashboard" / "data.js"
REPORT_PATH = ROOT / "reports"
for p in (DATA_DIR, MODEL_DIR, REPORT_PATH, DASHBOARD_DATA.parent):
    p.mkdir(parents=True, exist_ok=True)
