# MARS AI Chart Analysis & Prediction

LSTM-based market prediction with news sentiment, self-learning, explanations,
and a TradingView (Lightweight Charts, open source) dashboard.

**Assets:** NVDA, BTC, ETH, EUR/USD, Gold — edit `config.py` to add more.
**Horizons:** multi-day trend (next 10 daily bars) and intraday (next 2 hours of 15-min bars).

## Quick start

```bash
pip install -r requirements.txt
python pipeline.py            # fetch data + news, train, predict, build dashboard
python serve.py               # then open http://localhost:8765
```

Opening `dashboard/index.html` directly also works, but the **Add asset**
button and live journal refresh need `serve.py` running.

## What each part does

| File | Purpose |
|---|---|
| `pipeline.py` | End-to-end run: data → features → train/fine-tune → predict → explain → dashboard |
| `data.py` | Live data: Yahoo Finance (stocks/forex/gold), Binance (crypto). Falls back to cache, then labeled synthetic demo data |
| `features.py` | Named technical indicators (RSI, MACD, Bollinger, EMAs, volume, volatility…) |
| `news.py` | Multi-source news (Google News + Bing RSS = thousands of outlets) with **source credibility ratings** and recency decay; VADER sentiment |
| `model.py` | 2-layer LSTM, two heads: direction (down/flat/up) + expected return; gradient saliency for attribution |
| `explain.py` | Turns saliency + indicator readings + news into plain-language "why up / why down" |
| `journal.py` | **Self-learning**: logs every prediction, resolves it against reality, then (1) recalibrates confidence from rolling accuracy and (2) re-weights failed predictions 3× in fine-tuning |
| `backtest.py` | Walk-forward backtest → `reports/backtest_report.md` with metrics + suggested modifications |
| `monitor.py` | Live paper-trading test: `python monitor.py --hours 4` predicts every 15 min, learns from results, writes `reports/live_test_report.md` |
| `serve.py` | Local server powering in-app features: **request/add assets from the UI**, journal API, refresh |
| `assets.json` | Your asset list — edited automatically by the Add-asset feature |
| `fx.py` | Currency rates for the dashboard's **currency switcher** (14 currencies) |
| `dashboard/index.html` | Open-source TradingView Lightweight Charts UI: candles, AI projection line, confidence, bullish/bearish factors, news with credibility badges, journal stats, **journal viewer**, **add-asset form**, **currency switcher** |

## Typical workflow

```bash
python pipeline.py                 # first full training (~minutes)
python backtest.py                 # honest evaluation report
python monitor.py --hours 4        # your "few hours" live test
python pipeline.py --no-train      # quick refresh of predictions
```

## How the self-learning works

1. Every prediction is journaled with price, direction, confidence, and reasoning.
2. When its horizon passes, it's marked success/fail against the actual price.
3. Confidence shown to you = model confidence × rolling-accuracy calibration
   (a model that's been wrong lately gets muted).
4. On the next training run, windows where the model failed are weighted 3×,
   so it focuses on its mistakes.

## Honest limitations

- Directional accuracy of good models on liquid markets is typically 52–58%,
  not 90%. If the backtest report shows a coin-flip, believe it.
- Headline sentiment is a weak, lagging signal; credibility weighting helps
  but does not create foresight.
- Yahoo intraday history is limited to ~60 days; crypto (Binance) is deeper.
- **This is a research tool, not financial advice. Never trade money you
  can't afford to lose based on a model.**
disclaimer: the tool is for educational purposes only
