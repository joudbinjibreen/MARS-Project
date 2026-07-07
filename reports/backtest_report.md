# Trend Oracle — Walk-Forward Backtest Report
Generated: 2026-07-07 06:37 UTC

## NVDA — trend  (synthetic data)

- Mean accuracy (3-class): **43.6%** (random baseline ≈ 33%, majority-class varies)
- Directional hit-rate (non-flat calls): **47.5%**
- Simulated cumulative PnL (1 unit/trade): **-359.2%**
- Folds: 4, out-of-sample bars: 1128

**Suggested modifications:**

- Accuracy below class-balance baseline -> reduce model size or add regularization; consider longer FLAT_BAND to filter noise.
- Directional hit-rate near coin-flip -> raise the confidence threshold before acting (e.g. only trade conf > 0.55), and add cross-asset features (SPY/BTC correlation).
- Negative simulated PnL -> DO NOT trade this configuration. Use it only as one input among many.
- !! Results are on SYNTHETIC demo data - rerun on a machine with internet access for real metrics.

---
*No prediction model is reliably profitable. Treat every number above as an estimate with wide error bars. Not financial advice.*