"""Walk-forward backtest + evaluation report.

Simulates 'a few hours of live testing' compressed: the model is repeatedly
trained on past data only, predicts forward, and every prediction is scored.
Produces reports/backtest_report.md with metrics and concrete modification
suggestions.

Usage: python backtest.py [--asset NVDA] [--kind trend|intraday] [--synthetic]
"""
import argparse
import time

import numpy as np

from config import ASSETS, FLAT_BAND, REPORT_PATH, EPOCHS, BATCH_SIZE, LR
import data as dataio
import features
from model import train_model, predict_one
from pipeline import HORIZONS, DIRS


def walk_forward(name, asset, kind, force_synthetic=False, folds=4):
    hp = HORIZONS[kind]
    df, prov = dataio.load(name, asset, hp["interval"], force_synthetic)
    feat = features.compute(df, sentiment=0.0)   # no look-ahead news in backtest
    X, y, fwd = features.make_windows(feat, df["close"], hp["lookback"],
                                      hp["horizon"], FLAT_BAND)
    n = len(X)
    if n < 300:
        return None
    fold_size = n // (folds + 1)
    rows = []
    state = None
    for k in range(folds):
        tr_end = fold_size * (k + 1)
        te_end = min(tr_end + fold_size, n)
        model, m = train_model(X[:tr_end], y[:tr_end], fwd[:tr_end],
                               epochs=max(10, EPOCHS // 2), lr=LR,
                               batch_size=BATCH_SIZE, init_state=state, verbose=False)
        state = model.state_dict()
        # score out-of-sample fold
        preds, confs = [], []
        for i in range(tr_end, te_end):
            p, _ = predict_one(model, X[i])
            preds.append(int(np.argmax(p))); confs.append(float(np.max(p)))
        preds, confs = np.array(preds), np.array(confs)
        yt, ft = y[tr_end:te_end], fwd[tr_end:te_end]
        nz = preds != 1
        hit = float(((preds[nz] == 2) == (ft[nz] > 0)).mean()) if nz.any() else np.nan
        # simple strategy PnL: go with prediction, hold horizon
        pnl = np.where(preds == 2, ft, np.where(preds == 0, -ft, 0.0))
        rows.append({
            "fold": k + 1, "n": len(yt),
            "acc": float((preds == yt).mean()),
            "hit_nonflat": hit, "trades": int(nz.sum()),
            "avg_pnl_per_trade": float(pnl[nz].mean()) if nz.any() else 0.0,
            "cum_pnl": float(pnl.sum()),
            "high_conf_acc": float((preds[confs > .55] == yt[confs > .55]).mean())
                             if (confs > .55).any() else np.nan,
        })
        print(f"  fold {k+1}: acc={rows[-1]['acc']:.3f} hit={hit:.3f} "
              f"cum_pnl={rows[-1]['cum_pnl']:+.3f}")
    return {"asset": name, "kind": kind, "provenance": prov, "folds": rows}


def suggestions(res):
    s = []
    accs = [r["acc"] for r in res["folds"]]
    hits = [r["hit_nonflat"] for r in res["folds"] if not np.isnan(r["hit_nonflat"])]
    pnls = [r["cum_pnl"] for r in res["folds"]]
    if np.mean(accs) < 0.45:
        s.append("Accuracy below class-balance baseline -> reduce model size or "
                 "add regularization; consider longer FLAT_BAND to filter noise.")
    if hits and np.mean(hits) < 0.53:
        s.append("Directional hit-rate near coin-flip -> raise the confidence "
                 "threshold before acting (e.g. only trade conf > 0.55), and add "
                 "cross-asset features (SPY/BTC correlation).")
    if hits and np.mean(hits) >= 0.55:
        s.append("Directional edge detected -> consider position sizing "
                 "proportional to confidence (Kelly-fraction capped at 25%).")
    if len(accs) > 1 and (max(accs) - min(accs)) > 0.15:
        s.append("Large variance across folds -> model unstable in regime shifts; "
                 "increase fine-tune frequency (retrain daily) and shorten lookback.")
    if np.sum(pnls) < 0:
        s.append("Negative simulated PnL -> DO NOT trade this configuration. "
                 "Use it only as one input among many.")
    if res["provenance"] == "synthetic":
        s.append("!! Results are on SYNTHETIC demo data - rerun on a machine with "
                 "internet access for real metrics.")
    return s or ["Configuration looks reasonable; keep monitoring the journal accuracy."]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--asset", default=None)
    ap.add_argument("--kind", default=None, choices=[None, "trend", "intraday"])
    ap.add_argument("--synthetic", action="store_true")
    args = ap.parse_args()

    targets = {args.asset: ASSETS[args.asset]} if args.asset else ASSETS
    kinds = [args.kind] if args.kind else ["trend", "intraday"]
    results = []
    for name, asset in targets.items():
        for kind in kinds:
            print(f"\n=== backtest {name} / {kind} ===")
            try:
                r = walk_forward(name, asset, kind, args.synthetic)
                if r:
                    results.append(r)
            except Exception as e:
                print(f"  [error] {e}")

    lines = ["# MARS — Walk-Forward Backtest Report",
             f"Generated: {time.strftime('%Y-%m-%d %H:%M UTC', time.gmtime())}", ""]
    for r in results:
        accs = [f["acc"] for f in r["folds"]]
        hits = [f["hit_nonflat"] for f in r["folds"] if not np.isnan(f["hit_nonflat"])]
        pnl = sum(f["cum_pnl"] for f in r["folds"])
        lines += [f"## {r['asset']} — {r['kind']}  ({r['provenance']} data)",
                  "",
                  f"- Mean accuracy (3-class): **{np.mean(accs):.1%}** "
                  f"(random baseline ≈ 33%, majority-class varies)",
                  f"- Directional hit-rate (non-flat calls): **{np.mean(hits):.1%}**"
                  if hits else "- No non-flat calls made",
                  f"- Simulated cumulative PnL (1 unit/trade): **{pnl:+.1%}**",
                  f"- Folds: {len(r['folds'])}, out-of-sample bars: "
                  f"{sum(f['n'] for f in r['folds'])}",
                  "", "**Suggested modifications:**", ""]
        lines += [f"- {x}" for x in suggestions(r)]
        lines.append("")
    lines += ["---", "*No prediction model is reliably profitable. Treat every "
              "number above as an estimate with wide error bars. Not financial advice.*"]
    out = REPORT_PATH / "backtest_report.md"
    out.write_text("\n".join(lines))
    print(f"\nReport -> {out}")


if __name__ == "__main__":
    main()
