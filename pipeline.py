"""End-to-end pipeline: data -> features -> train/fine-tune -> predict ->
explain -> journal -> dashboard JSON.

Usage:
  python pipeline.py                # train + predict all assets, both horizons
  python pipeline.py --asset NVDA   # single asset
  python pipeline.py --no-train     # predict with saved models
  python pipeline.py --synthetic    # force synthetic data (offline demo)
"""
import argparse
import json
import time

import numpy as np
import torch

from config import (ASSETS, DAILY_LOOKBACK, TREND_HORIZON, INTRADAY_INTERVAL,
                    INTRADAY_LOOKBACK, INTRADAY_HORIZON, EPOCHS, BATCH_SIZE, LR,
                    FLAT_BAND, MODEL_DIR, DASHBOARD_DATA, NEWS_QUERIES)
import data as dataio
import features
import journal
from explain import explain
from model import TrendLSTM, train_model, predict_one, saliency
from news import fetch_news, aggregate_sentiment

HORIZONS = {
    "trend":    {"interval": "1d", "lookback": DAILY_LOOKBACK,
                 "horizon": TREND_HORIZON, "bar_seconds": 86400},
    "intraday": {"interval": INTRADAY_INTERVAL, "lookback": INTRADAY_LOOKBACK,
                 "horizon": INTRADAY_HORIZON, "bar_seconds": 900},
}
DIRS = ["down", "flat", "up"]


def model_path(name, kind):
    return MODEL_DIR / f"{name}_{kind}.pt"


def journal_sample_weights(name, kind, times, horizon_bars, bar_seconds):
    """Weight resolved-failed prediction windows 3x so the model relearns them."""
    w = np.ones(len(times), dtype=np.float32)
    fails = [e for e in journal.recent(500)
             if e["asset"] == name and e["kind"] == kind
             and e["status"] == "resolved" and not e["success"]]
    fail_times = {e["bar_time"] for e in fails}
    for i, t in enumerate(times):
        if int(t) in fail_times:
            w[i] = 3.0
    return w


def run_asset(name, asset, do_train=True, force_synthetic=False):
    print(f"\n=== {name} ===")
    news_items = []
    try:
        news_items = fetch_news(asset.get("news_query") or NEWS_QUERIES.get(name, name))
    except Exception as e:
        print(f"  [warn] news unavailable: {e}")
    sent = aggregate_sentiment(news_items)
    print(f"  news: {len(news_items)} items, weighted sentiment {sent:+.3f}")

    out = {"asset": name, "kind_results": {}, "news": news_items[:12],
           "sentiment": round(sent, 3)}

    for kind, hp in HORIZONS.items():
        df, prov = dataio.load(name, asset, hp["interval"], force_synthetic)
        journal.resolve(name, df)   # self-learning: settle past predictions
        feat = features.compute(df, sentiment=sent)
        X, y, fwd = features.make_windows(feat, df["close"], hp["lookback"],
                                          hp["horizon"], FLAT_BAND)
        if len(X) < 120:
            print(f"  [skip] {kind}: only {len(X)} windows")
            continue

        mp = model_path(name, kind)
        marker = mp.with_suffix(".src")   # what data the saved model was trained on
        prev_src = marker.read_text().strip() if marker.exists() else None
        init = None
        if mp.exists():
            try:
                init = torch.load(mp, weights_only=True)
            except TypeError:  # older torch
                init = torch.load(mp, map_location="cpu")
        if init is not None and prev_src == "synthetic" and prov != "synthetic":
            print("  [info] saved model was demo-trained -> retraining from scratch on real data")
            init = None
        if do_train or init is None:
            times = df["time"].iloc[hp["lookback"]:len(X) + hp["lookback"]].to_numpy()
            sw = journal_sample_weights(name, kind, times, hp["horizon"], hp["bar_seconds"])
            epochs = EPOCHS if init is None else max(8, EPOCHS // 4)  # fine-tune faster
            model, metrics = train_model(X, y, fwd, epochs, LR, BATCH_SIZE,
                                         init_state=init, sample_weights=sw)
            torch.save(model.state_dict(), mp)
            marker.write_text(prov)
        else:
            model = TrendLSTM(X.shape[-1]); model.load_state_dict(init)
            metrics = {"val_acc": None, "note": "loaded saved model"}

        # live prediction on the most recent window
        window = feat.to_numpy(dtype=np.float32)[-hp["lookback"]:]
        probs, exp_ret = predict_one(model, window)
        sal = saliency(model, window)
        raw_dir = DIRS[int(np.argmax(probs))]

        # journal-based calibration (self-learning feedback #2)
        mult, rolling_acc = journal.calibration(name, kind)
        conf = float(np.max(probs)) * mult
        direction = raw_dir if conf > 0.40 else "flat"

        exp = explain(window, sal, probs, exp_ret, direction, news_items)
        last = df.iloc[-1]
        journal.log_prediction(name, kind, last["time"], hp["horizon"],
                               hp["bar_seconds"], direction, conf, exp_ret,
                               last["close"], exp["summary"])

        n_show = 250 if kind == "trend" else 300
        out["kind_results"][kind] = {
            "provenance": prov, "metrics": metrics,
            "direction": direction, "confidence": round(conf, 3),
            "raw_confidence": round(float(np.max(probs)), 3),
            "calibration_multiplier": round(mult, 3), "rolling_accuracy": rolling_acc,
            "expected_return": round(exp_ret, 5),
            "horizon_label": f"next {hp['horizon']} x {hp['interval']} bars",
            "explanation": exp,
            "candles": df.tail(n_show)[["time", "open", "high", "low", "close"]]
                         .astype({"time": int}).to_dict("records"),
            "last_price": float(last["close"]), "last_time": int(last["time"]),
        }
        print(f"  {kind}: {direction} conf={conf:.2f} expret={exp_ret:+.3%} "
              f"val_acc={metrics.get('val_acc')} [{prov} data]")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--asset", default=None)
    ap.add_argument("--no-train", action="store_true")
    ap.add_argument("--synthetic", action="store_true")
    args = ap.parse_args()

    results, targets = [], ASSETS
    if args.asset:
        targets = {args.asset: ASSETS[args.asset]}
    for name, asset in targets.items():
        try:
            results.append(run_asset(name, asset, not args.no_train, args.synthetic))
        except Exception as e:
            import traceback; traceback.print_exc()
            print(f"  [error] {name}: {e}")

    # merge with previous runs so single-asset runs don't wipe the dashboard
    prev = {}
    if DASHBOARD_DATA.exists():
        try:
            prev_json = DASHBOARD_DATA.read_text().split("=", 1)[1]
            prev = {a["asset"]: a for a in json.loads(prev_json)["assets"]}
        except Exception:
            pass
    for r in results:
        prev[r["asset"]] = r
    ordered = [prev[n] for n in ASSETS if n in prev]
    import fx
    payload = {"generated_at": int(time.time()), "assets": ordered,
               "journal_stats": journal.stats(),
               "journal_entries": journal.recent(200)[::-1],
               "fx": fx.get_rates()}
    DASHBOARD_DATA.write_text("window.ORACLE_DATA = " + json.dumps(payload))
    print(f"\nDashboard data -> {DASHBOARD_DATA}")
    print("Journal:", journal.stats())


if __name__ == "__main__":
    main()
