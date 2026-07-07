"""Prediction journal + self-learning.

Every prediction is logged. When its horizon elapses, the outcome is resolved
(success/fail) against actual prices. The journal then feeds back into the
system two ways:
  1. CALIBRATION - rolling per-asset accuracy shrinks displayed confidence
     when the model has been wrong lately (empirical-Bayes style).
  2. FINE-TUNING - resolved windows are replayed as extra training samples,
     with failed predictions weighted higher so the model corrects itself.
"""
import json
import time

from config import ROOT

JOURNAL = ROOT / "reports" / "journal.json"


def _load():
    if JOURNAL.exists():
        return json.loads(JOURNAL.read_text())
    return []


def _save(entries):
    JOURNAL.write_text(json.dumps(entries, indent=1))


def log_prediction(asset, horizon_kind, bar_time, horizon_bars, bar_seconds,
                   direction, confidence, expected_return, price_now, explanation):
    entries = _load()
    entries.append({
        "id": f"{asset}-{horizon_kind}-{bar_time}",
        "asset": asset, "kind": horizon_kind, "made_at": int(time.time()),
        "bar_time": int(bar_time), "resolve_after": int(bar_time + horizon_bars * bar_seconds),
        "direction": direction, "confidence": round(float(confidence), 4),
        "expected_return": round(float(expected_return), 5),
        "price_now": float(price_now), "explanation": explanation,
        "status": "open", "actual_return": None, "success": None,
    })
    # de-dup on id (re-runs)
    seen, out = set(), []
    for e in reversed(entries):
        if e["id"] not in seen:
            seen.add(e["id"]); out.append(e)
    _save(list(reversed(out)))


def resolve(asset, df):
    """Mark open predictions as success/fail using price history df (time, close)."""
    entries = _load()
    prices = dict(zip(df["time"].astype(int), df["close"]))
    times = sorted(prices)
    changed = 0
    for e in entries:
        if e["asset"] != asset or e["status"] != "open":
            continue
        due = e["resolve_after"]
        later = [t for t in times if t >= due]
        if not later:
            continue
        actual = prices[later[0]] / e["price_now"] - 1
        if abs(actual) > 0.5:
            # price universe changed (e.g. demo -> real data): void, don't score
            e["status"] = "void"
            e["success"] = None
            changed += 1
            continue
        e["actual_return"] = round(actual, 5)
        e["status"] = "resolved"
        if e["direction"] == "flat":
            e["success"] = abs(actual) < abs(e["expected_return"]) + 0.005
        else:
            e["success"] = (actual > 0) == (e["direction"] == "up")
        changed += 1
    if changed:
        _save(entries)
    return changed


def calibration(asset, kind, window=30):
    """Rolling accuracy -> confidence multiplier in [0.5, 1.1]."""
    resolved = [e for e in _load()
                if e["asset"] == asset and e["kind"] == kind and e["status"] == "resolved"]
    if len(resolved) < 5:
        return 1.0, None
    recent = resolved[-window:]
    acc = sum(1 for e in recent if e["success"]) / len(recent)
    # shrink toward 1.0 with small samples
    k = min(1.0, len(recent) / window)
    mult = 1.0 + k * ((acc - 0.5) * 1.2)
    return max(0.5, min(1.1, mult)), round(acc, 3)


def stats():
    entries = _load()
    resolved = [e for e in entries if e["status"] == "resolved"]
    out = {"total": len(entries), "resolved": len(resolved), "open": len(entries) - len(resolved)}
    if resolved:
        out["accuracy"] = round(sum(1 for e in resolved if e["success"]) / len(resolved), 3)
        by = {}
        for e in resolved:
            key = f'{e["asset"]}/{e["kind"]}'
            by.setdefault(key, []).append(e["success"])
        out["by_asset"] = {k: round(sum(v) / len(v), 3) for k, v in by.items()}
    return out


def recent(n=50):
    return _load()[-n:]
