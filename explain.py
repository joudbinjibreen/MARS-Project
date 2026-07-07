"""Explanation engine: converts model saliency + indicator readings + news
into a human-readable 'why up / why down' narrative."""
import numpy as np

from features import FEATURE_NAMES, FEATURE_STORIES


def _describe(name, value, contribution):
    dir_word = "positive" if contribution > 0 else "negative"
    if name == "rsi_14":
        rsi = value * 100
        state = "overbought" if rsi > 70 else ("oversold" if rsi < 30 else "neutral")
        return FEATURE_STORIES[name][1].format(val=rsi, state=state)
    if name == "macd_hist":
        return FEATURE_STORIES[name][1].format(
            dir="rising" if value > 0 else "falling",
            accel="accelerating" if value > 0 else "losing steam")
    if name == "bb_pos":
        state = "upper part" if value > 0.4 else ("lower part" if value < -0.4 else "middle")
        return FEATURE_STORIES[name][1].format(state=state)
    if name in ("ema_gap_20", "ema_gap_50"):
        return FEATURE_STORIES[name][1].format(dir_above="above" if value > 0 else "below")
    if name == "vol_z":
        state = "unusually high" if value > 1.5 else ("unusually low" if value < -1.5 else "normal")
        return FEATURE_STORIES[name][1].format(state=state)
    if name in ("atr_norm", "hl_range"):
        return FEATURE_STORIES[name][1].format(state="elevated" if value > 0.03 else "moderate")
    if name == "sentiment":
        state = ("strongly positive" if value > 0.35 else "positive" if value > 0.1
                 else "strongly negative" if value < -0.35 else "negative" if value < -0.1
                 else "mixed/neutral")
        return FEATURE_STORIES[name][1].format(state=state)
    if name.startswith("ret"):
        return FEATURE_STORIES[name][1].format(dir="up" if value > 0 else "down")
    return f"{name} is {dir_word}"


def explain(window, sal, probs, expected_return, direction, news_items, top_k=4):
    """Build explanation dict from saliency vector and latest feature values."""
    latest = window[-1]                       # last bar's feature values
    order = np.argsort(-np.abs(sal))
    bullish, bearish = [], []
    for idx in order[:top_k + 3]:
        name = FEATURE_NAMES[idx]
        text = _describe(name, float(latest[idx]), float(sal[idx]))
        item = {"factor": FEATURE_STORIES[name][0], "detail": text,
                "impact": round(float(sal[idx]), 4)}
        (bullish if sal[idx] > 0 else bearish).append(item)
    bullish, bearish = bullish[:top_k], bearish[:top_k]

    top_news = [n for n in news_items if abs(n["sentiment"]) > 0.15][:3]
    news_drivers = [{
        "title": n["title"], "source": n["source"], "link": n["link"],
        "sentiment": n["sentiment"], "credibility": n["credibility"],
        "stance": "supports upside" if n["sentiment"] > 0 else "supports downside",
    } for n in top_news]

    conf = float(max(probs))
    verdict = {"up": "LIKELY UP", "down": "LIKELY DOWN", "flat": "SIDEWAYS / NO EDGE"}[direction]
    summary = (f"{verdict} — model gives {conf:.0%} confidence, expected move "
               f"{expected_return:+.2%}. "
               + (f"Main bullish force: {bullish[0]['detail']}. " if bullish else "")
               + (f"Main bearish force: {bearish[0]['detail']}." if bearish else ""))

    return {"summary": summary, "bullish_factors": bullish, "bearish_factors": bearish,
            "news_drivers": news_drivers}
