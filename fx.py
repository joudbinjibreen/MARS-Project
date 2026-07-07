"""Currency conversion rates for the dashboard's currency switcher.

Tries a live free API first; falls back to cached, then approximate
static rates (flagged so the UI can show a warning).
"""
import json
import urllib.request

from config import DATA_DIR

FX_CACHE = DATA_DIR / "fx_rates.json"

# Approximate fallback (per 1 USD). Flagged as approximate in the UI.
STATIC_RATES = {
    "USD": 1.0, "EUR": 0.90, "GBP": 0.77, "JPY": 152.0, "CHF": 0.87,
    "SAR": 3.75, "AED": 3.67, "JOD": 0.71, "EGP": 49.0, "TRY": 39.0,
    "INR": 85.0, "CNY": 7.2, "CAD": 1.38, "AUD": 1.52,
}
SYMBOLS = {
    "USD": "$", "EUR": "€", "GBP": "£", "JPY": "¥", "CHF": "Fr",
    "SAR": "﷼", "AED": "د.إ", "JOD": "JD", "EGP": "E£", "TRY": "₺",
    "INR": "₹", "CNY": "¥", "CAD": "C$", "AUD": "A$",
}


def get_rates():
    """Returns {"rates": {...}, "symbols": {...}, "provenance": "live|cache|static"}."""
    try:
        with urllib.request.urlopen("https://open.er-api.com/v6/latest/USD",
                                    timeout=15) as r:
            data = json.loads(r.read())
        rates = {k: data["rates"][k] for k in STATIC_RATES if k in data["rates"]}
        FX_CACHE.write_text(json.dumps(rates))
        return {"rates": rates, "symbols": SYMBOLS, "provenance": "live"}
    except Exception:
        pass
    if FX_CACHE.exists():
        try:
            return {"rates": json.loads(FX_CACHE.read_text()),
                    "symbols": SYMBOLS, "provenance": "cache"}
        except Exception:
            pass
    return {"rates": dict(STATIC_RATES), "symbols": SYMBOLS, "provenance": "static"}
