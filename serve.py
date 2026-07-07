"""MARS local server — serves the dashboard AND powers the in-app features:

  * POST /api/add-asset   -> add a ticker from the dashboard UI (saves to
                             assets.json, trains + predicts it in background)
  * GET  /api/status      -> background job status
  * GET  /api/journal     -> full prediction journal
  * POST /api/refresh     -> re-run predictions for all assets

Run:  python serve.py     then open http://localhost:8765
"""
import json
import subprocess
import sys
import threading
import webbrowser
from http.server import ThreadingHTTPServer, SimpleHTTPRequestHandler

from config import ROOT, ASSETS_FILE, load_assets

PORT = 8765
JOBS = {}          # name -> "running" | "done" | "failed"
LIVE_CACHE = {}    # (asset, interval) -> (fetched_at, payload)


def run_pipeline(asset_name):
    JOBS[asset_name] = "running"
    try:
        r = subprocess.run([sys.executable, str(ROOT / "pipeline.py"),
                            "--asset", asset_name],
                           cwd=ROOT, capture_output=True, text=True, timeout=1800)
        JOBS[asset_name] = "done" if r.returncode == 0 else "failed"
        if r.returncode != 0:
            print(r.stdout[-2000:], r.stderr[-2000:])
    except Exception as e:
        JOBS[asset_name] = "failed"
        print("pipeline error:", e)


class Handler(SimpleHTTPRequestHandler):
    def __init__(self, *a, **kw):
        super().__init__(*a, directory=str(ROOT / "dashboard"), **kw)

    def _json(self, obj, code=200):
        body = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    # ---------- TradingView UDF datafeed (for Advanced Charts) ----------
    def _payload(self):
        f = ROOT / "dashboard" / "data.js"
        if not f.exists():
            return {"assets": []}
        raw = f.read_text().split("=", 1)[1].strip().strip("\x00").strip()
        obj, _ = json.JSONDecoder().raw_decode(raw)
        return obj

    def _udf(self, path, qs):
        from urllib.parse import parse_qs
        q = {k: v[0] for k, v in parse_qs(qs).items()}
        if path == "/udf/config":
            return {"supports_search": True, "supports_group_request": False,
                    "supports_marks": False, "supports_timescale_marks": False,
                    "supports_time": True,
                    "supported_resolutions": ["15", "1D"]}
        if path == "/udf/time":
            import time as _t
            return int(_t.time())
        assets = {a["asset"]: a for a in self._payload().get("assets", [])}
        if path == "/udf/search":
            needle = q.get("query", "").upper()
            return [{"symbol": n, "full_name": n, "description": n,
                     "exchange": "MARS", "ticker": n, "type": "custom"}
                    for n in assets if needle in n]
        if path == "/udf/symbols":
            n = q.get("symbol", "").upper()
            if n not in assets:
                return {"s": "error", "errmsg": "unknown symbol"}
            r = assets[n].get("kind_results", {}).get("trend") or \
                next(iter(assets[n].get("kind_results", {}).values()), {})
            last = (r or {}).get("last_price", 100)
            scale = 10000 if last < 2 else 100
            return {"name": n, "ticker": n, "description": f"{n} (MARS)",
                    "type": "custom", "session": "24x7", "timezone": "Etc/UTC",
                    "exchange": "MARS", "listed_exchange": "MARS",
                    "minmov": 1, "pricescale": scale, "has_intraday": True,
                    "intraday_multipliers": ["15"], "has_daily": True,
                    "supported_resolutions": ["15", "1D"]}
        if path == "/udf/history":
            n = q.get("symbol", "").upper()
            res = q.get("resolution", "1D")
            kind = "intraday" if res in ("15", "15m") else "trend"
            r = assets.get(n, {}).get("kind_results", {}).get(kind)
            if not r:
                return {"s": "no_data"}
            frm, to = int(float(q.get("from", 0))), int(float(q.get("to", 2**33)))
            cs = [c for c in r["candles"] if frm <= c["time"] <= to]
            if not cs:
                return {"s": "no_data", "nextTime": r["candles"][0]["time"]}
            return {"s": "ok",
                    "t": [c["time"] for c in cs], "o": [c["open"] for c in cs],
                    "h": [c["high"] for c in cs], "l": [c["low"] for c in cs],
                    "c": [c["close"] for c in cs], "v": [0] * len(cs)}
        return {"s": "error", "errmsg": "unknown udf endpoint"}

    def do_GET(self):
        if self.path.startswith("/api/live"):
            import time as _t
            from urllib.parse import urlparse, parse_qs
            q = {k: v[0] for k, v in parse_qs(urlparse(self.path).query).items()}
            name = q.get("symbol", "").upper()
            assets = load_assets()
            if name not in assets:
                return self._json({"error": f"unknown asset {name}"}, 404)
            key = (name, "1m")
            hit = LIVE_CACHE.get(key)
            if hit and _t.time() - hit[0] < 10:
                return self._json(hit[1])
            try:
                import data as dataio
                a = assets[name]
                if a["source"] == "binance":
                    df = dataio.fetch_binance(a["symbol"], "1m").tail(420)
                else:
                    df = dataio.fetch_yahoo(a["symbol"], "1m").tail(420)
                out = {"s": "ok", "candles":
                       df[["time", "open", "high", "low", "close"]]
                       .astype({"time": int}).to_dict("records")}
            except Exception as e:
                out = {"s": "error", "error": str(e)[:200]}
            LIVE_CACHE[key] = (_t.time(), out)
            return self._json(out)
        if self.path.startswith("/udf/"):
            path, _, qs = self.path.partition("?")
            return self._json(self._udf(path, qs))
        if self.path == "/api/status":
            return self._json({"jobs": JOBS, "assets": list(load_assets())})
        if self.path == "/api/journal":
            jf = ROOT / "reports" / "journal.json"
            entries = json.loads(jf.read_text()) if jf.exists() else []
            return self._json({"entries": entries[::-1]})
        return super().do_GET()

    def do_POST(self):
        length = int(self.headers.get("Content-Length", 0))
        try:
            body = json.loads(self.rfile.read(length) or b"{}")
        except Exception:
            return self._json({"error": "bad json"}, 400)

        if self.path == "/api/add-asset":
            name = (body.get("name") or "").strip().upper()
            symbol = (body.get("symbol") or name).strip()
            source = body.get("source", "yahoo")
            if not name or source not in ("yahoo", "binance"):
                return self._json({"error": "need name + source yahoo|binance"}, 400)
            assets = load_assets()
            assets[name] = {"source": source, "symbol": symbol,
                            "kind": body.get("kind", "custom"),
                            "news_query": body.get("news_query") or name}
            ASSETS_FILE.write_text(json.dumps(assets, indent=1))
            threading.Thread(target=run_pipeline, args=(name,), daemon=True).start()
            return self._json({"ok": True, "message":
                               f"{name} added — training in background (1-3 min). "
                               "Reload the page when status says done."})

        if self.path == "/api/remove-asset":
            name = (body.get("name") or "").strip().upper()
            assets = load_assets()
            if name not in assets:
                return self._json({"error": f"{name} not found"}, 404)
            assets.pop(name)
            ASSETS_FILE.write_text(json.dumps(assets, indent=1))
            # quick no-train run of any remaining asset rebuilds data.js without it
            if assets:
                first = next(iter(assets))
                threading.Thread(target=lambda: subprocess.run(
                    [sys.executable, str(ROOT / "pipeline.py"), "--asset", first,
                     "--no-train"], cwd=ROOT, capture_output=True, timeout=600),
                    daemon=True).start()
            return self._json({"ok": True,
                               "message": f"{name} removed — reload the page in ~30s."})

        if self.path == "/api/refresh":
            threading.Thread(target=lambda: [run_pipeline(n) for n in load_assets()],
                             daemon=True).start()
            return self._json({"ok": True, "message": "refresh started"})
        return self._json({"error": "unknown endpoint"}, 404)

    def log_message(self, fmt, *args):
        pass


if __name__ == "__main__":
    data_js = ROOT / "dashboard" / "data.js"
    if not data_js.exists():
        print("No data yet -> run:  python pipeline.py   (first run trains, ~a few min)")
    elif b'"provenance": "synthetic"' in data_js.read_bytes() or b'"synthetic"' in data_js.read_bytes():
        print("NOTE: dashboard currently holds demo data. Run  python pipeline.py")
        print("      (or click Refresh in the UI) to pull real market data.")
    print(f"MARS dashboard -> http://localhost:{PORT}   (Ctrl+C stops the server)")
    try:
        webbrowser.open(f"http://localhost:{PORT}")
    except Exception:
        pass
    try:
        ThreadingHTTPServer(("127.0.0.1", PORT), Handler).serve_forever()
    except KeyboardInterrupt:
        print("\nMARS server stopped.")
