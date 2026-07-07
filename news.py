"""Multi-source news ingestion with source-credibility weighting.

Sources: Google News RSS (aggregates thousands of outlets), Bing News RSS,
Yahoo Finance RSS, plus crypto-native feeds. Each headline is scored with
VADER sentiment, then weighted by (source credibility x recency decay).
"""
import re
import time
import email.utils
import urllib.parse
import urllib.request

from config import NEWS_MAX_ITEMS, NEWS_HALF_LIFE_HOURS

# Credibility tiers (0..1). Unknown sources get DEFAULT_CRED.
CREDIBILITY = {
    # tier 1 — wire services / top financial press
    "reuters": 1.0, "bloomberg": 1.0, "wsj": 0.95, "wall street journal": 0.95,
    "financial times": 0.95, "ft.com": 0.95, "associated press": 0.95, "ap news": 0.95,
    # tier 2 — major business media
    "cnbc": 0.85, "marketwatch": 0.8, "barron": 0.85, "the economist": 0.9,
    "forbes": 0.7, "business insider": 0.6, "yahoo finance": 0.7, "investing.com": 0.6,
    "seeking alpha": 0.55, "morningstar": 0.8, "nasdaq": 0.7,
    # tier 2 — crypto native
    "coindesk": 0.75, "cointelegraph": 0.6, "the block": 0.75, "decrypt": 0.6,
    # tier 3 — aggregators / retail / promotional
    "motley fool": 0.45, "benzinga": 0.45, "zacks": 0.5, "insidermonkey": 0.35,
    "reddit": 0.25, "medium": 0.25, "prnewswire": 0.3, "globenewswire": 0.3,
}
DEFAULT_CRED = 0.4


def _feeds(query: str):
    q = urllib.parse.quote(query)
    return [
        f"https://news.google.com/rss/search?q={q}&hl=en-US&gl=US&ceid=US:en",
        f"https://www.bing.com/news/search?q={q}&format=rss",
    ]


def _parse_rss(xml: str):
    items = []
    for m in re.finditer(r"<item>(.*?)</item>", xml, re.S):
        block = m.group(1)
        def tag(t):
            r = re.search(rf"<{t}[^>]*>(?:<!\[CDATA\[)?(.*?)(?:\]\]>)?</{t}>", block, re.S)
            return (r.group(1).strip() if r else "")
        items.append({"title": re.sub(r"<[^>]+>", "", tag("title")),
                      "link": tag("link"),
                      "pubDate": tag("pubDate"),
                      "source": re.sub(r"<[^>]+>", "", tag("source")) or tag("dc:creator")})
    return items


def credibility_of(source: str, title: str) -> float:
    s = (source or "").lower()
    for k, v in CREDIBILITY.items():
        if k in s or k in title.lower():
            return v
    return DEFAULT_CRED


def fetch_news(query: str, max_items=NEWS_MAX_ITEMS):
    """Returns list of {title, link, source, age_h, credibility, sentiment, weight}."""
    from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
    an = SentimentIntensityAnalyzer()
    seen, out, now = set(), [], time.time()
    for url in _feeds(query):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            xml = urllib.request.urlopen(req, timeout=15).read().decode("utf-8", "ignore")
        except Exception as e:
            print(f"  [warn] news feed failed: {e}")
            continue
        for it in _parse_rss(xml):
            key = it["title"][:80].lower()
            if not it["title"] or key in seen:
                continue
            seen.add(key)
            try:
                ts = email.utils.parsedate_to_datetime(it["pubDate"]).timestamp()
            except Exception:
                ts = now
            age_h = max(0.0, (now - ts) / 3600)
            cred = credibility_of(it["source"], it["title"])
            sent = an.polarity_scores(it["title"])["compound"]
            recency = 0.5 ** (age_h / NEWS_HALF_LIFE_HOURS)
            out.append({"title": it["title"], "link": it["link"],
                        "source": it["source"] or "unknown", "age_h": round(age_h, 1),
                        "credibility": cred, "sentiment": round(sent, 3),
                        "weight": round(cred * recency, 4)})
    out.sort(key=lambda x: -x["weight"])
    return out[:max_items]


def aggregate_sentiment(items) -> float:
    """Credibility+recency weighted average sentiment in [-1, 1]."""
    if not items:
        return 0.0
    wsum = sum(i["weight"] for i in items) or 1e-9
    return sum(i["sentiment"] * i["weight"] for i in items) / wsum
