"""Reads what is trending in the niche (YouTube Data API, with a page-scrape fallback)."""
from __future__ import annotations

import json
import random
import re
from datetime import datetime

import requests

from . import youtube
from .config import TREND_QUERIES
from .util import log


def _scrape(query: str) -> list[dict]:
    """Fallback: read YouTube's public search page (sorted by views, this month)."""
    r = requests.get("https://www.youtube.com/results", params={"search_query": query, "sp": "CAMSBAgEEAE%3D"},
                     headers={"Accept-Language": "ar,en;q=0.8", "User-Agent": "Mozilla/5.0"}, timeout=30)
    m = re.search(r"var ytInitialData = (\{.*?\});</script>", r.text, re.S)
    if not m:
        return []
    out = []

    def walk(o):
        if isinstance(o, dict):
            if "videoRenderer" in o:
                v = o["videoRenderer"]
                title = "".join(x.get("text", "") for x in v.get("title", {}).get("runs", []))
                vc = v.get("viewCountText", {}).get("simpleText", "") or ""
                digits = re.sub(r"[^\d]", "", vc.translate(str.maketrans("٠١٢٣٤٥٦٧٨٩", "0123456789")))
                if title and digits:
                    out.append({"title": title, "views": int(digits), "age_days": 15, "channel": ""})
            for val in o.values():
                walk(val)
        elif isinstance(o, list):
            for val in o:
                walk(val)

    walk(json.loads(m.group(1)))
    return out


def collect(n_queries: int = 6) -> list[dict]:
    queries = random.sample(TREND_QUERIES, k=min(n_queries, len(TREND_QUERIES)))
    items: list[dict] = []
    use_api = youtube.authorised()
    for q in queries:
        try:
            got = youtube.search_trending(q) if use_api else _scrape(q)
        except Exception as e:  # noqa: BLE001
            log(f"trend query '{q}' via API failed: {e}; trying page")
            try:
                got = _scrape(q)
            except Exception as e2:  # noqa: BLE001
                log(f"trend page '{q}' failed: {e2}")
                got = []
        items.extend(got)
    seen, uniq = set(), []
    for it in items:
        k = it["title"].strip()
        if k in seen:
            continue
        seen.add(k)
        it["per_day"] = it["views"] / max(1, it["age_days"])
        uniq.append(it)
    uniq.sort(key=lambda x: x["per_day"], reverse=True)
    log(f"trends collected: {len(uniq)} videos from {len(queries)} searches")
    return uniq[:40]
