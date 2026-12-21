"""Automatic content discovery and idea invention for the 3ashanKetha Shorts channel.

Sources (all free, no API key, all tested from a cloud machine):
  1. YouTube autocomplete (gl=SA)  -> what people in Saudi Arabia type into YouTube search.
  2. YouTube search, Shorts filter (gl=SA) -> which Shorts on each topic are winning now,
     with real view counts and upload age, scored by views per day.
  3. Google Trends "Trending now" RSS (geo=SA) -> what Saudi Arabia is searching today.
An LLM then invents NEW original ideas in the channel format from that evidence,
skipping anything already used (state/ideas_used.json).

    python -m src.ideas --collect      # evidence only  -> state/evidence.json
    python -m src.ideas --n 3          # evidence + ideas -> state/ideas.json
"""
from __future__ import annotations

import argparse
import base64
import os
import re
import time
import xml.etree.ElementTree as ET
from datetime import datetime, timezone

import requests

try:
    from .config import STATE
    from .util import log, read_json, write_json
except ImportError:  # standalone use on Kaggle
    import json as _json
    import os as _os
    from pathlib import Path as _Path

    STATE = _Path(_os.environ.get("STATE_DIR", "state"))

    def log(msg: str) -> None:
        print(time.strftime("%H:%M:%S"), msg, flush=True)

    def read_json(path, default):
        try:
            return _json.loads(_Path(path).read_text(encoding="utf-8"))
        except (FileNotFoundError, ValueError):
            return default

    def write_json(path, data) -> None:
        path = _Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(_json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")

UA = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
                    "(KHTML, like Gecko) Chrome/131.0 Safari/537.36",
      "Accept-Language": "ar-SA,ar;q=0.9,en;q=0.8"}
GL = "SA"
WEB_CLIENT = {"clientName": "WEB", "clientVersion": "2.20261210.01.00", "hl": "en", "gl": GL}

# Content mix requested by the owner: every category gets its own seed searches.
CATEGORIES = {
    "فكاهي": ["مواقف مضحكة", "كوميديا سعودية", "مقالب"],
    "ترفيهي": ["هل تعلم", "معلومات غريبة", "تحدي"],
    "واقعي": ["قصة واقعية", "موقف حقيقي"],
    "تربية": ["تربية الأبناء", "عناد الطفل"],
    "مالي": ["الراتب", "الادخار", "الفلوس"],
    "نصائح حياتية": ["نصائح للحياة", "عادات ناجحة"],
    "أسري": ["الحياة الزوجية", "بر الوالدين"],
    "تفكيري": ["التفكير", "ألغاز ذكاء"],
    "نفسي": ["علم النفس", "حقائق نفسية"],
    "علاجي": ["القلق", "النوم", "التوتر"],
    "ديني": ["قصص الصحابة", "قصص الأنبياء", "أخلاق المسلم"],
}
SEEDS = [q for qs in CATEGORIES.values() for q in qs]

CHANNEL = os.environ.get("CHANNEL_HANDLE", "@3ashanKetha")
EVIDENCE_FILE = STATE / "evidence.json"
IDEAS_FILE = STATE / "ideas.json"
USED_FILE = STATE / "ideas_used.json"

_AR = re.compile(r"[؀-ۿ]")


# ------------------------------------------------------------------ 1. autocomplete

def suggest(query: str) -> list[str]:
    r = requests.get("https://suggestqueries.google.com/complete/search",
                     params={"client": "firefox", "ds": "yt", "hl": "ar", "gl": GL, "q": query + " "},
                     headers=UA, timeout=20)
    r.raise_for_status()
    data = r.json()
    return [s.strip() for s in data[1] if isinstance(s, str) and s.strip()]


# ------------------------------------------------------------------ 2. Shorts search

def _shorts_params() -> str:
    # protobuf SearchParams { filters (field 2) { type (field 2) = 9 (Shorts) } }
    return base64.b64encode(bytes([0x12, 0x02, 0x10, 0x09])).decode()


_MULT = {"k": 1e3, "thousand": 1e3, "m": 1e6, "million": 1e6, "b": 1e9, "billion": 1e9}
_AGE_DAYS = {"second": 1 / 86400, "minute": 1 / 1440, "hour": 1 / 24, "day": 1, "week": 7,
             "month": 30.4, "year": 365}


def _views(text: str) -> int | None:
    if re.search(r"\bno views\b", text, re.I):
        return 0
    m = re.search(r"([\d.,]+)\s*(thousand|million|billion|[KMB])?\s*views?\b", text, re.I)
    if not m:
        return None
    n = float(m.group(1).replace(",", ""))
    return int(n * _MULT.get((m.group(2) or "").lower(), 1))


def _age_days(text: str) -> float | None:
    m = re.search(r"(\d+)\s*(second|minute|hour|day|week|month|year)s?\s+ago", text, re.I)
    if not m:
        return None
    return max(int(m.group(1)) * _AGE_DAYS[m.group(2).lower()], 0.5)


def _walk(o, out: list):
    if isinstance(o, dict):
        if "shortsLockupViewModel" in o:
            out.append(o["shortsLockupViewModel"])
        for v in o.values():
            _walk(v, out)
    elif isinstance(o, list):
        for v in o:
            _walk(v, out)


def shorts_search(query: str) -> list[dict]:
    body = {"context": {"client": WEB_CLIENT}, "query": query, "params": _shorts_params()}
    r = requests.post("https://www.youtube.com/youtubei/v1/search?prettyPrint=false",
                      json=body, headers=UA, timeout=30)
    r.raise_for_status()
    found: list = []
    _walk(r.json(), found)
    out = []
    for v in found:
        acc = v.get("accessibilityText", "") or ""
        title = (v.get("overlayMetadata", {}).get("primaryText", {}) or {}).get("content") or acc.split(",")[0]
        vid = (v.get("onTap", {}).get("innertubeCommand", {}).get("reelWatchEndpoint", {}) or {}).get("videoId")
        views, age = _views(acc), _age_days(acc)
        if not vid or views is None:
            continue
        out.append({"id": vid, "title": title.strip(), "views": views, "age_days": age,
                    "per_day": round(views / age) if age else None,
                    "url": f"https://www.youtube.com/shorts/{vid}", "query": query})
    return out


def channel_titles(handle: str = CHANNEL) -> list[str]:
    """Titles already on our own channel (Shorts tab), so a fresh machine never repeats a published idea."""
    r = requests.post("https://www.youtube.com/youtubei/v1/navigation/resolve_url?prettyPrint=false",
                      json={"context": {"client": WEB_CLIENT}, "url": f"https://www.youtube.com/{handle}"},
                      headers=UA, timeout=30)
    r.raise_for_status()
    cid = r.json()["endpoint"]["browseEndpoint"]["browseId"]
    r = requests.post("https://www.youtube.com/youtubei/v1/browse?prettyPrint=false",
                      json={"context": {"client": WEB_CLIENT}, "browseId": cid,
                            "params": "EgZzaG9ydHPyBgUKA5oBAA%3D%3D"}, headers=UA, timeout=30)
    r.raise_for_status()
    found: list = []
    _walk(r.json(), found)
    titles = []
    for v in found:
        t = (v.get("overlayMetadata", {}).get("primaryText", {}) or {}).get("content") \
            or (v.get("accessibilityText", "") or "").split(",")[0]
        if t.strip():
            titles.append(t.strip())
    return titles


# ------------------------------------------------------------------ 3. Google Trends RSS

def google_trends(geo: str = GL) -> list[dict]:
    r = requests.get("https://trends.google.com/trending/rss", params={"geo": geo}, headers=UA, timeout=30)
    r.raise_for_status()
    ns = {"ht": "https://trends.google.com/trending/rss"}
    out = []
    for it in ET.fromstring(r.content).iter("item"):
        news = [n.findtext("ht:news_item_title", namespaces=ns) for n in it.findall("ht:news_item", ns)]
        out.append({"term": it.findtext("title"), "traffic": it.findtext("ht:approx_traffic", namespaces=ns),
                    "news": [x for x in news if x][:2]})
    return out


# ------------------------------------------------------------------ collect

def collect(seeds: list[str] | None = None, expand: int = 2, pause: float = 0.6) -> dict:
    seeds = seeds or SEEDS
    errors: list[str] = []
    searched: dict[str, list[str]] = {}
    queries: list[str] = []
    for s in seeds:
        try:
            sug = [x for x in suggest(s) if _AR.search(x)]
        except Exception as e:  # noqa: BLE001
            errors.append(f"suggest '{s}': {e}")
            sug = []
        searched[s] = sug
        queries.append(s)
        queries.extend(sug[:expand])
        time.sleep(pause)
    shorts: dict[str, dict] = {}
    for q in dict.fromkeys(queries):
        try:
            for it in shorts_search(q):
                if not _AR.search(it["title"]):
                    continue
                if it["id"] not in shorts or it["views"] > shorts[it["id"]]["views"]:
                    shorts[it["id"]] = it
        except Exception as e:  # noqa: BLE001
            errors.append(f"search '{q}': {e}")
        time.sleep(pause)
    allv = list(shorts.values())
    hot = sorted([x for x in allv if (x["age_days"] or 9999) <= 90 and x["views"] >= 20000],
                 key=lambda x: (x["per_day"] or 0), reverse=True)
    proven = sorted(allv, key=lambda x: x["views"], reverse=True)
    try:
        trends = google_trends()
    except Exception as e:  # noqa: BLE001
        errors.append(f"google trends: {e}")
        trends = []
    ev = {"collected_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
          "queries": len(dict.fromkeys(queries)), "autocomplete": searched,
          "hot_shorts": hot[:40], "proven_shorts": proven[:40], "shorts_total": len(allv),
          "google_trends_sa": trends, "errors": errors}
    log(f"evidence: {len(allv)} Arabic Shorts ({len(hot)} hot) from {ev['queries']} searches, "
        f"{len(trends)} Google trends, {len(errors)} errors")
    return ev


# ------------------------------------------------------------------ invent (LLM)

FORMAT = (
    "Channel 'عشان كذا' — YouTube Shorts for Saudi/Gulf ADULTS (18-40), never aimed at children. Every Short is a "
    "35-50 second story with the two recurring characters Fahad and Saad (adult Saudi men) in the same everyday "
    "situation making opposite choices, then ONE clear reason that explains the difference ('عشان كذا'), ending with "
    "a question that invites comments. Spoken in natural Saudi colloquial Arabic, not Fusha. The content is VARIED "
    "across these categories: فكاهي (clean humour, no mocking regions, tribes, nationalities or groups), ترفيهي, "
    "واقعي, تربية (from the parents' side), مالي, نصائح حياتية, أسري, تفكيري, نفسي, علاجي (general healthy habits "
    "and coping only: no diagnosis, no medicines or doses, no treatment claims; suggest a professional when it "
    "matters), ديني (values, manners and stories only; any verse or hadith must be quoted exactly with its source "
    "(surah:ayah, or the hadith collection and number) and be authentic; no fatwas, no rulings, nothing sectarian "
    "or disputed). Forbidden in all categories: politics, real people, news events, sports results."
)


def pick_categories(n: int) -> list[str]:
    """Least recently used categories first, so the channel rotates through the whole mix."""
    used = read_json(USED_FILE, [])
    last: dict[str, int] = {}
    for k, u in enumerate(used):
        if u.get("category"):
            last[u["category"]] = k
    return sorted(CATEGORIES, key=lambda c: last.get(c, -1))[:n]


def day_category(day=None) -> str:
    """One category per video. With a local history: the least recently used one. On a fresh machine
    (the scheduled cloud run keeps no files): the calendar day picks it, so all 11 come round in turn."""
    used = read_json(USED_FILE, [])
    if any(u.get("category") for u in used):
        return pick_categories(1)[0]
    d = (day or datetime.now(timezone.utc).date()).toordinal()
    cats = list(CATEGORIES)
    return cats[d % len(cats)]


def history() -> list[str]:
    titles = [u["title"] for u in read_json(USED_FILE, []) if u.get("title")]
    try:
        titles += channel_titles()
    except Exception as e:  # noqa: BLE001
        log(f"channel titles unavailable: {e}")
    return list(dict.fromkeys(titles))


def build_prompt(ev: dict, used_titles: list[str], n: int, cats: list[str] | None = None) -> str:
    cats = cats or pick_categories(n)
    hot = "\n".join(f"- {s['views']:,} views in {s['age_days']:.0f} days ({s['per_day'] or 0:,}/day): {s['title']}"
                    for s in ev["hot_shorts"][:30])
    proven = "\n".join(f"- {s['views']:,} views: {s['title']}" for s in ev["proven_shorts"][:20])
    auto = "\n".join(f"- {k}: " + " | ".join(v[:6]) for k, v in ev["autocomplete"].items() if v)
    gtr = "\n".join(f"- {t['term']} ({t['traffic']})" for t in ev["google_trends_sa"][:20])
    used = "\n".join(f"- {t}" for t in used_titles[-200:]) or "- (none yet)"
    if len(set(cats)) == 1:
        task = (f"invent {n} NEW, original ideas, all in the category {cats[0]}, each about a clearly different "
                f"everyday subject.")
    else:
        task = f"invent {n} NEW, original ideas, one for each of these categories in this order: {'، '.join(cats)}."
    return f"""You are the head of content for a YouTube Shorts channel.
{FORMAT}

EVIDENCE collected today from YouTube in Saudi Arabia.
Arabic Shorts winning in the last 90 days (views per day):
{hot}

All-time most viewed Arabic Shorts on these topics (evergreen demand):
{proven}

What people in Saudi Arabia type into YouTube search (autocomplete):
{auto}

Google Trends Saudi Arabia today (use only if it fits the format naturally; usually skip news/sports):
{gtr}

Already published or planned — do NOT repeat these angles:
{used}

TASK: {task}
Each must be inspired by a demand pattern visible in the evidence (name it), but must not copy any existing
video's title or story. The subject must belong to its category for real (a فكاهي idea is not a money lesson
in disguise) and must differ from the subjects of the published titles above (if salary, payment or saving
already appear there, pick a different everyday subject). Return ONLY JSON:
{{"ideas":[{{"category":"<one of the categories above>","subject":"<the everyday subject in 2-4 words>","title":"<Saudi colloquial title, max 60 chars, curiosity hook, no clickbait lies>",
"hook":"<first spoken sentence, max 14 words, Saudi colloquial>",
"pain":"<the everyday pain>",
"contrast":"<character A vs character B in one line>",
"reason":"<the psychological/behavioural explanation in one line>",
"question":"<final comment-bait question>",
"evidence":"<which evidence lines inspired it and why demand is proven>",
"score":<1-10 expected performance>}}]}}"""


def _validate(n: int):
    keys = {"category", "subject", "title", "hook", "pain", "contrast", "reason", "question", "evidence", "score"}

    def ok(d):
        ideas = d.get("ideas") if isinstance(d, dict) else None
        if not isinstance(ideas, list) or len(ideas) < n:
            raise ValueError(f"expected {n} ideas")
        for it in ideas:
            missing = keys - set(it)
            if missing:
                raise ValueError(f"idea missing {sorted(missing)}")
            if it["category"] not in CATEGORIES:
                raise ValueError(f"unknown category {it['category']}")
    return ok


def invent(ev: dict, n: int = 3, generate=None, category: str | None = None) -> list[dict]:
    if generate is None:
        from .llm import generate_json as generate
    cats = [category] * n if category else pick_categories(n)
    data = generate(build_prompt(ev, history(), n, cats), temperature=0.9, validate=_validate(n))
    ideas = data["ideas"][:n]
    if category:
        for it in ideas:
            it["category"] = category
    return ideas


def mark_used(idea: dict) -> None:
    used = read_json(USED_FILE, [])
    used.append({"title": idea["title"], "category": idea.get("category"), "subject": idea.get("subject"),
                 "at": datetime.now(timezone.utc).isoformat(timespec="seconds")})
    write_json(USED_FILE, used)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--collect", action="store_true", help="collect evidence only")
    ap.add_argument("--n", type=int, default=3)
    a = ap.parse_args()
    ev = collect()
    write_json(EVIDENCE_FILE, ev)
    if a.collect:
        return
    ideas = invent(ev, a.n)
    write_json(IDEAS_FILE, {"made_at": ev["collected_at"], "ideas": ideas})
    for i in ideas:
        log(f"idea [{i.get('score')}]: {i['title']}")


if __name__ == "__main__":
    main()
