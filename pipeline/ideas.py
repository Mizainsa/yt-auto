"""Automatic game-trend discovery and idea invention for the رانكد (@rankedksa) Shorts channel
(teen gaming comedy sketches, since 2026-12-14).

Sources (all free, no API key, all tested from a cloud machine):
  1. YouTube autocomplete (gl=SA)  -> which games, updates and seasons people in Saudi Arabia type right now.
  2. YouTube search, Shorts filter (gl=SA) -> which Arabic gaming Shorts are winning this week and all-time,
     with real view counts and upload age, scored by views per day.
  3. Steam "most played" chart -> the PC games with the most players right now.
  4. Google Trends "Trending now" RSS (geo=SA) -> what Saudi Arabia is searching today (game terms only).
  5. Saudi game charts (added 2026-12-17): Roblox's own Saudi "Top Trending" and "Up-and-Coming" lists, the
     rising YouTube searches in Saudi Arabia this week (Google Trends through trendspy), and the top free games of
     the Saudi App Store.
  6. YouTube's own gaming page for each Gulf country and this week's most viewed gaming videos (2026-12-29).
     detect_trends() reads them and decides which games are the trend; no game name is written in this file.
An LLM then invents NEW sketch ideas, each built around one trend from that evidence,
skipping anything already used (state/ideas_used.json and the titles already on the channel).

    STATE_DIR=state python ideas.py      # evidence only -> state/evidence.json
Ideas are invented by brain.py, which passes its Gemini adapter to invent().
"""
from __future__ import annotations

import argparse
import base64
import random
import statistics
import json as _json
import os
import re
import time
import uuid
import xml.etree.ElementTree as ET
from datetime import date, datetime, timedelta, timezone
from pathlib import Path as _Path

import requests

import calendar_sa

STATE = _Path(os.environ.get("STATE_DIR", "state"))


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

# Sketch angles (owner, 2026-12-14: funny gamer dialogues for teenage girls and boys, never advice).
# Every angle has its own seed searches; the trend of the day is found by TREND_SEEDS.
CATEGORIES = {
    "مقالب القيمرز": ["مقلب قيمر", "مقلب في صاحبي وهو يلعب"],
    "الأهل وقت اللعب": ["امي وانا العب", "ابوي وانا العب"],
    "اللاق والنت": ["لاق في اللعبة", "النت فصل وانا العب"],
    "التحديث الجديد": ["تحديث جديد", "سيزون جديد"],
    "السكنات والشحن": ["سكن جديد", "شحن شدات"],
    "التيم والسكواد": ["خيانة التيم", "سكواد قيمرز"],
    "الخسارة والرانك": ["خسرت الرانك", "قيمر معصب"],
    "الأخ الصغير": ["اخوي الصغير يلعب", "اخوي خرب حسابي"],
    "تحدي الإخوان": ["تحدي اخوي في لعبة", "تحدي قيمرز"],
    "البنات والقيمنق": ["بنت قيمر", "قيمر بنت سعودية"],
}
# Generic seeds, no game names (owner, 2026-12-29: nothing fixed): autocomplete itself names what is rising.
TREND_SEEDS = ["تحديث", "سيزون جديد", "لعبة جديدة", "قيمنق", "سكن جديد", "ماب جديد", "ترند الالعاب"]
# YouTube's gaming page is read for these countries (owner, 2026-12-29: Saudi Arabia and the Gulf).
GULF = {"SA": "Saudi Arabia", "AE": "UAE", "KW": "Kuwait", "QA": "Qatar", "BH": "Bahrain", "OM": "Oman"}
GAMING_PAGE = "UCOpNcN46UbXVtpKMrmU4Abg"      # youtube.com/gaming
GAME_QUERIES = ["قيمنق", "لعبة جديدة", "سكن جديد", "ماب جديد", "تحديث اللعبة"]
SEEDS = list(dict.fromkeys(TREND_SEEDS + [q for qs in CATEGORIES.values() for q in qs]))
FRESH_DAYS = 21                 # "trending now" window for Shorts

# Story tracks. 2026-12-16: families of everyday Saudi situations. 2026-12-19 (owner): the channel becomes a
# STORY channel — daily life at home, at school and in the street, and stories from the history and the present
# of ANY nation (e.g. a Chinese king who finds his royal crown cracked) — told by a narrator with the story's own
# characters; only the trend of the day keeps the gaming family sketch (the channel's one hit, 36K views on
# 2026-12-18, came from it). Every episode Gemini invents a NEW story from the series premise. Episodes are
# numbered and continue automatically: a title starts with «<series> <n>:», and the next number is read back from
# the channel's own titles (the cloud run keeps no files).
TREND_TRACK = "ترند اليوم"
_NEW = ("The examples are only inspiration: invent a NEW story every episode, different from the earlier "
        "episodes in place, people, object and twist.")
SERIES = {
    "أنا وأمي": {
        "premise": "Anything between the kids and Mum at home: her plans to get them off the screen, her "
                   "inspections, cleaning day, guests coming tonight, her cooking, her phone and the family "
                   "WhatsApp group, she asks about a game or joins it, she finds something in the room. "
                   "Ends upside-down. " + _NEW,
        "cast": ["الأم", "سلطان", "نوف"], "seeds": ["امي وانا", "امي وانا العب"]},
    "أنا وأبوي": {
        "premise": "Anything between the kids and Dad: the bills, his car, the AC remote, the majlis and his "
                   "guests, «أيام زمان», he tries a game or new technology, he plans a family trip, he wakes them "
                   "up for something. Ends upside-down. " + _NEW,
        "cast": ["الأب", "سلطان", "نوف"], "seeds": ["ابوي وانا", "ابوي والشحن"]},
    "أخوي الصغير": {
        "premise": "The little brother: he ruins things, tells on them to Mum, copies سلطان, asks endless "
                   "questions in front of guests, plays on سلطان's account, wins an argument in an unexpected way. "
                   + _NEW,
        "cast": ["الأخ الصغير", "سلطان", "نوف"], "seeds": ["اخوي الصغير", "اخوي خرب حسابي"]},
    "نوف ضد سلطان": {
        "premise": "Sister versus brother: bets, who gets the TV, the remote, the front seat or the last piece "
                   "tonight, who wins the match, the loser does the dishes. نوف is smart and usually wins in a "
                   "surprising way. " + _NEW,
        "cast": ["نوف", "سلطان"], "seeds": ["تحدي الاخوان", "اخوي واختي"]},
    "قوانين بيتنا الغريبة": {
        "premise": "Every episode reveals ONE strange rule of this house (about food, the AC, the Wi-Fi, the "
                   "bathroom queue, the remote, bedtime, games...) told like a small mystery: what happens to "
                   "whoever breaks it, and the twist of who really made the rule. " + _NEW,
        "cast": ["سلطان", "نوف", "الأم", "الأب"], "seeds": ["قوانين البيت", "قوانين امي"], "hook": "rule"},
    "أيام المدرسة": {
        "premise": "School life seen from home: exams, homework at midnight, the report card, the parents' "
                   "meeting, the school bus, the first day, a group project, Mum's inspections, نوف the top student. "
                   + _NEW,
        "cast": ["سلطان", "الأم", "نوف"], "seeds": ["الاختبارات", "اول يوم مدرسة"]},
    "المواسم والمناسبات": {
        "premise": "The family around the season of today's date in Saudi Arabia (school holiday, Ramadan, Eid, "
                   "winter, rain, a long weekend, the first school day, a family trip) — pick the one that fits the "
                   "date given. " + _NEW,
        "cast": ["سلطان", "نوف", "الأم", "الأب", "الأخ الصغير"], "seeds": ["اجازة العائلة", "العيد"]},
    "حكاية من التاريخ": {
        "story": True,
        "premise": "A story set in a real era of ANY nation (ancient China, Japan of the samurai, the pharaohs' "
                   "Egypt, Abbasid Baghdad, Andalusia, the Ottoman court, medieval Europe, the Maya, old Arabia, "
                   "the Silk Road, Viking villages...) with INVENTED or unnamed people (a king, a sultan, a minister, "
                   "a palace cook, a merchant, a guard, a poor boy, a clever girl), never a real named historical "
                   "person. One small problem that suddenly becomes huge — like a Chinese king who finds his royal "
                   "crown cracked one hour before the great ceremony — a clever or surprising way out, and a "
                   "twist in the last line. Period clothes, places and objects right. " + _NEW,
        "seeds": ["قصص تاريخية", "قصة ملك", "حكايات الملوك", "قصص من التاريخ", "قصة قديمة"]},
    "قصص البيت": {
        "story": True,
        "premise": "Daily life at home in any family (most often an Arab family): parents and kids, grandparents, "
                   "guests coming tonight, the neighbours, cooking gone wrong, the power cut, the lost remote, the "
                   "new baby, moving house, a family secret that turns out surprising or touching. " + _NEW,
        "seeds": ["مواقف عائلية", "قصص عائلية", "قصة واقعية", "قصص البيت"]},
    "قصص المدرسة": {
        "story": True,
        "premise": "A school day anywhere in the world: the strict teacher, the exam, the school bus, the canteen, "
                   "the school trip, the new student, the lost homework, the principal's office, a class prank, a "
                   "shy kid who surprises everyone. " + _NEW,
        "seeds": ["قصص المدرسة", "مواقف المدرسة", "قصة طالب", "قصة معلم"]},
    "قصص الشارع": {
        "story": True,
        "premise": "Life in the street: the market, the bakery, the taxi or delivery driver, the barber, the "
                   "restaurant, the neighbourhood shop, the bus stop, the car park, a lost wallet, a stranger who "
                   "is not who he seems — any city of the world. " + _NEW,
        "seeds": ["مواقف الشارع", "قصة سواق", "قصة في السوق", "قصص الناس"]},
    "قصص من العالم": {
        "story": True,
        "premise": "A surprising present-day story from any country with ordinary invented people (a fisherman in "
                   "Japan, a baker in Italy, a grandmother in Morocco, a bus driver in Brazil, a boy in Kenya) — odd, "
                   "surprising or heart-warming, the kind of story people share, never about real named people, real "
                   "crimes or real tragedies. " + _NEW,
        "seeds": ["قصص غريبة", "قصص حقيقية", "أغرب قصة", "قصة واقعية"]},
    "المواسم والمناسبات": {
        "story": True,
        "premise": "A story around the season or occasion of today's date (Ramadan, Eid, the National Day, winter, "
                   "rain, the school holiday, a long weekend, a family trip) — pick the one that fits the date "
                   "given; any family, any city. " + _NEW,
        "seeds": ["قصص رمضان", "قصص العيد", "اجازة العائلة"]},
    # Library series (owner, 2026-12-19): every episode gets one never-used entry + way of telling it from the story
    # libraries (library/*.jsonl.gz through story_library.pick_seed, see library_seed()); with no library they fall
    # back to the normal story ideas.
    "حكايات": {
        "story": True, "library": "story",
        "premise": "Each episode tells ONE tale picked for it from the channel's story library (world tales and "
                   "fables, legends, Arab tales, Juha and proverbs), in the way of telling given with it.",
        "seeds": ["حكايات", "قصص عالمية", "حكايات شعبية", "قصص جحا", "أساطير"]},
    "كيف يصنع؟": {
        "story": True, "library": "make",
        "premise": "Each episode shows how ONE thing from the channel's library is made, told as a short story in "
                   "the angle given with it; only well-known, certain steps, in their real order.",
        "seeds": ["كيف يصنع", "طريقة صنع", "كيف تصنع الأشياء", "مصنع من الداخل"]},
}
# The order the tracks come round (two videos a day, 24 runs = 12 days): the channel is general (owner, 2026-12-19) —
# daily life of the kid and the family at home (half of the runs), the game trend four times, and eight stories:
# three library tales, one «how it is made», history twice, the street and the world.
TRACKS = ["حكاية من التاريخ", "أنا وأمي", TREND_TRACK, "حكايات", "أخوي الصغير", "قصص الشارع",
          "أنا وأبوي", "كيف يصنع؟", "قوانين بيتنا الغريبة", TREND_TRACK, "نوف ضد سلطان", "أيام المدرسة",
          "حكايات", "أنا وأمي", TREND_TRACK, "قصص من العالم", "أخوي الصغير", "حكاية من التاريخ",
          "أنا وأبوي", "حكايات", "قوانين بيتنا الغريبة", TREND_TRACK, "نوف ضد سلطان", "أيام المدرسة"]

# owner, 2026-12-30: two videos a day, the afternoon one is the game trend, the evening one a family series
FAMILY_TRACKS = ["أنا وأمي", "أنا وأبوي", "أخوي الصغير", "نوف ضد سلطان", "قوانين بيتنا الغريبة", "أيام المدرسة"]

# ------------------------------------------------------------------ story libraries (story_library.py)
_HERE = _Path(__file__).resolve().parent
HISTORY_FILE = "data/history.jsonl"     # the permanent episode list on main (tools/collect.py adds each video)


def history_path():
    """data/history.jsonl next to the repository root (GitHub run) or next to this file (Colab/Kaggle package)."""
    for p in (os.environ.get("HISTORY_FILE"), _HERE.parent / HISTORY_FILE, _HERE / HISTORY_FILE):
        if p and _Path(p).exists():
            return _Path(p)
    return None


def past_seed_keys() -> list[str]:
    """The library seed keys of ALL past episodes, newest first, from the permanent history (never cut short)."""
    path, keys = history_path(), []
    if path:
        for line in path.read_text(encoding="utf-8").splitlines():
            try:
                row = _json.loads(line)
            except ValueError:
                continue
            if isinstance(row, dict) and row.get("seed"):
                keys.append(row["seed"])
    return keys[::-1]


def library_seed(series: str) -> dict | None:
    """One never-used library entry + way of telling it for a library series ({"key","note","title"}), or None (not
    a library series, or no library here): then the episode uses the normal story ideas. Never stops an episode."""
    kind = (SERIES.get(series) or {}).get("library")
    if not kind:
        return None
    import sys
    for d in (str(_HERE.parent), str(_HERE)):        # story_library.py: repository root, or beside this file
        if d not in sys.path:
            sys.path.append(d)
    try:
        import story_library
        return story_library.pick_seed(kind, past_seed_keys(), random.Random())
    except Exception as e:  # noqa: BLE001
        print(f"story library unavailable ({str(e)[:160]}): normal story ideas", flush=True)
        return None

# The channel id never changes when the name or handle does (renamed to رانكد / @rankedksa on 2026-12-14).
CHANNEL = os.environ.get("CHANNEL_ID", "UCr2Di-slODd5csz8aO2ANow")
RIYADH = timezone(timedelta(hours=3))


def today_sa() -> date:
    return datetime.now(RIYADH).date()
EVIDENCE_FILE = STATE / "evidence.json"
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


def _continuation(o):
    """The first continuation token in a YouTube response (the next page of a grid), or None."""
    if isinstance(o, dict):
        cc = o.get("continuationCommand")
        if isinstance(cc, dict) and cc.get("token"):
            return cc["token"]
        for v in o.values():
            t = _continuation(v)
            if t:
                return t
    elif isinstance(o, list):
        for v in o:
            t = _continuation(v)
            if t:
                return t
    return None


def channel_titles(channel: str = CHANNEL, max_pages: int = 60) -> list[str]:
    """Every title on our own channel (Shorts tab, all pages), so a fresh machine never repeats a published idea.
    channel: the channel id (UC...) or a handle (@...)."""
    return [x["title"] for x in channel_items(channel, max_pages)]


def channel_items(channel: str = CHANNEL, max_pages: int = 60) -> list[dict]:
    """[{"title", "views"}] of every Short on the channel, newest first (views None when YouTube shows none)."""
    cid = channel
    if channel.startswith("@"):
        r = requests.post("https://www.youtube.com/youtubei/v1/navigation/resolve_url?prettyPrint=false",
                          json={"context": {"client": WEB_CLIENT}, "url": f"https://www.youtube.com/{channel}"},
                          headers=UA, timeout=30)
        r.raise_for_status()
        cid = r.json()["endpoint"]["browseEndpoint"]["browseId"]
    r = requests.post("https://www.youtube.com/youtubei/v1/browse?prettyPrint=false",
                      json={"context": {"client": WEB_CLIENT}, "browseId": cid,
                            "params": "EgZzaG9ydHPyBgUKA5oBAA%3D%3D"}, headers=UA, timeout=30)
    r.raise_for_status()
    titles: list[dict] = []
    data = r.json()
    for _ in range(max_pages):
        found: list = []
        _walk(data, found)
        new = 0
        for v in found:
            acc = v.get("accessibilityText", "") or ""
            t = (v.get("overlayMetadata", {}).get("primaryText", {}) or {}).get("content") or acc.split(",")[0]
            seen = (v.get("overlayMetadata", {}).get("secondaryText", {}) or {}).get("content") or acc
            if t.strip():
                titles.append({"title": t.strip(), "views": _views(seen)})
                new += 1
        token = _continuation(data)
        if not token or not new:
            break
        r = requests.post("https://www.youtube.com/youtubei/v1/browse?prettyPrint=false",
                          json={"context": {"client": WEB_CLIENT}, "continuation": token}, headers=UA, timeout=30)
        r.raise_for_status()
        data = r.json()
    seen: dict[str, dict] = {}
    for x in titles:
        seen.setdefault(x["title"], x)
    return list(seen.values())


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


# ------------------------------------------------------------------ 4. Steam most played

def steam_top(n: int = 15) -> list[str]:
    r = requests.get("https://api.steampowered.com/ISteamChartsService/GetMostPlayedGames/v1/",
                     headers=UA, timeout=30)
    r.raise_for_status()
    names = []
    for row in r.json()["response"]["ranks"][:n]:
        d = requests.get("https://store.steampowered.com/api/appdetails",
                         params={"appids": row["appid"], "filters": "basic"}, headers=UA, timeout=30).json()
        name = (d.get(str(row["appid"]), {}).get("data") or {}).get("name")
        if name:
            names.append(name)
    return names


# ------------------------------------------------------------------ 5. Saudi game charts

def roblox_sa(n: int = 15) -> dict:
    """Roblox's own charts for Saudi Arabia (the explore API behind the Roblox home page, country=sa):
    {"top-trending": [{"name", "players"}], "up-and-coming": [...]}, sponsored games left out."""
    r = requests.get("https://apis.roblox.com/explore-api/v1/get-sorts",
                     params={"sessionId": str(uuid.uuid4()), "device": "computer", "country": "sa"},
                     headers=UA, timeout=30)
    r.raise_for_status()
    out = {}
    for srt in r.json().get("sorts", []):
        if srt.get("sortId") in ("top-trending", "up-and-coming"):
            out[srt["sortId"]] = [{"name": re.sub(r"\s+", " ", g["name"]).strip(), "players": g.get("playerCount")}
                                  for g in (srt.get("games") or [])
                                  if g.get("name") and not g.get("isSponsored")][:n]
    return out


def yt_rising_sa(keywords=("لعبة", "قيمنق", "سكن"), n: int = 8) -> dict:
    """Rising YouTube searches in Saudi Arabia over the last 7 days (Google Trends, YouTube search, through
    trendspy). Google answers "quota exceeded" without a referer header, so it is sent; three calls a run."""
    from trendspy import Trends       # not installed on every engine: the caller records the ImportError
    tr = Trends()
    out: dict = {}
    for kw in keywords:
        try:
            d = tr.related_queries(kw, geo=GL, timeframe="now 7-d", gprop="youtube",
                                   headers={"referer": "https://www.google.com/"})
            rising = d.get("rising") if isinstance(d, dict) else None
            if rising is not None and len(rising):
                out[kw] = [str(q).strip() for q in rising["query"].tolist()[:n] if str(q).strip()]
        except Exception as e:  # noqa: BLE001
            out.setdefault("_errors", []).append(f"{kw}: {str(e)[:120]}")
        time.sleep(2)
    return out


def _collect_key(o, key: str, out: list):
    if isinstance(o, dict):
        if key in o:
            out.append(o[key])
        for v in o.values():
            _collect_key(v, key, out)
    elif isinstance(o, list):
        for v in o:
            _collect_key(v, key, out)


def _text(o) -> str:
    o = o or {}
    return (o.get("simpleText") or "".join(r.get("text", "") for r in o.get("runs") or [])).strip()


def _video_row(v: dict, meta: str) -> dict | None:
    views, age = _views(meta), _age_days(meta)
    if not v.get("videoId") or not views or not age:
        return None
    return {"id": v["videoId"], "title": _text(v.get("title")), "views": views, "age_days": age,
            "per_day": round(views / age)}


def gaming_page(gl: str) -> dict:
    """YouTube's own gaming page in one country: its trending gaming videos and the most watched live games."""
    r = requests.post("https://www.youtube.com/youtubei/v1/browse?prettyPrint=false", headers=UA, timeout=30,
                      json={"context": {"client": {**WEB_CLIENT, "gl": gl}}, "browseId": GAMING_PAGE})
    r.raise_for_status()
    cards, games = [], []
    _collect_key(r.json(), "videoCardRenderer", cards)
    _collect_key(r.json(), "gameDetailsRenderer", games)
    rows = [_video_row(v, _text(v.get("metadataText"))) for v in cards]
    return {"videos": [x for x in rows if x],
            "live_games": [f"{_text(g.get('title'))} ({_text(g.get('liveViewersText'))})" for g in games]}


def week_search(query: str) -> list[dict]:
    """This week's most viewed videos of a query (sort = views, upload date = this week)."""
    r = requests.post("https://www.youtube.com/youtubei/v1/search?prettyPrint=false", headers=UA, timeout=30,
                      json={"context": {"client": WEB_CLIENT}, "query": query, "params": "CAMSAggD"})
    r.raise_for_status()
    vids: list = []
    _collect_key(r.json(), "videoRenderer", vids)
    rows = [_video_row(v, f"{_text(v.get('viewCountText'))} {_text(v.get('publishedTimeText'))}") for v in vids]
    return [x for x in rows if x and _AR.search(x["title"])]


def youtube_games(pause: float = 0.6) -> dict:
    """What is trending in games on YouTube in the Gulf now, with no game named beforehand. A video trending in
    several countries is kept once with all its countries."""
    vids: dict[str, dict] = {}
    live, errors = [], []
    for gl in GULF:
        try:
            page = gaming_page(gl)
            for x in page["videos"]:
                vids.setdefault(x["id"], {**x, "countries": []})["countries"].append(gl)
            live = live or page["live_games"]
        except Exception as e:  # noqa: BLE001
            errors.append(f"gaming page {gl}: {str(e)[:120]}")
        time.sleep(pause)
    week: dict[str, dict] = {}
    for q in GAME_QUERIES:
        try:
            for x in week_search(q):
                week.setdefault(x["id"], x)
        except Exception as e:  # noqa: BLE001
            errors.append(f"week search '{q}': {str(e)[:120]}")
        time.sleep(pause)
    by_speed = lambda d: sorted(d.values(), key=lambda x: -x["per_day"])  # noqa: E731
    # Saudi Arabia first, then what trends in more Gulf countries, then speed
    top = sorted(vids.values(), key=lambda x: ("SA" not in x["countries"], -len(x["countries"]), -x["per_day"]))
    return {"trending": top[:45], "week": by_speed(week)[:40], "live_games": live[:12], "errors": errors}


def ios_top_sa(n: int = 20) -> list[str]:
    """Top free games of the Saudi App Store today (Apple's RSS feed, no key)."""
    r = requests.get(f"https://itunes.apple.com/sa/rss/topfreeapplications/limit={n}/genre=6014/json",
                     headers=UA, timeout=30)
    r.raise_for_status()
    return [e["im:name"]["label"] for e in (r.json().get("feed") or {}).get("entry", [])]


def owner_of(video_id: str) -> str | None:
    """The channel (UC...) of a video, from YouTube's watch-page data (the player answer wants a login)."""
    r = requests.post("https://www.youtube.com/youtubei/v1/next?prettyPrint=false",
                      json={"context": {"client": WEB_CLIENT}, "videoId": video_id}, headers=UA, timeout=30)
    r.raise_for_status()
    m = re.search(r'"videoOwnerRenderer".{0,1500}?"browseId":"(UC[\w-]{22})"', r.text)
    return m.group(1) if m else None


def outlier_shorts(cands: list[dict], most: int = 12, keep: int = 10, errors: list | None = None) -> list[dict]:
    """The Shorts that beat their own channel's usual views the most (pattern of youtube-niche-finder): for the
    fastest candidates, views / median views of the channel's latest Shorts. A big ratio means the idea worked,
    not the channel's fame. Only ratios of 2x or more are kept."""
    out, median_of = [], {}
    for c in cands[:most]:
        try:
            cid = owner_of(c["id"])
            if not cid:
                continue
            if cid not in median_of:
                views = [x["views"] for x in channel_items(cid, max_pages=1) if isinstance(x.get("views"), int)]
                median_of[cid] = statistics.median(views) if len(views) >= 5 else None
            med = median_of[cid]
            if med:
                out.append({**c, "channel": cid, "channel_median": int(med),
                            "outlier": round(c["views"] / max(med, 1), 1)})
        except Exception as e:  # noqa: BLE001
            if errors is not None:
                errors.append(f"outlier {c.get('id')}: {str(e)[:120]}")
        time.sleep(0.4)
    return sorted([x for x in out if x["outlier"] >= 2], key=lambda x: -x["outlier"])[:keep]


def saudi_charts() -> tuple[dict, list[str]]:
    """All four Saudi charts; a source that fails is left out and named in the errors."""
    out, errors = {}, []
    for key, fn in (("roblox_sa", roblox_sa), ("yt_rising_sa", yt_rising_sa),
                    ("ios_top_sa", ios_top_sa)):
        try:
            out[key] = fn()
        except Exception as e:  # noqa: BLE001
            errors.append(f"{key}: {str(e)[:160]}")
            out[key] = {} if key != "ios_top_sa" else []
    errors += [f"yt_rising_sa {x}" for x in (out.get("yt_rising_sa") or {}).pop("_errors", [])]
    return out, errors


def rising_queries(charts: dict, most: int = 4) -> list[str]:
    """A few rising Saudi YouTube searches to add to the Shorts searches: only those about a game (a rising
    search that is just a person's name is no game trend)."""
    game_words = ("لعب", "العاب", "قيم", "ماب", "سكن", "تحديث", "سيزون")
    qs = [q for v in (charts.get("yt_rising_sa") or {}).values() for q in v
          if _AR.search(q) and any(w in q + " " for w in game_words)]
    return list(dict.fromkeys(qs))[:most]


# ------------------------------------------------------------------ collect

def collect(seeds: list[str] | None = None, expand: int = 2, pause: float = 0.6, category: str | None = None) -> dict:
    """Trend seeds (1 autocomplete expansion each) + the seeds of today's sketch angle (2 expansions each).
    About 35 YouTube searches; YouTube answers 403 to a machine that searches too much, so after three
    refusals in a row it waits once and then stops searching (autocomplete still carries the trends)."""
    if seeds is None:
        seeds = list(dict.fromkeys(TREND_SEEDS + (CATEGORIES.get(category) or [])))
    errors: list[str] = []
    searched: dict[str, list[str]] = {}
    queries: list[str] = []
    charts, chart_errors = saudi_charts()
    errors += chart_errors
    games = youtube_games(pause)        # first, while YouTube still answers every search
    errors += games.pop("errors", [])
    for s in seeds:
        try:
            sug = [x for x in suggest(s) if _AR.search(x)]
        except Exception as e:  # noqa: BLE001
            errors.append(f"suggest '{s}': {e}")
            sug = []
        searched[s] = sug
        queries.append(s)
        queries.extend(sug[:1 if s in TREND_SEEDS else expand])
        time.sleep(pause)
    queries.extend(rising_queries(charts))
    shorts: dict[str, dict] = {}
    refused, waited = 0, False
    for q in dict.fromkeys(queries):
        try:
            for it in shorts_search(q):
                if not _AR.search(it["title"]):
                    continue
                if it["id"] not in shorts or it["views"] > shorts[it["id"]]["views"]:
                    shorts[it["id"]] = it
            refused = 0
        except Exception as e:  # noqa: BLE001
            errors.append(f"search '{q}': {e}")
            refused = refused + 1 if "403" in str(e) or "429" in str(e) else 0
            if refused >= 3:
                if waited:
                    errors.append("YouTube search refused repeatedly: stopped searching")
                    break
                waited, refused = True, 0
                time.sleep(45)
        time.sleep(pause)
    allv = list(shorts.values())
    hot = sorted([x for x in allv if (x["age_days"] or 9999) <= 90 and x["views"] >= 20000],
                 key=lambda x: (x["per_day"] or 0), reverse=True)
    fresh = sorted([x for x in allv if (x["age_days"] or 9999) <= FRESH_DAYS and x["views"] >= 1000],
                   key=lambda x: (x["per_day"] or 0), reverse=True)
    proven = sorted(allv, key=lambda x: x["views"], reverse=True)
    seen_ids: set = set()
    pool = [x for x in fresh + hot if not (x["id"] in seen_ids or seen_ids.add(x["id"]))]
    outliers = outlier_shorts(pool, errors=errors)
    try:
        trends = google_trends()
    except Exception as e:  # noqa: BLE001
        errors.append(f"google trends: {e}")
        trends = []
    try:
        steam = steam_top()
    except Exception as e:  # noqa: BLE001
        errors.append(f"steam: {e}")
        steam = []
    ev = {"collected_at": datetime.now(timezone.utc).isoformat(timespec="seconds"), "yt_games": games,
          "queries": len(dict.fromkeys(queries)), "autocomplete": searched,
          "fresh_shorts": fresh[:40], "hot_shorts": hot[:40], "proven_shorts": proven[:40],
          "outlier_shorts": outliers, "shorts_total": len(allv), "steam_top": steam, "google_trends_sa": trends,
          **charts, "errors": errors}
    log(f"evidence: {len(allv)} Arabic Shorts ({len(fresh)} from the last {FRESH_DAYS} days, {len(hot)} hot) "
        f"from {ev['queries']} searches, {len(steam)} Steam games, {len(trends)} Google trends, "
        f"Roblox SA {sum(len(v) for v in (charts.get('roblox_sa') or {}).values())}, "
        f"rising searches {sum(len(v) for v in (charts.get('yt_rising_sa') or {}).values())}, "
        f"App Store {len(charts.get('ios_top_sa') or [])}, outliers {len(outliers)}, "
        f"YouTube gaming page {len(games['trending'])} videos, this week {len(games['week'])}, "
        f"{len(errors)} errors")
    return ev


# ------------------------------------------------------------------ invent (LLM)

FORMAT = (
    "Channel 'رانكد' — YouTube Shorts for Saudi/Gulf teenage girls and boys (13-19). Every Short is a 20-30 "
    "second DIALOGUE of a real everyday SITUATION (موقف) of one Saudi family — NOT comedy: no jokes written for "
    "laughs, no punchline, no sarcasm show; the pull is a real problem, tension that grows and a surprising or "
    "touching turn in the last line: سلطان (boy, 16, loves gaming), نوف (his sister, 15, "
    "smart, often wins), الأم, الأب and الأخ الصغير. The writers think like Saudis who grew up in a Saudi "
    "house: every situation and detail must feel like a real Saudi home and daily life (المجلس، المطبخ، المكيف، "
    "الشاهي والقهوة، البقالة، الاستراحة، السيارة، جمعة العائلة، المدرسة والدوام، قروب الواتساب العائلي). The sketches "
    "are everyday family situations every Saudi teenager lives at home, at school and on family outings; games and "
    "phones are part of the kids' life and appear when natural, but the tension comes from the family situation — "
    "or, on trend days, the game trend happening right now. The kids are cheeky with each other but always "
    "respectful to Mum and Dad (يمه، يبه): never an insult or gamer slang like «نوب» aimed at a parent. Fast "
    "back-and-forth lines, rising tension and a surprising or touching turn as the last line. PURE STORY: no "
    "advice, no lesson, "
    "no moral, no explanation, no 'the reason is'. Natural Saudi colloquial (white Saudi dialect, never Fusha); "
    "gamer words Saudis really use (رانكد، لاق، سكواد، تيم، سكن، شدات، سيرفر، لوبي) only when the situation is "
    "about a game. Clean for families: no romance, no insults to regions, tribes, nationalities or groups, no "
    "swearing, no real people, streamers or celebrities, no gambling or pushing real-money purchases, nothing "
    "scary, no violence beyond normal in-game talk, nothing political or religious. Game names may be said; "
    "pictures never show a game's own characters, logos or screens."
)

# The story series (owner, 2026-12-19). The trend of the day keeps FORMAT (the gaming family sketch).
STORY_FORMAT = (
    "Channel 'رانكد' — YouTube Shorts STORIES in Arabic for a wide Arab audience (teenagers and adults, girls and "
    "boys). Every Short is a 25-40 second story told by a narrator (الراوي) in natural white Saudi colloquial "
    "Arabic, with 1-3 story characters who say a few short lines in their own voices (also in white Saudi "
    "colloquial, whatever country the story is in). Stories come from daily life at home, at school and in the "
    "street, and from the history and the present of ANY nation. Each story: a first line that creates a burning "
    "question in under 2 seconds, one small problem that grows fast, a clever or surprising way out, and a "
    "twist in the LAST line that makes viewers want to watch again. Invented or unnamed people only (الملك، "
    "الوزير، الطباخ، التاجر، الجدة، الولد، البنت...): never a real named person, celebrity, streamer or a real "
    "tragedy or crime. PURE STORY: no lesson said out loud, no moral, no advice, no question to the audience "
    "inside the story. Clean for families: no romance, no insults to nations, regions, tribes or groups, no "
    "swearing, no gore or violence, nothing political or religious, no gambling. History stories get the era's "
    "clothes, places and objects right but never present an invented event as a true historical fact. A tale "
    "from the channel's story library keeps its events and the way of telling given with it, and its traditional "
    "folk characters (like جحا، السندباد، علي بابا) may keep their names, since they are not real people."
)


def pick_categories(n: int) -> list[str]:
    """Least recently used categories first, so the channel rotates through the whole mix."""
    used = read_json(USED_FILE, [])
    last: dict[str, int] = {}
    for k, u in enumerate(used):
        if u.get("category"):
            last[u["category"]] = k
    return sorted(CATEGORIES, key=lambda c: last.get(c, -1))[:n]


RUNS_PER_DAY = 2                # the control page starts a run at 11:07 and 17:07 UTC (14:07 and 20:07 Riyadh)
# One step forward when the channel went from three runs a day to two (2026-12-17), so the first afternoon run
# of the new rotation did not repeat the trend track of that morning's video.
ROTATION_OFFSET = 1


def run_slot(now=None) -> int:
    """Which of the day's runs this is: 0 afternoon, 1 evening (by the UTC hour it starts; the afternoon slot's
    extra tries run until 17:00 UTC, 20:00 Riyadh)."""
    h = (now or datetime.now(timezone.utc)).hour
    return 0 if h < 17 else 1


def _turn(day=None, slot=None) -> int:
    """The number of this run in the endless rotation: one step every run, two runs a day."""
    d = (day or datetime.now(timezone.utc).date()).toordinal()
    k = run_slot() if slot is None else slot
    return d * RUNS_PER_DAY + k + ROTATION_OFFSET


# The three opening styles of a sketch. The first line uses one of them; consecutive videos never share one.
HOOKS = {
    "result": ("الكارثة من أولها",
               "line 1 names the concrete disaster happening right now and who caused it, in one breath, so a "
               "stranger knows the stakes at once (like «أخوي باع سيكلي عشان يشحن روبلوكس!»); never a stock "
               "teaser like «ما توقعت…», and without giving away the turn of the last line"),
    "trap": ("الفخ أو المقلب",
             "a character says he was talked into something small by another character and it was a trap (like "
             "«نوف أقنعتني أسوي ... وما دريت إنه فخ»), the situation shows how"),
    "challenge": ("التحدي السريع",
                  "a character has one try or a few seconds to reach a goal in the game, with a real cost if he "
                  "fails (like «عندي محاولة وحدة أفوز، وإذا خسرت أغسل الصحون»), the situation shows the attempt"),
    "cold_open": ("نبدأ من نص الحدث",
                  "the situation opens on its loudest moment: a shout or a shocked line from the middle of the action "
                  "(like «لا لا لا! مين فصل الواي فاي؟!»), then the next lines show how it got there; no summary, "
                  "no spoiler of the ending"),
    "irony": ("المفارقة",
              "a character states something big about himself or someone, then a small «إلا…» breaks it (like «أبوي "
              "أقوى رجل في الحارة… إلا قدام فاتورة الشحن»); the situation proves the «إلا»"),
    "rule": ("القانون الغريب",
             "a character reveals a strange rule of this house like a small mystery (like «في بيتنا قانون واحد… "
             "واللي يكسره يختفي السوني»); the situation shows someone breaking it"),
}
# The styles the rotation uses; "rule" belongs to the house-rules series.
HOOK_ROTATION = ["cold_open", "result", "irony", "trap", "challenge"]


def hook_type(day=None, slot=None) -> str:
    """The opening style of this run. It moves one step every run (two a day), so two videos in a row never
    open the same way. HOOK in the environment overrides it."""
    forced = os.environ.get("HOOK")
    if forced in HOOKS:
        return forced
    return HOOK_ROTATION[_turn(day, slot) % len(HOOK_ROTATION)]


LEARN_MIN = 10          # published videos at least LEARN_AGE days old before the views steer the tracks
LEARN_AGE = 2
PAUSE_DAYS = 10         # a track with 2+ measured videos and no win sits out, and is tried again after this many days
TRACK_WHY = {"why": "rotation"}


def track_of(r: dict) -> str | None:
    """The track an earlier video belonged to: its series (named in the idea or as the title's prefix «series N:»),
    else the trend of the day (a sketch angle, or a video from before the series began on 2026-12-16)."""
    for k in ("series", "category"):
        if r.get(k) in SERIES:
            return r[k]
    title = str(r.get("title") or "")
    for name in SERIES:
        if re.match(re.escape(name) + r"\s*\d+\s*[:：]", title):
            return name
    if r.get("category") == "سكن الترند":     # the skin videos of 2026-12-27/28
        return TREND_TRACK
    if r.get("category") in CATEGORIES or (r.get("date") and not r.get("category")):
        return TREND_TRACK
    return None


def learned_track(base: str) -> str:
    """Thompson sampling over the tracks from the channel's own views: a video "wins" when its views reach the
    median of the channel's videos that are at least LEARN_AGE days old. Each track draws from
    Beta(1 + wins, 1 + losses) and the highest draw makes the next video, so the mix moves toward what viewers
    watch and still tries the others. This is the evening video: family series only, never the same
    one two evenings in a row (the afternoon is always the game trend, see day_track). With fewer than LEARN_MIN measured videos the plain rotation
    (base) stays."""
    rows = [r for r in past_ideas() if track_of(r) and r.get("date")]
    rows.sort(key=lambda r: str(r["date"]))
    today = datetime.now(timezone.utc).date()

    def age(r):
        try:
            return (today - date.fromisoformat(str(r["date"])[:10])).days
        except ValueError:
            return -1
    aged = [r for r in rows if isinstance(r.get("views"), int) and age(r) >= LEARN_AGE]
    if len(aged) < LEARN_MIN:
        TRACK_WHY.update(why=f"rotation ({len(aged)} of {LEARN_MIN} measured videos)")
        return base
    med = statistics.median(r["views"] for r in aged)
    score = {t: [1, 1] for t in dict.fromkeys(list(TRACKS) + list(SERIES))}
    for r in aged:
        score[track_of(r)][0 if r["views"] >= med else 1] += 1
    recent = [track_of(r) for r in rows][-10:]
    last = recent[-1] if recent else None
    last_day = {}
    for r in rows:
        last_day[track_of(r)] = max(last_day.get(track_of(r), -1), -age(r))
    paused = {t for t in score if score[t][0] == 1 and score[t][1] >= 3          # no win in 2+ measured videos
              and -last_day.get(t, -10**6) < PAUSE_DAYS}                       # and tried within PAUSE_DAYS
    before = next((t for t in reversed(recent) if t in FAMILY_TRACKS), None)     # not the same series two evenings
    pool = [t for t in FAMILY_TRACKS if t != before and t not in paused] or [t for t in FAMILY_TRACKS if t != before]
    draws = {t: random.betavariate(*score[t]) for t in pool}
    pick = max(draws, key=draws.get)
    TRACK_WHY.update(why="learned from views", median=med, score=score, paused=sorted(paused),
                     draws={t: round(v, 3) for t, v in draws.items()})
    return pick


def day_track(day=None, slot=None) -> str:
    """The story track of this run: TRACK in the environment; for a given day/slot the calendar rotation; for the
    run of now the rotation until enough videos are measured, then learned_track()."""
    forced = os.environ.get("TRACK", "").strip()
    if forced in SERIES or forced == TREND_TRACK:
        TRACK_WHY.update(why="forced")
        return forced
    base = TRACKS[_turn(day, slot) % len(TRACKS)]
    if day is None and slot is None:
        base = FAMILY_TRACKS[today_sa().toordinal() % len(FAMILY_TRACKS)]
    if day is not None or slot is not None:
        return base
    big = calendar_sa.big_day(today_sa())
    if big and run_slot() == 0 and "المواسم والمناسبات" in SERIES:
        TRACK_WHY.update(why=f"occasion today: {big}")
        return "المواسم والمناسبات"
    if run_slot() == 0:      # owner, 2026-12-30: every day's afternoon Short is the game trend of that moment
        TRACK_WHY.update(why="daily game trend")
        return TREND_TRACK
    if os.environ.get("LEARN", "1") == "0":
        return base
    try:
        return learned_track(base)
    except Exception as e:  # noqa: BLE001
        TRACK_WHY.update(why=f"rotation (learning failed: {str(e)[:120]})")
        return base


def series_titles(series: str, titles: list[str] | None = None) -> list[tuple[int, str]]:
    """Episodes of a series already published or made: [(number, title)], oldest first."""
    pat = re.compile(r"^\s*" + re.escape(series) + r"\s*(\d+)\s*[:：]")
    out = []
    for t in (history() if titles is None else titles):
        m = pat.match(t)
        if m:
            out.append((int(m.group(1)), t))
    return sorted(set(out))


def next_episode(series: str, titles: list[str] | None = None) -> int:
    eps = series_titles(series, titles)
    return (max(n for n, _ in eps) + 1) if eps else 1


def day_category(day=None, slot=None) -> str:
    """One category per video. With a local history: the least recently used one. On a fresh machine
    (the scheduled cloud run keeps no files): the calendar day and the run of the day pick it, so the two
    videos of a day get two different angles and all ten angles come round every five days."""
    used = read_json(USED_FILE, [])
    if any(u.get("category") for u in used):
        return pick_categories(1)[0]
    cats = list(CATEGORIES)
    return cats[_turn(day, slot) % len(cats)]


# Every idea ever made (title, family, situation, twist), carried from the `daily` branch into each cloud run by
# tools/build_notebook.py (IDEAS_ALL = the file's path), so the writer and the repeat check see ALL of them.
_PAST: list[dict] | None = None


def past_ideas() -> list[dict]:
    """All earlier ideas, oldest first: the carried memory, this machine's own list, and every channel title."""
    global _PAST
    if _PAST is None:
        rows = list(read_json(os.environ.get("IDEAS_ALL") or "/nonexistent", [])) + list(read_json(USED_FILE, []))
        try:
            rows += [{"title": x["title"], "views": x["views"]} for x in reversed(channel_items())]
        except Exception as e:  # noqa: BLE001
            log(f"channel titles unavailable: {e}")
        out: dict[str, dict] = {}
        for r in rows:
            t = str(r.get("title") or "").strip() if isinstance(r, dict) else ""
            if t:
                out[t] = {**out.get(t, {}), **{k: v for k, v in r.items() if v or (k == "views" and v == 0)}}
        _PAST = list(out.values())
        log(f"memory: {len(_PAST)} earlier ideas")
    return _PAST


def situation(r: dict) -> str:
    return " / ".join(str(x).strip() for x in (r.get("premise") or r.get("subject"), r.get("twist")) if x)


def past_block(rows: list[dict], avoid: list[dict] | None = None) -> str:
    lines = [f"- {r['title']}" + (f" — {situation(r)}" if situation(r) else "") for r in rows]
    lines += [f"- {a['title']} — {a.get('premise', '')} (just rejected: {a.get('repeat_of') or 'a repeat'})"
              for a in (avoid or [])]
    return "\n".join(lines) or "- (none yet)"


def history() -> list[str]:
    return [r["title"] for r in past_ideas()]


REPEAT = """You check an Arabic stories and comedy YouTube Shorts channel for repeated ideas.
ALREADY MADE (every idea the channel ever made: title — situation / twist):
{past}

NEW CANDIDATES:
{cands}

A candidate is a REPEAT when its situation, its main object or its twist/joke is the same as or very close to an
earlier idea, even in other words, with other characters, another country, another game or another title. A
different situation in the same series is NOT a repeat.
Also check every candidate for two more faults:
- real_person: it names or is about a real person (a singer, streamer, YouTuber, influencer, footballer, celebrity,
  public figure or a real named historical figure), also when a game is named after that person; an unnamed or
  invented king, merchant or child in a real era is NOT a real person;
- unsafe: a child could copy something dangerous from it (fire or lighters, fireworks, sockets or wires, knives,
  medicine, smoking or vaping, petrol or chemicals, climbing high places, driving or drifting a car).
Return ONLY JSON:
{{"verdicts":[{{"i":<candidate number>,"repeat_of":"<the earlier title it repeats, or empty>",
"real_person":"<the real person's name, or empty>","unsafe":"<the danger, or empty>"}}]}}"""


def _validate_repeats(d):
    v = d.get("verdicts") if isinstance(d, dict) else None
    if not isinstance(v, list) or not all(isinstance(x, dict) and isinstance(x.get("i"), int) for x in v):
        raise ValueError("verdicts needed")


def repeats(cands: list[dict], generate) -> dict[int, str]:
    """{candidate index: why it is rejected} for every candidate that repeats an earlier idea, is about a real
    person, or shows something dangerous a child could copy."""
    past = past_ideas()
    txt = "\n".join(f"{i}. {c['title']} — {c.get('premise', '')} / {c.get('twist', '')} / {c.get('punchline', '')}"
                    for i, c in enumerate(cands))
    d = generate(REPEAT.format(past=past_block(past), cands=txt), temperature=0.1, validate=_validate_repeats)
    out = {}
    for x in d["verdicts"]:
        if not 0 <= x["i"] < len(cands):
            continue
        rep, who, risk = (str(x.get(k) or "").strip() for k in ("repeat_of", "real_person", "unsafe"))
        if rep:
            out[x["i"]] = rep
        elif who:
            out[x["i"]] = f"real person: {who}"
        elif risk:
            out[x["i"]] = f"dangerous for children to copy: {risk}"
    return out


def chart_lines(ev: dict) -> dict:
    """The Saudi charts as prompt text (each "- (none)" when the source gave nothing)."""
    rb = ev.get("roblox_sa") or {}
    roblox = "\n".join(f"- {name}: " + "، ".join(f"{g['name']} ({g['players']:,} players)" if g.get("players")
                                                 else g["name"] for g in rb.get(key, [])[:12])
                       for key, name in (("top-trending", "Top Trending"), ("up-and-coming", "Up-and-Coming"))
                       if rb.get(key)) or "- (none)"
    rising = "\n".join(f"- {k}: " + " | ".join(v) for k, v in (ev.get("yt_rising_sa") or {}).items() if v) or "- (none)"
    ios = "، ".join(ev.get("ios_top_sa") or []) or "(none)"
    return {"roblox": roblox, "rising": rising, "ios": ios}


def build_prompt(ev: dict, used_titles: list[str], n: int, cats: list[str] | None = None,
                 series: str | None = None, episode: int | None = None, avoid: list[dict] | None = None,
                 note: str | None = None) -> str:
    if series:
        return series_prompt(ev, used_titles, n, series, episode or 1, avoid, note)
    cats = cats or pick_categories(n)
    fresh = "\n".join(f"- {s['views']:,} views in {s['age_days']:.0f} days ({s['per_day'] or 0:,}/day): {s['title']}"
                      for s in ev.get("fresh_shorts", [])[:30]) or "- (none)"
    hot = "\n".join(f"- {s['views']:,} views in {s['age_days']:.0f} days ({s['per_day'] or 0:,}/day): {s['title']}"
                    for s in ev["hot_shorts"][:20]) or "- (none)"
    proven = "\n".join(f"- {s['views']:,} views: {s['title']}" for s in ev["proven_shorts"][:15])
    outl = "\n".join(f"- {s['outlier']}x its channel's usual views ({s['views']:,} vs {s['channel_median']:,}): "
                     f"{s['title']}" for s in ev.get("outlier_shorts", [])[:10]) or "- (none)"
    auto = "\n".join(f"- {k}: " + " | ".join(v[:8]) for k, v in ev["autocomplete"].items() if v)
    steam = "، ".join(ev.get("steam_top", [])) or "(none)"
    gtr = "\n".join(f"- {t['term']} ({t['traffic']})" for t in ev["google_trends_sa"][:20])
    ch = chart_lines(ev)
    trends = "\n".join(
        f"{i}. {t['game']} — {t['trend']} (strength {t['strength']}/10). Why: {t['why']} Proof: "
        + " | ".join(str(x) for x in t["evidence"][:4])
        for i, t in enumerate(ev.get("detected") or [], 1)) or "(none: find the trend in the evidence yourself)"
    cal = calendar_sa.describe(today_sa())
    used = past_block(past_ideas(), avoid)
    if len(set(cats)) == 1:
        task = (f"invent {n} NEW situation ideas, all with the angle {cats[0]}, each built around a DIFFERENT game "
                f"trend from the evidence.")
    else:
        task = f"invent {n} NEW situation ideas, one for each of these angles in this order: {'، '.join(cats)}."
    return f"""You are the head writer of a YouTube Shorts channel of everyday family situations (not comedy).
{FORMAT}

Saudi calendar today (use it when an idea fits the season, an occasion or the school time): {cal}

EVIDENCE collected today in Saudi Arabia.
What people type into YouTube search right now (autocomplete; this shows which games, updates and seasons are rising):
{auto}

Arabic gaming Shorts uploaded in the last {FRESH_DAYS} days, fastest first (views per day):
{fresh}

Arabic gaming Shorts winning in the last 90 days:
{hot}

All-time most viewed Arabic gaming Shorts (evergreen situations):
{proven}

Arabic Shorts that beat their own channel's usual views the most (their IDEA worked, not the channel's fame —
the strongest signal of what viewers want now):
{outl}

Roblox games trending in Saudi Arabia right now (Roblox's own Saudi chart, players online now):
{ch['roblox']}

Rising YouTube searches in Saudi Arabia this week (Google Trends; ignore names of real people, streamers and
singers):
{ch['rising']}

THE GAME TRENDS IN SAUDI ARABIA AND THE GULF RIGHT NOW, strongest first (found today by analysing YouTube's gaming
page in every Gulf country and this week's most viewed gaming videos):
{trends}

Top free games in the Saudi App Store today (phones): {ch['ios']}

Steam most played games right now (PC, worldwide): {steam}

Google Trends Saudi Arabia today (use only game-related terms; ignore news, sport, politics):
{gtr}

Every idea already made (title — situation / twist). Do NOT repeat any situation, object or turn from this list:
{used}

TASK: {task}
Build every idea on one of THE GAME TRENDS above, the strongest first, a different one per idea: the exact thing that
is trending (the map, mode, skin, update or challenge) must drive the situation, so a player recognises it at once.
Never pick a game from your own memory: a game that is not in today's evidence is not a trend. A game on the Saudi Roblox chart may be played as itself (its name and how it
plays), but never show or name a real person even when a game is named after one. Each idea must name its trend and the evidence
line that proves it, must not copy any existing video's title or turn, and must grip girls and boys
alike. Return ONLY JSON:
{{"ideas":[{{"category":"<one of the angles above>","trend":"<the game trend, e.g. the new season of a game>",
"game":"<the game name as Saudis say it>","subject":"<the situation in 2-5 words>",
"title":"<Saudi colloquial title, max 60 chars, curiosity hook, no clickbait lies>",
"hook":"<first spoken line, max 10 words, Saudi colloquial>",
"premise":"<the situation in one line>","twist":"<the surprise in one line>",
"punchline":"<the last line: the surprising or touching turn>",
"evidence":"<which evidence lines show the trend is rising now>",
"score":<1-10 expected performance>}}]}}"""


def story_prompt(ev: dict, used_titles: list[str], n: int, series: str, episode: int,
                 avoid: list[dict] | None = None, note: str | None = None) -> str:
    """Ideas for a story series, led by the Arabic story Shorts that win right now (the series' own searches)."""
    sr = SERIES[series]
    outl = "\n".join(f"- {s['outlier']}x its channel's usual views ({s['views']:,} vs {s['channel_median']:,}): "
                     f"{s['title']}" for s in ev.get("outlier_shorts", [])[:10]) or "- (none)"
    fresh = "\n".join(f"- {s['views']:,} views in {s['age_days']:.0f} days: {s['title']}"
                      for s in ev.get("fresh_shorts", [])[:20]) or "- (none)"
    hot = "\n".join(f"- {s['views']:,} views: {s['title']}" for s in ev.get("hot_shorts", [])[:15]) or "- (none)"
    auto = "\n".join(f"- {k}: " + " | ".join(v[:8]) for k, v in ev.get("autocomplete", {}).items() if v) or "- (none)"
    done = "\n".join(f"- {t}" for _, t in series_titles(series, used_titles)) or "- (this is the first episode)"
    used = past_block(past_ideas(), avoid)
    today = calendar_sa.describe(today_sa())
    source = f"\nTHIS EPISODE'S TALE FROM THE STORY LIBRARY (tell THIS one, in this way):\n{note}\n" if note else ""
    if note:
        task = (f"TASK: invent {n} DIFFERENT ideas for episode {episode} that all tell THIS episode's library tale "
                f"above in its way of telling: each keeps its events (changed only where the way of telling says), "
                f"differs in where it starts, who leads and the hooking first line, and ends with a twist in the last "
                f"line.")
    else:
        task = (f"TASK: invent {n} DIFFERENT story ideas for episode {episode} of this series. Each has a place (and an "
                f"era for history), 1-3 invented or unnamed characters, a first line that makes people stop scrolling, "
                f"a problem that grows fast, a clever or surprising way out and a twist in the last line. Not a comedy: no "
                f"jokes written for laughs; the pull is curiosity, suspense and the surprise.")
    return f"""You are the head writer of a YouTube Shorts story channel.
{STORY_FORMAT}

STORY SERIES «{series}», episode {episode}.
Today's date (use it only if this series is about seasons and occasions): {today}
Premise of the series: {sr['premise']}
{source}
Arabic story Shorts that beat their own channel's usual views the most right now (their STORY worked, not the
channel's fame — learn what kind of story, hook and twist viewers want; never copy one):
{outl}

Arabic story Shorts uploaded in the last {FRESH_DAYS} days, fastest first:
{fresh}

Arabic story Shorts winning in the last 90 days:
{hot}

What people type into YouTube search for stories right now:
{auto}

Episodes already made in this series (do NOT repeat their story, place, people or twist):
{done}

Every idea already made on the channel (title — situation / twist). Do NOT repeat any of them:
{used}

{task} Return ONLY JSON:
{{"ideas":[{{"category":"{series}","trend":"<the place and era, e.g. a palace in ancient China>",
"game":"بدون","subject":"<the story in 2-5 words>",
"title":"<Arabic curiosity title in white Saudi colloquial, max 45 chars, without the series name; it will be prefixed>",
"hook":"<the narrator's first line, max 12 words>",
"premise":"<the story in one line>","twist":"<the twist in one line>",
"punchline":"<the last line of the story>",
"evidence":"<which winning story Shorts or searches show viewers want this kind of story>",
"score":<1-10 expected performance>}}]}}"""


def series_prompt(ev: dict, used_titles: list[str], n: int, series: str, episode: int,
                  avoid: list[dict] | None = None, note: str | None = None) -> str:
    sr = SERIES[series]
    if sr.get("story"):
        return story_prompt(ev, used_titles, n, series, episode, avoid, note)
    games = "\n".join(f"- {k}: " + " | ".join(v[:6]) for k, v in ev.get("autocomplete", {}).items() if v) or "- (none)"
    ch = chart_lines(ev)
    games += f"\n- Roblox chart in Saudi Arabia now:\n{ch['roblox']}\n- top phone games in Saudi Arabia: {ch['ios']}"
    done = "\n".join(f"- {t}" for _, t in series_titles(series, used_titles)) or "- (this is the first episode)"
    used = past_block(past_ideas(), avoid)
    today = calendar_sa.describe(today_sa())
    return f"""You are the head writer of a YouTube Shorts channel of everyday family situations (not comedy).
{FORMAT}

FAMILY SERIES «{series}», episode {episode}.
Saudi calendar today: {today}
Premise of the series: {sr['premise']}
Main cast of this series: {"، ".join(sr['cast'])}

Episodes already made (do NOT repeat their plan, situation or turn):
{done}

Every idea already made on the channel, in all families (title — situation / twist). Do NOT repeat any situation,
object or turn from this list:
{used}

What Saudi teenagers search right now (use a game name from here only if the situation needs one; the
console is called «السوني»):
{games}

TASK: invent {n} DIFFERENT ideas for episode {episode} of this series. Each is a NEW everyday Saudi family
situation a Saudi teenager recognises at once (not the same place, object or turn as an earlier episode), with a
clear plan or conflict, rising tension and a surprising or touching turn at the end. Gripping for girls and
boys alike, never written for laughs. Return ONLY JSON:
{{"ideas":[{{"category":"{series}","trend":"<the everyday situation of this episode>",
"game":"<the game or device in it, or «بدون»>","subject":"<the situation in 2-5 words>",
"title":"<Saudi colloquial curiosity title, max 45 chars, without the series name; it will be prefixed>",
"hook":"<first spoken line, max 10 words, Saudi colloquial>",
"premise":"<the situation in one line>","twist":"<the surprise in one line>",
"punchline":"<the last line: the surprising or touching turn>",
"evidence":"<why Saudi teens recognise this situation>",
"score":<1-10 expected performance>}}]}}"""


def _validate(n: int):
    keys = {"category", "trend", "game", "subject", "title", "hook", "premise", "twist", "punchline", "evidence",
            "score"}

    def ok(d):
        ideas = d.get("ideas") if isinstance(d, dict) else None
        if not isinstance(ideas, list) or not ideas:      # fewer than asked is fine: the best one is used
            raise ValueError("no ideas")
        for it in ideas:
            missing = keys - set(it)
            if missing:
                raise ValueError(f"idea missing {sorted(missing)}")
            if it["category"] not in CATEGORIES and it["category"] not in SERIES:
                raise ValueError(f"unknown category {it['category']}")
    return ok


def _validate_trends(d):
    ts = d.get("trends") if isinstance(d, dict) else None
    if not isinstance(ts, list) or not ts:
        raise ValueError("no trends")
    for t in ts:
        if not isinstance(t, dict) or {"game", "trend", "why", "evidence", "strength"} - set(t) \
                or not isinstance(t["evidence"], list) or not t["evidence"]:
            raise ValueError("trend incomplete")
        float(t["strength"])


def detect_trends(ev: dict, generate) -> list[dict]:
    """Gemini reads what YouTube shows in the Gulf now and says which games, and what in them, are the trend."""
    yg = ev.get("yt_games") or {}

    def rows(xs):
        return "\n".join(f"- {x['views']:,} views in {x['age_days']:.1f} days ({x['per_day']:,}/day)"
                         + (f" [{', '.join(x['countries'])}]" if x.get("countries") else "") + f": {x['title']}"
                         for x in xs) or "- (none)"
    ch = chart_lines(ev)
    auto = "\n".join(f"- {k}: " + " | ".join(v[:8]) for k, v in (ev.get("autocomplete") or {}).items() if v)
    since = str(date.fromordinal(today_sa().toordinal() - 5))
    made = [f"{r.get('title')} ({r.get('trend') or r.get('game') or ''})" for r in past_ideas()
            if str(r.get("date") or "")[:10] >= since]
    prompt = f"""You are a trend analyst. Find which VIDEO GAMES, and what exactly in them, are the trend among teenagers in
Saudi Arabia and the Gulf right now. Use only the data below, collected from YouTube today; never your own memory.

YouTube's gaming page, trending videos per Gulf country (the strongest signal; more countries = stronger):
{rows(yg.get('trending') or [])}

This week's most viewed Arabic videos from general gaming searches (ignore the ones that are not video games):
{rows(yg.get('week') or [])}

Fresh Arabic gaming Shorts, fastest first:
{rows([x for x in ev.get('fresh_shorts') or [] if x.get('per_day')][:25])}

What Saudis type into YouTube:
{auto or '- (none)'}

Rising YouTube searches in Saudi Arabia: {ch['rising']}
Roblox chart in Saudi Arabia: {ch['roblox']}
Most watched live games worldwide (weak signal): {'، '.join(yg.get('live_games') or []) or '(none)'}

Group the videos by game, then by what they share (a map, a mode, a skin, an update, a challenge). A trend needs
several signals, not one video. A streamer or a channel's own series is not a trend; the game played in it is.
Evidence is copied from the data, with its numbers.
Our own videos of the last 5 days: {" | ".join(made) or "(none)"}
"used" is true when one of them was already about this same thing (the same update, map, skin or mode; the same game
alone does not count). Return ONLY JSON, 3 to 5 trends, strongest first:
{{"trends":[{{"game":"<name as Saudis say it>","trend":"<exactly what is trending in it, Arabic>",
"why":"<one sentence>","evidence":["<title and numbers>"],"strength":<1-10>,"used":<true|false>}}]}}"""
    found = generate(prompt, temperature=0.2, validate=_validate_trends)["trends"]
    found.sort(key=lambda t: -float(t["strength"]))
    fresh = [t for t in found if t.get("used") is not True]
    if fresh:                 # the same trend is not filmed again within 5 days while another one is up
        log("already filmed: " + (" | ".join(t["trend"] for t in found if t not in fresh) or "none"))
        found = fresh
    for t in found:
        log(f"trend {t['strength']}/10: {t['game']} | {t['trend']}")
    return found[:5]


def invent(ev: dict, generate, n: int = 3, category: str | None = None, episode: int | None = None,
           avoid: list[dict] | None = None, note: str | None = None) -> list[dict]:
    """generate(prompt, temperature=..., validate=...) -> parsed JSON (brain.text_generate).
    category may be a sketch angle (trend of the day) or a series name (then episode is its number); note is the
    story-library seed note of this episode (story_library.pick_seed), carried into the prompt as it is."""
    series = category if category in SERIES else None
    cats = [category] * n if category else pick_categories(n)
    if not series and "detected" not in ev:
        try:
            ev["detected"] = detect_trends(ev, generate)
        except Exception as e:  # noqa: BLE001
            log(f"trend detection failed, the writer reads the raw evidence: {str(e)[:200]}")
            ev["detected"] = []
    data = generate(build_prompt(ev, history(), n, cats, series, episode, avoid, note), temperature=0.9,
                    validate=_validate(n))
    ideas = data["ideas"][:n]
    if category:
        for it in ideas:
            it["category"] = category
    return ideas


def mark_used(idea: dict) -> None:
    used = read_json(USED_FILE, [])
    used.append({"title": idea["title"], "category": idea.get("category"), "subject": idea.get("subject"),
                 "premise": idea.get("premise"), "twist": idea.get("twist"),
                 "trend": idea.get("trend"), "game": idea.get("game"),
                 "at": datetime.now(timezone.utc).isoformat(timespec="seconds")})
    write_json(USED_FILE, used)


def main() -> None:
    ap = argparse.ArgumentParser(description="collect today's evidence into STATE_DIR/evidence.json")
    ap.parse_args()
    write_json(EVIDENCE_FILE, collect())


if __name__ == "__main__":
    main()
