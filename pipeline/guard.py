"""Content guard for رانكد (since 2026-12-17), three filters on the finished board before any picture is drawn:

  1. safety    things a child could copy and get hurt by: fire and lighters, fireworks, electric sockets and
               shocks, knives and blades, medicine and pills, smoking and vaping, petrol and cleaning chemicals,
               drifting cars (words in the captions, the voice text, the title and the picture prompts);
  2. dialect   words of other Arabic dialects (Egyptian, Levantine) in the Saudi captions;
  3. swearing  insults and curses.
A word list only finds candidates; Gemini then rewrites the flagged lines (or answers that the line is harmless,
e.g. a power cut in a family scene), and the lists are checked again. Safety words left after that stop the
plan, so brain.py fails and run_daily.py writes a new one.

The tag guard (clean_tags) drops tags and hashtags that name a real person or have nothing to do with the
video, and keeps the tags under YouTube's 500-character limit.
"""
from __future__ import annotations

import json
import re

import short

_P = r"(?:وبال|وال|بال|فال|كال|لل|ال|و|ف|ب|ل|ك)?"

UNSAFE_AR = ["نار", "النار", "ولاعه", "ولاعات", "كبريت", "حريق", "حرايق", "يحرق", "تحرق", "احرق", "يولع", "تولع",
             "ولع", "طراطيع", "طرطيع", "مفرقعات", "فيش", "افياش", "مقبس", "صعقه", "يصعق", "انصعق", "التماس",
             "سكين", "سكاكين", "شفره", "ساطور", "خنجر", "دوا", "دواء", "ادويه", "حبوب", "بنادول", "مسكن",
             "سيجاره", "سجاير", "سجاره", "دخان", "يدخن", "تدخين", "شيشه", "معسل", "فيب", "بنزين", "كلور",
             "مبيد", "تفحيط", "يفحط"]
UNSAFE_EN = r"\b(fire|flames?|lighters?|matchsticks?|burning|fireworks?|electric (?:socket|shock)|sockets?|" \
            r"knife|knives|blades?|razors?|pills?|medicine|tablets? of|cigarettes?|smoking|vape|vaping|hookah|" \
            r"shisha|gasoline|petrol|bleach|drifting)\b"
DIALECT = ["عايز", "عاوز", "عايزه", "دلوقتي", "ازاي", "ازيك", "اوي", "هيك", "منيح", "هلق", "كتير",
           "بدي", "بدك", "مش", "مفيش", "بتاع", "بتاعي", "بتاعك", "بتاعه"]
SWEAR = ["يلعن", "لعنه", "تفو", "حمار", "كلب", "زق", "خرا", "حقير", "تبن"]

_AR_WORD = re.compile(r"[\u0621-\u064A]+")


def _hit(text, words):
    found = []
    toks = [short.norm(w) for w in _AR_WORD.findall(short._DIAC.sub("", text))]
    for w in words:
        n = short.norm(w)
        pat = re.compile(rf"^{_P}{re.escape(n)}$")
        if any(pat.match(t) for t in toks):
            found.append(w)
    return found


def issues(board):
    """[{"where", "scene", "kind", "words"}] for the board's title, lines, voice text and picture prompts."""
    out = []
    t = board.get("title", "")
    for kind, words in (("unsafe", UNSAFE_AR), ("swear", SWEAR)):
        hit = _hit(t, words)
        if hit:
            out.append({"where": "title", "scene": None, "kind": kind, "words": hit})
    for i, sc in enumerate(board.get("scenes", [])):
        text = f"{sc.get('say', '')} {sc.get('tts', '')}"
        for kind, words in (("unsafe", UNSAFE_AR), ("dialect", DIALECT), ("swear", SWEAR)):
            hit = _hit(text, words)
            if hit:
                out.append({"where": f"scene {i + 1}", "scene": i, "kind": kind, "words": sorted(set(hit))})
        en = sorted(set(m.group(0).lower() for m in re.finditer(UNSAFE_EN, sc.get("img", ""), re.I)))
        if en:
            out.append({"where": f"scene {i + 1} picture", "scene": i, "kind": "unsafe", "words": en})
    return out


FIX = """You are the safety editor of a Saudi YouTube Shorts comedy channel watched by teenagers and children.
A word filter flagged these places of the board:
{flags}

Board:
{board}

For each flagged place decide:
- "unsafe": would a child watching be shown or told to do something dangerous to copy (playing with fire or a
  lighter, fireworks, touching sockets or wires, knives or blades, taking medicine, smoking or vaping, petrol or
  cleaning chemicals, drifting a car)? Then rewrite that scene so the danger is gone and the joke stays (swap the
  object or action for a harmless one). A harmless mention (a power cut, a phone charger, Mum's cooking on the
  stove without kids touching it) may stay as it is.
- "dialect": replace words of other Arabic dialects with natural Saudi colloquial words.
- "swear": replace the insult or curse with a clean, still funny Saudi expression.
Keep the same speaker, the same number of words in "say" and "tts" (tts has the same words with tashkeel), and
the picture prompt rules (no text, no real game characters). Return ONLY JSON:
{{"title":"<the title, changed only if it was flagged>","scenes":[{{"i":<scene number>,"say":"","tts":"","img":""}}],
"kept":[{{"where":"<the flagged place>","word":"<the flagged word>","why":"<why it is harmless>"}}]}}
List in "scenes" only the scenes you changed."""


def _validate_fix(d):
    if not isinstance(d, dict) or not isinstance(d.get("scenes", []), list):
        raise ValueError("fix needs scenes")


def apply_fix(board, fix):
    if str(fix.get("title") or "").strip():
        board["title"] = fix["title"].strip()
    for c in fix.get("scenes") or []:
        try:
            i = int(c.get("i")) - 1
        except (TypeError, ValueError):
            continue
        if 0 <= i < len(board["scenes"]):
            sc = board["scenes"][i]
            new_say = str(c.get("say") or sc["say"]).strip()
            new_tts = str(c.get("tts") or new_say).strip()
            if len(new_say.split()) != len(new_tts.split()):
                new_tts = new_say
            sc.update(say=new_say, tts=new_tts, img=str(c.get("img") or sc["img"]).strip())
    return board


def check(board, gemini, log, report):
    """Filters the board in place. Raises RuntimeError when safety words are still there after one fix."""
    found = issues(board)
    report["guard_flags"] = found
    if not found:
        return board
    log("guard flagged: " + "; ".join(f"{f['where']} {f['kind']} {f['words']}" for f in found))
    flags = "\n".join(f"- {f['where']}: {f['kind']} ({', '.join(f['words'])})" for f in found)
    try:
        fix = gemini(FIX.format(flags=flags, board=json.dumps(board, ensure_ascii=False)), _validate_fix)
        board = apply_fix(board, fix)
        report["guard_fix"] = {"changed": [c.get("i") for c in fix.get("scenes") or []], "kept": fix.get("kept")}
    except Exception as e:  # noqa: BLE001
        report["guard_fix"] = {"error": str(e)[:200]}
        log(f"guard fix failed: {str(e)[:200]}")
    left = issues(board)
    kept = {(str(k.get("where", "")).strip(), str(k.get("word", "")).strip())
            for k in (report.get("guard_fix") or {}).get("kept") or [] if isinstance(k, dict)}
    kept_words = {w for _, w in kept}
    unsafe_left = [f for f in left if f["kind"] == "unsafe" and not all(w in kept_words for w in f["words"])]
    report["guard_left"] = left
    if unsafe_left:
        raise RuntimeError("guard: unsafe content left after the fix: "
                           + "; ".join(f"{f['where']} {f['words']}" for f in unsafe_left))
    return board


TAGS = """These are the YouTube tags and the description hashtags of one Saudi comedy Short.
Title: {title}
What happens: {story}
Tags: {tags}
Hashtags in the description: {hashtags}

Remove every tag or hashtag that (a) names a real person (singer, streamer, YouTuber, influencer, footballer,
celebrity, public figure), or (b) has nothing to do with this video. Keep the rest exactly as written, same order.
سلطان، نوف، الأم، الأب and الأخ الصغير are this channel's own cartoon characters and رانكد is the channel's name:
they are NOT real people, so keep every tag or hashtag made of these names.
Return ONLY JSON: {{"tags":[...],"hashtags":[...],"removed":[{{"tag":"","why":"real person|unrelated"}}]}}"""

HASHTAG = re.compile(r"#[\w\u0600-\u06FF]+")
OWN_NAMES = {"سلطان", "نوف", "الأم", "الأب", "الأخ", "الصغير", "الراوي", "رانكد", "ranked", "rankedksa"}


def own_tag(tag):
    """True when a tag or hashtag is made only of the channel's own character names or its name (e.g. «سلطان ونوف»)."""
    words = [w for w in re.split(r"[\s_#]+", str(tag).strip().lower()) if w]
    words = [w[1:] if w.startswith("و") and w[1:] in OWN_NAMES else w for w in words]
    return bool(words) and all(w in OWN_NAMES for w in words)


def tags_length(tags):
    """Characters YouTube counts for tags: a tag with a space counts its two quotes too, plus commas."""
    return sum(len(t) + (2 if " " in t else 0) for t in tags) + max(0, len(tags) - 1)


def _validate_tags(d):
    if not isinstance(d, dict) or not isinstance(d.get("tags"), list):
        raise ValueError("tags list needed")


def clean_tags(plan, gemini, log, report, limit=480):
    tags = [str(t).strip().lstrip("#") for t in plan.get("tags") or [] if str(t).strip()]
    desc = plan.get("description") or ""
    hashtags = HASHTAG.findall(desc)
    try:
        story = " / ".join(s.get("say", "") for s in plan.get("scenes", []))[:900]
        d = gemini(TAGS.format(title=plan.get("title", ""), story=story, tags=json.dumps(tags, ensure_ascii=False),
                               hashtags=json.dumps(hashtags, ensure_ascii=False)), _validate_tags)
        keep = {str(t).strip().lstrip("#") for t in d.get("tags") or []}
        tags = [t for t in tags if t in keep or own_tag(t)]
        keep_h = {str(h).strip() for h in d.get("hashtags") or []} | {h for h in hashtags if own_tag(h)}
        for h in hashtags:
            if h not in keep_h:
                desc = re.sub(rf"\s*{re.escape(h)}(?![\w\u0600-\u06FF])", "", desc)
        removed = [r for r in d.get("removed") or [] if isinstance(r, dict) and not own_tag(r.get("tag", ""))]
        report["tags_removed"] = removed
        if removed:
            log("tags removed: " + ", ".join(f"{r.get('tag')} ({r.get('why')})" for r in removed))
    except Exception as e:  # noqa: BLE001
        report["tags_removed"] = {"error": str(e)[:200]}
        log(f"tag guard failed, tags kept: {str(e)[:160]}")
    while tags and tags_length(tags) > limit:
        tags.pop()
    plan["tags"], plan["description"] = tags, desc.strip()
    return plan
