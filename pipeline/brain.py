#!/usr/bin/env python3
"""رانكد — writes one Short plan (plan.json) for short.py, end to end.
Since 2026-12-14: funny gamer dialogue sketches between the cartoon siblings سلطان and نوف, built on a game
trend of the day. No advice, no lesson.

  1. ideas.py        game trends of the day in Saudi Arabia (YouTube autocomplete + fresh Shorts + Steam +
                     Google Trends) + rotation of the sketch angles.
  2. /watch          the winning Shorts of that category are watched by Gemini (video understanding of the
                     YouTube URL, same engine idea as bradautomates/claude-video) -> hook, beats, pacing.
  3. Script          two stages: (a) titles + hook + the dialogue (speaker per line), (b) one scene per line
                     with its speaker, the spoken caption, the vowelled voice text, an image prompt and a
                     camera move.
  4. Storyboard      a strict editor pass approves or rewrites the board before anything is drawn
                     (the approval step of stickman-video-director), then the spelling gate of short.py.
  5. Critique        (since 2026-12-17) Gemini watches the finished Short before it is published and scores
                     it; run_daily.py redraws the pictures it names as broken (pattern of the Gemini cookbook's
                     video understanding quickstart).

    GEMINI_API_KEY=... RUN_DIR=... STATE_DIR=... python brain.py /path/plan.json
    GEMINI_API_KEY=... python brain.py critique short.mp4 plan.json critique.json
"""
import base64
import collections
import json
import os
import re
import sys
import time

import requests

import calendar_sa
import guard
import ideas
import short

GEMINI = "https://generativelanguage.googleapis.com/v1beta"
# Fast first, then the newer (slower, thinking) flash models. Google closed the 2.x models to new users on
# 2026-12-14 (HTTP 404), so they stay only as a last try; ranked() adds every other available flash model after
# these, newest first, so a newly released model is used without a code change.
TEXT_PREFS = ["gemini-3-flash", "gemini-3.8-flash", "gemini-3.7-flash", "gemini-3.6-flash", "gemini-3.5-flash",
              "gemini-3.1-flash-lite", "gemini-2.5-flash"]
VIDEO_PREFS = ["gemini-3-flash", "gemini-3.8-flash", "gemini-3.7-flash", "gemini-3.6-flash", "gemini-3.5-flash",
               "gemini-2.5-flash"]
VERSIONED = re.compile(r"^gemini-(\d+(?:\.\d+)?)-(flash|pro)")
WATCH_N = 3
REPORT = {"models": [], "errors": []}


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


# ------------------------------------------------------------------ Gemini
_KEYS = [k.strip() for k in (os.environ.get("GEMINI_API_KEYS") or os.environ.get("GEMINI_API_KEY", "")).split(",")
         if k.strip()]
_KEY_AT = [0]


def _key():
    if not _KEYS:
        raise SystemExit("GEMINI_API_KEY is missing")
    return _KEYS[_KEY_AT[0]]


def _next_key():
    """The free limit is per Google project: move on to the backup key, if there is one left."""
    if _KEY_AT[0] + 1 < len(_KEYS):
        _KEY_AT[0] += 1
        log(f"Gemini limit reached: switched to backup Gemini key {_KEY_AT[0] + 1}")
        _DEAD.clear()
        return True
    return False


_MODELS = None
_DEAD = set()


def models():
    global _MODELS
    if _MODELS is None:
        names, token = [], None
        while True:
            params = {"pageSize": 1000, **({"pageToken": token} if token else {})}
            r = requests.get(f"{GEMINI}/models", params=params, headers={"x-goog-api-key": _key()}, timeout=60)
            r.raise_for_status()
            js = r.json()
            names += [m["name"].split("/", 1)[1] for m in js.get("models", [])
                      if "generateContent" in m.get("supportedGenerationMethods", [])]
            token = js.get("nextPageToken")
            if not token:
                break
        _MODELS = names
    return _MODELS


def ranked(prefs):
    avail = [m for m in models() if not any(x in m for x in ("tts", "image", "embedding", "live", "audio", "computer",
                                                              "robotics", "customtools", "transcribe"))]
    out = []
    for p in prefs:
        cands = sorted([m for m in avail if m == p or m.startswith(p + "-")], key=lambda m: ("preview" in m, m))
        out += [m for m in cands if m not in out]
    rest = [m for m in avail if m not in out and VERSIONED.match(m)]
    rest.sort(key=lambda m: (VERSIONED.match(m).group(2) != "flash", "lite" in m,
                             -float(VERSIONED.match(m).group(1)), "preview" in m, m))
    return [m for m in out + rest if m not in _DEAD]


def extract_json(text):
    text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text.strip())
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        start = min([i for i in (text.find("{"), text.find("[")) if i >= 0], default=-1)
        if start < 0:
            raise ValueError("no JSON in model output")
        end = text.rfind("}" if text[start] == "{" else "]")
        return json.loads(text[start:end + 1])


def gemini(parts, prefs=TEXT_PREFS, temperature=0.8, validate=None, tag="text", timeout=600):
    errors = []
    for model in ranked(prefs):
        for attempt in range(2):
            try:
                body = {"contents": [{"role": "user", "parts": parts}],
                        "generationConfig": {"temperature": temperature, "maxOutputTokens": 16000,
                                             "responseMimeType": "application/json"}}
                r = requests.post(f"{GEMINI}/models/{model}:generateContent", json=body,
                                  headers={"x-goog-api-key": _key()}, timeout=timeout)
                if r.status_code == 429 and _next_key():
                    raise RuntimeError("HTTP 429: retrying with the backup key")
                if r.status_code in (403, 404) or (r.status_code == 429 and attempt == 1):
                    _DEAD.add(model)          # not allowed or out of quota: move on to the next model
                if r.status_code in (403, 404, 429):
                    raise RuntimeError(f"HTTP {r.status_code}: {r.text[:200]}")
                r.raise_for_status()
                cand = r.json()["candidates"][0]
                text = "".join(p.get("text", "") for p in cand["content"]["parts"] if not p.get("thought"))
                data = extract_json(text)
                if validate:
                    validate(data)
                REPORT["models"].append(f"{tag}:{model}")
                return data
            except Exception as e:  # noqa: BLE001
                errors.append(f"{model}: {str(e)[:160]}")
                log(f"{tag} via {model} failed: {str(e)[:160]}")
                if model in _DEAD:
                    break
                time.sleep(6 * (attempt + 1))
    raise RuntimeError(f"all Gemini models failed for {tag}: " + " | ".join(errors[-4:]))


def text_generate(prompt, temperature=0.8, validate=None):
    """Adapter with the signature ideas.invent() expects."""
    return gemini([{"text": prompt}], TEXT_PREFS, temperature, validate, tag="ideas")


# ------------------------------------------------------------------ /watch
WATCH_PROMPT = """Watch this YouTube Short completely (pictures and sound). Return ONLY JSON:
{"hook":"<what is said and shown in the first 2 seconds>",
 "beats":[{"t":"<mm:ss>","what":"<one line>"}],
 "pacing":"<cuts per 10 seconds, caption style, music/sfx use>",
 "emotion":"<the main emotional trigger>",
 "why_it_works":"<2 sentences>",
 "ending":"<how it ends / call to action>"}"""


def watch(short_item):
    url = f"https://www.youtube.com/watch?v={short_item['id']}"
    parts = [{"file_data": {"file_uri": url, "mime_type": "video/*"}}, {"text": WATCH_PROMPT}]
    res = gemini(parts, VIDEO_PREFS, 0.2, tag="watch")
    res.update({"title": short_item["title"], "views": short_item["views"], "url": short_item["url"]})
    return res


MODEL_VIDEOS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "assets", "model_videos.json")


def model_videos():
    """The owner's model videos (tools/study_video.py, 2026-12-21) as the writer sees them next to the watched winners:
    the writer copies their STRUCTURE with a new story of its own."""
    try:
        rows = json.load(open(MODEL_VIDEOS, encoding="utf-8"))
    except (OSError, ValueError):
        return []
    return [{"title": f"MODEL VIDEO chosen by the owner: copy this STRUCTURE with a new story ({m.get('source', '')})",
             "views": m.get("views"), "hook": m.get("hook"), "pacing": m.get("pacing"), "emotion": m.get("emotion"),
             "why_it_works": m.get("why_it_works"), "ending": m.get("turn"), "recipe": m.get("recipe"),
             "beats": [f"{b.get('t')} {b.get('purpose')}: {b.get('shown')} | {b.get('said')}" for b in
                       (m.get("beats") or [])][:14]} for m in rows]


def category_of(query):
    for cat, qs in ideas.CATEGORIES.items():
        if query in qs:
            return cat
    for cat, qs in ideas.CATEGORIES.items():   # autocomplete expansions start with their seed
        if any(query.startswith(q) for q in qs):
            return cat
    return None


# ------------------------------------------------------------------ script
SPEAKERS = ("سلطان", "نوف", "الأم", "الأب", "الأخ الصغير")
NARRATOR = "الراوي"
VOICE_TYPES = ("man", "woman", "old_man", "old_woman", "boy", "girl")
ALLOWED = list(SPEAKERS)      # speakers the validators accept; a story run sets the narrator and its own cast

STAGE1 = """{format}

You are writing ONE everyday family situation (not comedy) for this idea:
{idea}

What the winning gaming Shorts do (watched by a video model):
{watch}

STAGE 1 — write:
- 3 candidate titles (Saudi colloquial, curiosity, max 60 characters, no lies), then pick the best.
  {title_rule}
- the dialogue: 9 to 13 lines, 70-100 words in total (about 30-45 seconds). Each line has a speaker from
  {speakers} ({cast_rule}) and the words (3-12 words, natural Saudi colloquial as Saudis really talk at home, never
  Fusha; gamer slang only when the line is about a game). A character may speak in the first person about himself («أنا…»), like telling his own story.
  Line 1 is the hook: it must make a teenager stop scrolling in under 2 seconds. Hook style for this video:
  «{hook_name}» = {hook_rule}. A character says it in his own voice (there is no narrator), with fresh words made
  for this situation, never a stock phrase like «مستحيل تصدق» or «ما توقعت…»; it must not give away the turn of the
  last line.
  {focus} It builds fast, every line raises the stakes (no filler line, no joke written for laughs), and the
  LAST line is a surprising or touching turn that changes how the viewer sees everything before it. When it fits, the last line points straight
  back to line 1 (the same object, words or situation), so the Short loops smoothly when it starts again.
  No advice, no lesson, no moral, no question to the audience inside the dialogue.
  Correct Arabic spelling (hamzat, ة/ه, ى/ي) even in dialect words.
Return ONLY JSON: {{"titles":["","",""],"title":"","lines":[{{"speaker":"","text":""}}]}}"""

STAGE2 = """{format}

Characters (always write them exactly as these placeholders in image prompts):
{{S}} = سلطان: {S}
{{N}} = نوف: {N}
{{M}} = الأم: {M}
{{D}} = الأب: {D}
{{B}} = الأخ الصغير: {B}

Approved dialogue:
{script}

STAGE 2 — turn the dialogue into a scene table: exactly ONE scene per dialogue line, same order.
For every scene give:
- "speaker": the speaker of the line, one of {speakers}.
- "say": the exact words of the line, correctly spelled, used for the on-screen captions.
- "tts": the same words for the voice engine: identical, but put tashkeel on every word that can be read two
  ways and write dialect pronunciation (e.g. إن not أن).
- "img": an English prompt for ONE vertical cartoon picture: which characters ({{S}}/{{N}}/{{M}}/{{D}}/{{B}}
  placeholders), what they do, a big readable comic facial expression, and a colourful real Saudi home place
  (bedroom, living room with a big TV, kitchen, car, majlis, classroom, school yard). The speaker is in the picture.
  Screens only glow with abstract colours: never a real game's characters, logos or menus. No text, letters or
  speech bubbles in the picture. Framing: the characters stand in the middle and lower part of the frame with
  their heads below the upper third; the upper third is calm plain background (the captions go there); faces
  stay away from the right edge and the bottom fifth.
  The facial expression changes from scene to scene (shock, anger, smug grin, crying, panic, laughing), and the
  biggest reaction goes with the twist and the turn of the last line.
- "motion": push in / pull out / pan left / pan right / tilt up.
- "sfx": a short sound right after the line, or "none": "boom" (a shock or reveal), "fail" (a loss or an
  embarrassing moment), "ding" (an idea or a plan), "dun" (dramatic tension). At most 4 scenes have one; the
  twist and the last line usually do.
Also give "description" (2 short Saudi colloquial lines, then one question to the viewers about their own home,
like «وأمكم وش تسوي معكم؟», then 5 Arabic hashtags{hashtag_rule}) and "tags" (8 Arabic keywords, include the
situation and the game if there is one).
Search words: hashtags that winning Arabic gaming Shorts use today (pick the ones that fit this video for the
description): {winner_tags}
What people in Saudi Arabia type into YouTube search right now (use the phrases that really match this video
as tags, written exactly as people type them; never a phrase that does not fit): {search_phrases}
Return ONLY JSON: {{"title":"{title}","scenes":[{{"speaker":"","say":"","tts":"","img":"","motion":"","sfx":""}}],"description":"","tags":[]}}"""

STORY_STAGE1 = """{format}

You are writing ONE story Short for this idea:
{idea}

What the winning story Shorts do (watched by a video model):
{watch}

STAGE 1 — write:
- 3 candidate titles (white Saudi colloquial, curiosity, no lies), then pick the best. {title_rule}
- "cast": 1 to 3 story characters, each with "name" (a short Arabic role name the viewer understands at once, like
  الملك، الوزير، الطباخ، التاجر، الحارس، الجدة، الولد، البنت، المعلم، السواق — never a real person's name, never
  «الراوي», no two the same), "voice" (one of man, woman, old_man, old_woman, boy, girl) and "look" (English: the
  channel draws EVERY character, kings and grandmothers too, as a plain white round doodle with only two dot eyes
  and a mouth, so write the look as «a white doodle character wearing …»: the clothes of the era and place, the
  hat or headwear and one distinctive item; never «a man» or «a woman», never a face, beard, moustache, hair or skin).
- "lines": 8 to 11 lines, 60-85 words in total (about 25-38 seconds). Each line has a speaker — «الراوي» (the
  narrator) or one of the cast names — and the words (3-12 words, natural white Saudi colloquial, never Fusha).
  The narrator says about half of the lines and drives the story; the characters speak at the key moments.
  Line 1 is the narrator's hook: it must make a viewer stop scrolling in under 2 seconds by dropping him straight
  into the problem (like «ملك صيني صحى الصبح ولقى تاجه مكسور… والحفل بعد ساعة!»), with fresh words made for
  this story, never a stock opener like «مستحيل تصدق» or «قصة اليوم»; it must not give away the twist.
  {focus} Every line moves the story (no filler); the problem grows, then a clever or surprising way out,
  and the LAST line is the twist that turns everything upside-down. When it fits, the last line points back to
  line 1 (the same object or words), so the Short loops smoothly when it starts again.
  No lesson said out loud, no moral, no advice, no question to the audience inside the story.
  Correct Arabic spelling (hamzat, ة/ه, ى/ي) even in dialect words.
Return ONLY JSON: {{"titles":["","",""],"title":"","cast":[{{"name":"","voice":"","look":""}}],"lines":[{{"speaker":"","text":""}}]}}"""

STORY_STAGE2 = """{format}

Story characters (always write them exactly as these placeholders in image prompts):
{cast_lines}
The narrator «الراوي» is a voice only: never draw him.

Approved story:
{script}

STAGE 2 — turn the story into a scene table: exactly ONE scene per line, same order.
For every scene give:
- "speaker": the speaker of the line, one of {speakers}.
- "say": the exact words of the line, correctly spelled, used for the on-screen captions.
- "tts": the same words for the voice engine: identical, but put tashkeel on every word that can be read two
  ways and write dialect pronunciation.
- "img": an English prompt for ONE vertical cartoon picture of THIS moment of the story: which characters
  (placeholders), what they do, a big readable comic facial expression (mouth and eyebrows), and the story's real
  place and era ({place}) with rich period details. When the narrator speaks, show the moment he describes.
  No text, letters, numbers or speech bubbles in the picture. Framing: the characters stand in the middle and
  lower part of the frame with their heads below the upper third; the upper third is calm plain background (the
  captions go there); faces stay away from the right edge and the bottom fifth. The expression changes from scene
  to scene, and the biggest reaction goes with the twist.
- "motion": push in / pull out / pan left / pan right / tilt up.
- "sfx": a sound right after the line, or "none": "boom" (a shock or reveal), "fail" (a loss or an embarrassing
  moment), "ding" (an idea or a plan), "dun" (dramatic tension). At most 4 scenes have one; the twist usually does.
Also give "description" (2 short lines in white Saudi colloquial that tease the story without giving away the
twist, then one question to the viewers about the story, like «لو كنت مكان الطباخ وش بتسوي؟», then 5 Arabic
hashtags including #قصص and #{series_tag}) and "tags" (8 Arabic keywords people search for this kind of story:
the place, the era, the kind of story).
Search words: hashtags that winning Arabic story Shorts use today (pick the ones that fit this story): {winner_tags}
What people type into YouTube search right now (use the phrases that really match this story as tags, written
exactly as people type them; never a phrase that does not fit): {search_phrases}
Return ONLY JSON: {{"title":"{title}","scenes":[{{"speaker":"","say":"","tts":"","img":"","motion":"","sfx":""}}],"description":"","tags":[]}}"""

STORY_REVIEW = """You are the strict editor of an Arabic YouTube Shorts story channel. Approve or fix this board
before any picture is drawn. Check every item and FIX what fails (do not just comment):
1. Line 1 is the narrator's hook: it drops the viewer into the problem in under 2 seconds, is not a stock opener
   and does not give away the twist. The last line is a real twist (short, surprising).
2. It is a story, not a lesson: remove any moral, tip, advice or question to the audience from the lines (the
   description keeps its one question to the viewers).
3. Natural white Saudi colloquial in every line (narrator and characters), no Fusha phrases, no other dialects,
   no awkward machine wording, correct spelling.
4. Every word that can be read two ways has tashkeel in "tts"; "say" and "tts" have the same words.
5. Each scene has one speaker from {speakers}; a speaking character appears in its picture; the narrator is never
   drawn; placeholders kept exactly.
6. Pictures: cartoon, the story's real place and era, no text, letters or numbers, no real logos.
7. Total spoken words 60-85; 8-11 scenes. No filler line: every line moves the story.
{title_check}
8. Clean for families: no romance, no insults to nations, regions, tribes or groups, no swearing, no gore or
   violence, no real named people, nothing political or religious, no gambling.
9. Every line is understood on one hearing: it answers or follows the line before it, and every accusation or
   surprise has a reason the viewer already knows. Cause and effect hold from the first line to the last. Rewrite
   or replace a confusing line, a reply that does not answer, or a half-sentence.
10. The objects a line names are exactly the ones its scene's "img" shows, and the same object stays the same
   through the whole Short: fix the line or the "img" so they match.
{source}Board:
{board}
Return ONLY JSON: {{"approved_changes":["<what you changed>"],"board":<the full corrected board, same schema>}}"""


def validate_story_stage1(d):
    if not isinstance(d, dict) or not str(d.get("title", "")).strip():
        raise ValueError("stage 1 needs a title")
    cast = d.get("cast")
    if not isinstance(cast, list) or not 1 <= len(cast) <= 3:
        raise ValueError("stage 1 needs a cast of 1-3 characters")
    names = []
    for c in cast:
        name = str((c or {}).get("name", "")).strip()
        if not name or name == NARRATOR or name in names:
            raise ValueError(f"bad cast name: {c}")
        if c.get("voice") not in VOICE_TYPES:
            raise ValueError(f"voice of {name} must be one of {VOICE_TYPES}")
        if not str(c.get("look", "")).strip():
            raise ValueError(f"{name} needs a look")
        c["name"] = name
        names.append(name)
    allowed = [NARRATOR] + names
    lines = d.get("lines")
    if not isinstance(lines, list) or not 7 <= len(lines) <= 13:
        raise ValueError("stage 1 needs 8-11 story lines")
    for ln in lines:
        if str(ln.get("speaker", "")).strip() not in allowed or not str(ln.get("text", "")).strip():
            raise ValueError(f"bad story line (speaker must be one of {allowed}): {ln}")
        ln["speaker"] = ln["speaker"].strip()


REVIEW = """You are the strict editor of a Saudi YouTube Shorts channel of everyday family situations (not comedy) for
teenagers. Approve or fix
this board before any picture is drawn. Check every item and FIX what fails (do not just comment):
1. The first line hooks in under 2 seconds and the last line is a real turn (short, surprising or touching); no
   line is a joke written for laughs.
   The first line follows the hook style «{hook_name}» = {hook_rule}. It sounds like the character, is not a stock
   phrase, and does not give away the turn of the last line.
2. It is a situation, not advice: remove any lesson, moral, tip or question to the audience from the dialogue
   (the description keeps its one question to the viewers).
3. Natural Saudi colloquial as Saudis really talk at home (gamer slang only in lines about a game), no Fusha phrases, no awkward machine wording,
   correct spelling.
4. Every word that can be read two ways has tashkeel in "tts"; "say" and "tts" have the same words.
5. Each scene has one speaker from {speakers}; the speaker appears in its picture; placeholders kept.
6. Pictures: cartoon, Saudi home places, no real game characters, logos or menus, no text.
7. Total spoken words 70-100; 9-13 scenes. No filler line: every line raises the stakes.
{title_check}
8. Clean for girls and boys: no romance, no insults to groups, no swearing, no real people, no gambling.
   The kids are always respectful to Mum and Dad: no insult or slang like «نوب» aimed at a parent. Do not use
   «نوب» in a line نوف says or that names نوف (on screen it looks like her name); use another word.
Board:
{board}
Return ONLY JSON: {{"approved_changes":["<what you changed>"],"board":<the full corrected board, same schema>}}"""


HASHTAG = re.compile(r"#[\w\u0600-\u06FF]+")


SCHOOL_OUTFIT = "the kids wear their school uniform"


def search_words(ev, idea, most_tags=12, most_phrases=12):
    """Hashtags of the winning Arabic gaming Shorts and the Saudi search phrases closest to this idea, both taken
    from today's evidence (no extra request)."""
    count = collections.Counter()
    for s in ev.get("fresh_shorts", []) + ev.get("hot_shorts", []) + ev.get("proven_shorts", []):
        for h in set(HASHTAG.findall(s.get("title", ""))):
            if ideas._AR.search(h):
                count[h] += 1
    tags = [h for h, _ in count.most_common(most_tags)]
    phrases = [v for vals in (ev.get("autocomplete") or {}).values() for v in vals]
    phrases += [v for vals in (ev.get("yt_rising_sa") or {}).values() for v in vals]
    phrases = list(dict.fromkeys(p.strip() for p in phrases if p.strip()))
    words = {w for k in ("game", "trend", "subject") for w in str(idea.get(k) or "").split() if len(w) > 2}
    near = [p for p in phrases if any(w in p for w in words)]
    rest = [p for p in phrases if p not in near]
    return ("، ".join(tags) or "(none)"), (" | ".join((near + rest)[:most_phrases]) or "(none)")


def validate_stage1(d):
    if not isinstance(d, dict) or not str(d.get("title", "")).strip():
        raise ValueError("stage 1 needs a title")
    lines = d.get("lines")
    if not isinstance(lines, list) or not 7 <= len(lines) <= 15:
        raise ValueError("stage 1 needs 9-13 dialogue lines")
    for ln in lines:
        if ln.get("speaker") not in ALLOWED or not str(ln.get("text", "")).strip():
            raise ValueError(f"bad dialogue line: {ln}")


SFX = ("none", "boom", "fail", "ding", "dun")


def validate_board(b):
    if not isinstance(b, dict) or not isinstance(b.get("scenes"), list):
        raise ValueError("board without scenes")
    for sc in b["scenes"]:                       # an unknown or missing sound is simply no sound
        if isinstance(sc, dict) and sc.get("sfx") not in SFX:
            sc["sfx"] = "none"
    if not 7 <= len(b["scenes"]) <= 15:
        raise ValueError(f"{len(b['scenes'])} scenes")
    for s in b["scenes"]:
        for k in ("speaker", "say", "tts", "img", "motion"):
            if not str(s.get(k, "")).strip():
                raise ValueError(f"scene missing {k}")
        if s["speaker"] not in ALLOWED:
            raise ValueError(f"unknown speaker {s['speaker']}")
        a = [short.norm(w) for w in s["say"].split()]
        t = [short.norm(w) for w in s["tts"].split()]
        if len(a) != len(t):
            raise ValueError(f"say/tts word count differs: {s['say']} | {s['tts']}")
    if not str(b.get("title", "")).strip():
        raise ValueError("no title")


def validate_review(d):
    if not isinstance(d, dict):
        raise ValueError("review is not an object")
    validate_board(d.get("board"))


def series_title(title, series, episode):
    """«<series> <n>: <title>», whatever the model did with the prefix."""
    t = re.sub(r"^\s*" + re.escape(series) + r"\s*\d*\s*[:：\-–|]?\s*", "", str(title)).strip()
    return f"{series} {episode}: {t}"


def cap_sfx(scenes, most=4):
    """At most `most` comedy sounds per video, keeping the last ones (the twist and the punchline)."""
    marked = [i for i, sc in enumerate(scenes) if sc.get("sfx") in SFX[1:]]
    for i in marked[:-most] if len(marked) > most else []:
        scenes[i]["sfx"] = "none"
    return scenes


def to_plan(board, idea, hook=None, series=None, episode=None, cast=None):
    title = series_title(board["title"], series, episode) if series else board["title"]
    cap_sfx(board["scenes"])
    look = {"chars": short.PLAN["chars"], "style_prefix": short.STYLE_PREFIX, "style": short.STYLE}
    if cast:                                     # a story: its own characters, voices and place
        look = {"chars": {"ABC"[i]: short.doodle(c["look"]) for i, c in enumerate(cast)},
                "voices": dict({NARRATOR: "narrator"}, **{c["name"]: c["voice"] for c in cast}),
                "style_prefix": short.STORY_STYLE_PREFIX, "style": short.STORY_STYLE}
    return {"title": title, "category": idea.get("category"), "hook": hook, "idea": idea,
            "series": series, "episode": episode,
            "description": board.get("description", ""), "tags": board.get("tags", []), **look,
            "scenes": [{"speaker": s["speaker"], "say": s["say"].strip(), "tts": s["tts"].strip(),
                        "img": s["img"].strip(), "motion": s["motion"].strip(),
                        "sfx": s.get("sfx") if s.get("sfx") in SFX else "none"} for s in board["scenes"]]}


DIALECT_CHECK = """These words are in the captions of a Saudi colloquial Arabic video and are not in the Fusha dictionary.
For EACH word decide:
- "ok": it is a correct, common Saudi colloquial word or form, written the way Saudis normally write it
  (examples of ok: يجي، تجيه، دايم، وناسة، دقايق، تحسبونها، شايل، قروب، يبيله). English loanwords written in Arabic
  letters are ok only if Saudis really say them.
- "fix": it is a misspelling, a typo, or not Saudi (Egyptian/Levantine) -> give the correct Saudi spelling
  (one word, or the shortest natural replacement).
Words: {words}
Where they appear:
{lines}
Return ONLY JSON: {{"ok":["<word>"],"fix":{{"<word>":"<correct>"}}}}"""


def dialect_check(words, plan):
    lines = "\n".join(s["say"] for s in plan["scenes"] if any(w in s["say"] for w in words))
    lines = (plan.get("title", "") + "\n" + lines).strip()

    def ok(d):
        if not isinstance(d, dict) or not isinstance(d.get("ok", []), list) or not isinstance(d.get("fix", {}), dict):
            raise ValueError("bad dialect check")
        missing = [w for w in words if w not in d.get("ok", []) and w not in d.get("fix", {})]
        if missing:
            raise ValueError(f"words not judged: {missing}")
    return gemini([{"text": DIALECT_CHECK.format(words="، ".join(words), lines=lines)}], TEXT_PREFS, 0.1, ok,
                  tag="dialect")


_TOKEN = re.compile(r"^([^\u0621-\u064A]*)(.*?)([^\u0621-\u0652\u0670]*)$")


def apply_fixes(plan, fixes):
    """Replace whole caption words (captions and voice text alike, so the word counts stay equal)."""
    if not fixes:
        return
    def fix_text(text):
        out = []
        for tok in text.split():
            m = _TOKEN.match(tok)
            pre, core, post = m.groups() if m else ("", tok, "")
            bare = short._DIAC.sub("", core)
            out.append(pre + fixes[bare] + post if bare in fixes else tok)
        return " ".join(out)
    plan["title"] = fix_text(plan.get("title", ""))
    for sc in plan["scenes"]:
        sc["say"] = fix_text(sc["say"])
        sc["tts"] = fix_text(sc["tts"])


def proof_loop(plan, rounds=4):
    for attempt in range(rounds):
        try:
            short.proofread(plan)
            return plan
        except RuntimeError as e:
            if attempt == rounds - 1:
                raise
            issues = getattr(e, "issues", [])
            log(f"spelling round {attempt + 1}: {len(issues)} issue(s)")
            unknown = sorted({x["word"] for x in issues if x.get("kind") == "unknown"})
            hard = [x for x in issues if x.get("kind") != "unknown"]
            if unknown:
                res = dialect_check(unknown, plan)
                okw = [w for w in res.get("ok", []) if w in unknown]
                fixes = {w: f.strip() for w, f in res.get("fix", {}).items()
                         if w in unknown and f and f.strip() and f.strip() != w}
                plan.setdefault("dialect_ok", [])
                plan["dialect_ok"] = sorted(set(plan["dialect_ok"]) | set(okw))
                apply_fixes(plan, fixes)
                REPORT.setdefault("dialect", []).append({"ok": okw, "fixed": fixes})
                log(f"dialect: kept {okw} fixed {fixes}")
            if hard:
                plan = spell_fix(plan, "\n".join(f"{x['where']}: {x['word']} -> {x['fix']}" for x in hard))
    return plan


def spell_fix(plan, err):
    prompt = (f"Fix ONLY these spelling/tashkeel problems in the board below and return the full board "
              f"(same schema, same meaning):\n{err}\n\nBoard:\n{json.dumps({k: plan.get(k) for k in ('title', 'scenes', 'description', 'tags')}, ensure_ascii=False)}")
    b = gemini([{"text": prompt}], TEXT_PREFS, 0.2, validate_board, tag="spelling")
    before = plan["scenes"]
    plan.update({k: b[k] for k in ("title", "scenes") if k in b})
    for i, sc in enumerate(plan["scenes"]):
        sfx = sc.get("sfx") if sc.get("sfx") in SFX[1:] else (before[i].get("sfx") if i < len(before) else None)
        for k in list(sc):
            if k not in ("speaker", "say", "tts", "img", "motion"):
                del sc[k]
        sc["sfx"] = sfx if sfx in SFX else "none"
    if plan.get("series"):
        plan["title"] = series_title(plan["title"], plan["series"], plan["episode"])
    return plan


def hashtag_of(name):
    """A series name as one hashtag: spaces become underscores and punctuation such as «؟» is dropped."""
    return re.sub(r"[^\w]", "", name.replace(" ", "_"))


# ------------------------------------------------------------------ critique (before publishing)
CRITIQUE = """You are the strict quality checker of an Arabic YouTube Shorts story channel (stories, not comedy). Watch this
finished Short completely (pictures, captions and sound). Its scenes in order, one picture per line:
{lines}

Score each item from 1 to 10 and list real faults. Return ONLY JSON:
{{"first_frame":<would the first frame make a teenager stop scrolling>,
"hook":<is the set-up of the story or situation clear in the first 2 seconds>,
"captions":<are the captions in sync with the voice and easy to read>,
"pictures":<do the pictures match their lines>,
"gripping":<does it hold Arab viewers with curiosity and suspense to a real surprise at the end>,
"loop":<does the end lead back into the start>,
"overall":<overall>,
"bad_scenes":[{{"scene":<scene number>,"problem":"garbled_text|broken_body|wrong_character|does_not_match|other","note":"<short>"}}],
"notes":"<one line: the single biggest improvement for the next video>"}}
Put a scene in bad_scenes only for a real visible fault of its picture: letters, words or writing drawn in the
picture, a broken, missing or extra body part, a character who looks like someone else, or a picture that shows
something different from its line."""

CRITIQUE_KEYS = ("first_frame", "hook", "captions", "pictures", "gripping", "loop", "overall")


def validate_critique(d):
    if not isinstance(d, dict):
        raise ValueError("critique is not an object")
    for k in CRITIQUE_KEYS:
        v = d.get(k)
        if not isinstance(v, (int, float)) or not 1 <= v <= 10:
            raise ValueError(f"critique {k} = {v!r}")
    if not isinstance(d.get("bad_scenes", []), list):
        raise ValueError("bad_scenes is not a list")


def critique(video, plan_file, out_file):
    """Gemini watches the finished Short (sent inline: the video is far under the 20 MB inline limit) and
    scores it; the result goes to out_file."""
    plan = json.load(open(plan_file, encoding="utf-8"))
    lines = "\n".join(f"{i + 1}. {sc.get('speaker')}: {sc.get('say')}" for i, sc in enumerate(plan["scenes"]))
    data = base64.b64encode(open(video, "rb").read()).decode()
    parts = [{"inline_data": {"mime_type": "video/mp4", "data": data}}, {"text": CRITIQUE.format(lines=lines)}]
    res = gemini(parts, VIDEO_PREFS, 0.2, validate_critique, tag="critique")
    res["model"] = next((m.split(":", 1)[1] for m in reversed(REPORT["models"]) if m.startswith("critique:")), None)
    json.dump(res, open(out_file, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    log(f"critique: overall {res['overall']} | hook {res['hook']} | pictures {res['pictures']} | "
        f"bad scenes {[b.get('scene') for b in res.get('bad_scenes', [])]}")
    return res


# ------------------------------------------------------------------ main
def pick_idea(ev, cat, episode, rounds=3, note=None):
    """The best-scored new idea that repeats nothing the channel ever made. Repeats are rejected and the writer
    invents again (told what was rejected), up to `rounds` times. note: this episode's story-library seed note."""
    rejected, idea_list = [], []
    for _ in range(rounds):
        idea_list = sorted(ideas.invent(ev, text_generate, 3, category=cat, episode=episode, avoid=rejected,
                                        note=note),
                           key=lambda x: -float(x.get("score", 0) or 0))
        try:
            rep = ideas.repeats(idea_list, text_generate)
        except Exception as e:  # noqa: BLE001
            REPORT["errors"].append(f"repeat check: {str(e)[:200]}")
            rep = {}
        for i, it in enumerate(idea_list):
            if i in rep:
                rejected.append({"title": it["title"], "premise": it.get("premise", ""), "repeat_of": rep[i]})
                log(f"rejected ({rep[i]}): {it['title']}")
            else:
                return it, idea_list, rejected
    REPORT["errors"].append("every candidate looked like an earlier idea: the best-scored one was used")
    return idea_list[0], idea_list, rejected


def main():
    out = sys.argv[1] if len(sys.argv) > 1 else os.path.join(short.RUN, "plan_brain.json")
    t0 = time.time()
    track = ideas.day_track()
    series = track if track in ideas.SERIES else None
    story = bool(series and ideas.SERIES[series].get("story"))
    if series:
        cat = series
        episode = ideas.next_episode(series)
        hook = "story" if story else (ideas.SERIES[series].get("hook") or ideas.hook_type())
        seeds = list(dict.fromkeys(ideas.SERIES[series]["seeds"]
                                   + ([] if story else ["روبلوكس", "فورت نايت", "ببجي", "تحديث"])))
    else:
        cat = ideas.SKIN_CAT if track == ideas.SKIN_TRACK else (os.environ.get("CATEGORY") or ideas.day_category())
        episode = None
        hook = ideas.hook_type()
        seeds = None
    hook_name, hook_rule = ideas.HOOKS[hook] if hook in ideas.HOOKS else ("الحكاية", "the narrator's story hook")
    log(f"track: {track}" + (f" episode {episode}" if series else f" | angle {cat}") + f" | hook: {hook}")
    REPORT.update({"track": track, "series": series, "episode": episode, "category": cat, "hook": hook,
                   "track_choice": dict(ideas.TRACK_WHY)})
    log(f"track choice: {ideas.TRACK_WHY.get('why')}")
    ev = ideas.collect(seeds=seeds) if series else ideas.collect(category=cat)
    ideas.write_json(ideas.EVIDENCE_FILE, ev)
    pool = ev.get("outlier_shorts", []) + ev.get("fresh_shorts", []) + ev["hot_shorts"]   # what wins right now
    seen, picks = set(), []
    for s in sorted(pool, key=lambda x: (-(x.get("outlier") or 0), -(x["per_day"] or 0))):
        if s["id"] not in seen:
            seen.add(s["id"])
            picks.append(s)
    analyses = []
    for s in picks[:WATCH_N]:
        try:
            analyses.append(watch(s))
            log(f"watched {s['views']:,} views: {s['title'][:60]}")
        except Exception as e:  # noqa: BLE001
            REPORT["errors"].append(f"watch {s['id']}: {str(e)[:200]}")
    REPORT["watched"] = analyses
    seed = ideas.library_seed(series) if story else None      # story libraries: one never-used tale + way
    if seed:
        REPORT["seed"] = seed["key"]
        log(f"library seed: {seed['key']} | {seed.get('title') or '-'}")
    idea, idea_list, rejected = pick_idea(ev, cat, episode, note=seed["note"] if seed else None)
    REPORT["ideas"] = idea_list
    REPORT["rejected"] = rejected
    log(f"idea [{idea['category']}] {idea.get('trend')} | {idea['title']}")
    watch_txt = json.dumps(model_videos() + [{k: a.get(k) for k in ("title", "views", "hook", "pacing", "emotion",
                                                                     "why_it_works", "ending")} for a in analyses],
                           ensure_ascii=False) or "[]"
    ALLOWED[:] = SPEAKERS
    who = "، ".join(SPEAKERS)
    cast = None
    if story:
        title_rule = (f"The title is the story's own hook WITHOUT the series name (the channel adds «{series} "
                      f"{episode}:» in front), max 45 characters.")
        title_check = (f"9. The title will be shown as «{series} {episode}: …»: keep the board title WITHOUT the "
                       f"series name, max 45 characters, a curiosity hook that does not give away the twist.")
        focus = (f"This is episode {episode} of the series «{series}»: {ideas.SERIES[series]['premise']} The story is "
                 f"THIS episode's NEW story from the idea.")
        if seed:
            focus = (f"This is episode {episode} of the series «{series}»: {ideas.SERIES[series]['premise']} The story "
                     f"tells THIS episode's library tale, as given here:\n{seed['note']}\n")
        s1 = gemini([{"text": STORY_STAGE1.format(format=ideas.STORY_FORMAT, idea=json.dumps(idea, ensure_ascii=False),
                                                  watch=watch_txt, focus=focus, title_rule=title_rule)}],
                    TEXT_PREFS, 0.9, validate_story_stage1, tag="stage1")
        cast = s1["cast"]
        ALLOWED[:] = [NARRATOR] + [c["name"] for c in cast]
        who = "، ".join(ALLOWED)
        cast_lines = "\n".join(f"{{{'ABC'[i]}}} = {c['name']}: {c['look']}" for i, c in enumerate(cast))
        log("cast: " + "، ".join(f"{c['name']} ({c['voice']})" for c in cast))
        winner_tags, search_phrases = search_words(ev, idea)
        REPORT.update({"winner_tags": winner_tags, "search_phrases": search_phrases, "cast": cast})
        board = gemini([{"text": STORY_STAGE2.format(format=ideas.STORY_FORMAT, cast_lines=cast_lines, speakers=who,
                                                     script=json.dumps(s1, ensure_ascii=False),
                                                     place=idea.get("trend") or "the story's place",
                                                     series_tag=hashtag_of(series), title=s1["title"],
                                                     winner_tags=winner_tags, search_phrases=search_phrases)}],
                       TEXT_PREFS, 0.6, validate_board, tag="stage2")
        if len(board["scenes"]) != len(s1["lines"]):
            log(f"stage 2 made {len(board['scenes'])} scenes for {len(s1['lines'])} lines")
        source = (f"11. This Short tells a tale from the channel's story library: keep its events and its way of "
                  f"telling, and anything violent or not for families becomes something kind:\n{seed['note']}\n"
                  if seed else "")
        rev = gemini([{"text": STORY_REVIEW.format(board=json.dumps(board, ensure_ascii=False), speakers=who,
                                                   title_check=title_check, source=source)}], TEXT_PREFS,
                     0.3, validate_review, tag="review")
    else:
        if series:
            sr = ideas.SERIES[series]
            cast_rule = "this series' main cast is " + "، ".join(sr["cast"]) + "; the others only if the situation needs them"
            focus = (f"This is episode {episode} of the series «{series}»: {sr['premise']} The situation is THIS "
                     f"episode's NEW everyday family situation from the idea; a game is named only if the situation needs it.")
            title_rule = (f"The title is the episode's own hook WITHOUT the series name (the channel adds «{series} "
                          f"{episode}:» in front), max 45 characters.")
            title_check = (f"9. The title will be shown as «{series} {episode}: …»: keep the board title WITHOUT the "
                           f"series name, max 45 characters, a curiosity hook that does not give away the turn.")
            hashtag_rule = f", including #{hashtag_of(series)}"
        else:
            cast_rule = "mostly سلطان and نوف; the others only for one or two lines if the situation needs them"
            focus = "The situation is about the trend named in the idea (say the game's name at least once)."
            title_rule = ""
            title_check = ""
            hashtag_rule = " with the game name"
        s1 = gemini([{"text": STAGE1.format(format=ideas.FORMAT, idea=json.dumps(idea, ensure_ascii=False),
                                            watch=watch_txt, speakers=who, hook_name=hook_name,
                                            hook_rule=hook_rule, cast_rule=cast_rule, focus=focus,
                                            title_rule=title_rule)}], TEXT_PREFS, 0.9,
                    validate_stage1, tag="stage1")
        ch = short.PLAN["chars"]
        winner_tags, search_phrases = search_words(ev, idea)
        REPORT.update({"winner_tags": winner_tags, "search_phrases": search_phrases})
        board = gemini([{"text": STAGE2.format(format=ideas.FORMAT, S=ch["S"], N=ch["N"], M=ch["M"], D=ch["D"], B=ch["B"],
                                               speakers=who, script=json.dumps(s1, ensure_ascii=False),
                                               title=s1["title"], hashtag_rule=hashtag_rule,
                                               winner_tags=winner_tags, search_phrases=search_phrases)}],
                       TEXT_PREFS, 0.6, validate_board, tag="stage2")
        if len(board["scenes"]) != len(s1["lines"]):
            log(f"stage 2 made {len(board['scenes'])} scenes for {len(s1['lines'])} lines")
        rev = gemini([{"text": REVIEW.format(board=json.dumps(board, ensure_ascii=False), speakers=who,
                                             hook_name=hook_name, hook_rule=hook_rule,
                                             title_check=title_check)}], TEXT_PREFS,
                     0.3, validate_review, tag="review")
    REPORT["review_changes"] = rev.get("approved_changes", [])

    def ask(prompt, validate):
        return gemini([{"text": prompt}], TEXT_PREFS, 0.3, validate, tag="guard", timeout=120)
    board = guard.check(rev["board"], ask, log, REPORT)
    plan = proof_loop(to_plan(board, idea, hook, series, episode, cast))
    plan = guard.clean_tags(plan, ask, log, REPORT)
    plan["seed"] = seed["key"] if seed else None   # saved with the episode (meta.json, data/history.jsonl)
    plan["outfit"] = None if story else (SCHOOL_OUTFIT if (series or cat) == "أيام المدرسة"
                                         else calendar_sa.outfit(ideas.today_sa()))
    if plan["outfit"]:
        log(f"outfit: {plan['outfit']}")
    for sc in plan["scenes"]:                    # tashkeel belongs to the voice text, captions stay clean
        sc["say"] = re.sub(r"\s+", " ", short._DIAC.sub("", sc["say"])).strip()
    json.dump(plan, open(out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    ideas.mark_used(dict(idea, title=plan["title"]))
    REPORT.update({"stage1": s1, "plan_file": out, "seconds": round(time.time() - t0)})
    json.dump(REPORT, open(os.path.splitext(out)[0] + "_report.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    log(f"plan ready: {plan['title']} ({len(plan['scenes'])} scenes, {sum(len(s['say'].split()) for s in plan['scenes'])} words, "
        f"sfx {sum(1 for s in plan['scenes'] if s.get('sfx') not in (None, 'none'))})")


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "critique":
        critique(*sys.argv[2:5])
    else:
        main()
