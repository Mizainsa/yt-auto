#!/usr/bin/env python3
"""عشان كذا — writes one Short plan (plan.json) for short.py, end to end.

  1. ideas.py        evidence from YouTube in Saudi Arabia + category rotation (11 categories).
  2. /watch          the winning Shorts of that category are watched by Gemini (video understanding of the
                     YouTube URL, same engine idea as bradautomates/claude-video) -> hook, beats, pacing.
  3. Script          Zeyad Wael two-stage method: (a) titles + hook + full script, (b) scene table with the
                     spoken caption, the vowelled voice text, an image prompt and a camera move per scene.
  4. Storyboard      a strict editor pass approves or rewrites the board before anything is drawn
                     (the approval step of stickman-video-director), then the spelling gate of short.py.

    GEMINI_API_KEY=... RUN_DIR=... STATE_DIR=... python brain.py /path/plan.json
"""
import json
import os
import re
import sys
import time

import requests

import ideas
import short

GEMINI = "https://generativelanguage.googleapis.com/v1beta"
TEXT_PREFS = ["gemini-3-pro", "gemini-3-flash", "gemini-2.5-pro", "gemini-2.5-flash", "gemini-2.0-flash"]
VIDEO_PREFS = ["gemini-3-flash", "gemini-2.5-flash", "gemini-2.0-flash", "gemini-3-pro", "gemini-2.5-pro"]
WATCH_N = 3
REPORT = {"models": [], "errors": []}


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


# ------------------------------------------------------------------ Gemini
def _key():
    k = os.environ.get("GEMINI_API_KEY", "").strip()
    if not k:
        raise SystemExit("GEMINI_API_KEY is missing")
    return k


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
    avail = [m for m in models() if not any(x in m for x in ("tts", "image", "embedding", "live", "audio"))]
    out = []
    for p in prefs:
        cands = sorted([m for m in avail if m == p or m.startswith(p + "-")], key=lambda m: ("preview" in m, m))
        out += [m for m in cands if m not in out]
    return [m for m in out if m not in _DEAD]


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


def gemini(parts, prefs=TEXT_PREFS, temperature=0.8, validate=None, tag="text"):
    errors = []
    for model in ranked(prefs):
        for attempt in range(2):
            try:
                body = {"contents": [{"role": "user", "parts": parts}],
                        "generationConfig": {"temperature": temperature, "maxOutputTokens": 16000,
                                             "responseMimeType": "application/json"}}
                r = requests.post(f"{GEMINI}/models/{model}:generateContent", json=body,
                                  headers={"x-goog-api-key": _key()}, timeout=600)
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


def category_of(query):
    for cat, qs in ideas.CATEGORIES.items():
        if query in qs:
            return cat
    for cat, qs in ideas.CATEGORIES.items():   # autocomplete expansions start with their seed
        if any(query.startswith(q) for q in qs):
            return cat
    return None


# ------------------------------------------------------------------ script
STAGE1 = """{format}

You are writing ONE Short for this idea:
{idea}

What the winning Shorts in this category do (watched by a video model):
{watch}

STAGE 1 — Zeyad Wael method, part 1. Write:
- 3 candidate titles (Saudi colloquial, curiosity, max 60 characters, no lies), then pick the best.
- the hook: the first spoken line, max 12 words, must create a question in the viewer's head in under 2 seconds.
- the full voice-over script: 85-110 words (about 45-55 seconds) of natural Saudi colloquial Arabic (white Saudi dialect, not Fusha),
  following the format: hook -> Fahad vs Saad in the same situation -> the reason ("عشان كذا") -> question.
  Facts, numbers and studies must be real and well known; if not sure, use no fact at all.
  Correct Arabic spelling (hamzat, ة/ه, ى/ي) even in dialect words.
Return ONLY JSON: {{"titles":["","",""],"title":"","hook":"","script":""}}"""

STAGE2 = """{format}

Characters (always describe them exactly like this in image prompts, as placeholders):
{{F}} = Fahad: {F}
{{S}} = Saad: {S}

Approved script:
{script}

STAGE 2 — Zeyad Wael method, part 2: turn the script into a scene table of 10 to 12 scenes, 3-5 seconds each.
For every scene give:
- "say": the exact words spoken in this scene (consecutive parts of the script, together they are the whole script,
  6-12 words each), correctly spelled, used for on-screen captions.
- "tts": the same words for the voice engine: identical, but put tashkeel on every word that can be read two
  ways (e.g. تِصرف/تصرّف، ضِعف/ضَعف، غَدا، حَرَم، عِلم/عَلَم) and write dialect pronunciation (e.g. إن not أن).
- "img": an English prompt for ONE vertical cinematic still: who ({{F}}/{{S}} placeholders or other adults), action,
  facial expression, real Saudi location, lighting. No children as main characters, no text, letters or logos
  in the picture, money is always Saudi riyal banknotes (never dollars), keep the lower third of the frame calm.
- "motion": push in / pull out / pan left / pan right / tilt up.
Also give "description" (2 short Saudi colloquial lines + 5 Arabic hashtags) and "tags" (8 Arabic keywords).
Return ONLY JSON: {{"title":"{title}","scenes":[{{"say":"","tts":"","img":"","motion":""}}],"description":"","tags":[]}}"""

REVIEW = """You are the strict storyboard editor of a Saudi YouTube Shorts channel. Approve or fix this board
before any picture is drawn. Check every item and FIX what fails (do not just comment):
1. The first scene hooks in under 2 seconds and the last scene asks a question that invites comments.
2. Natural Saudi colloquial, no Fusha phrases, no awkward machine wording, correct spelling.
3. Every word that can be read two ways has tashkeel in "tts"; "say" and "tts" have the same words.
4. Image prompts: {{F}}/{{S}} placeholders kept, adults only, Saudi locations, riyals not dollars, no text.
5. Total spoken words 85-110; 10-12 scenes; facts are real.
6. Nothing that targets children, nothing political, religious content only with exact authentic sources.
Board:
{board}
Return ONLY JSON: {{"approved_changes":["<what you changed>"],"board":<the full corrected board, same schema>}}"""


def validate_stage1(d):
    if not isinstance(d, dict) or not str(d.get("script", "")).strip() or not str(d.get("title", "")).strip():
        raise ValueError("stage 1 needs title and script")


def validate_board(b):
    if not isinstance(b, dict) or not isinstance(b.get("scenes"), list):
        raise ValueError("board without scenes")
    if not 8 <= len(b["scenes"]) <= 14:
        raise ValueError(f"{len(b['scenes'])} scenes")
    for s in b["scenes"]:
        for k in ("say", "tts", "img", "motion"):
            if not str(s.get(k, "")).strip():
                raise ValueError(f"scene missing {k}")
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


def to_plan(board, idea):
    return {"title": board["title"], "category": idea.get("category"), "idea": idea,
            "description": board.get("description", ""), "tags": board.get("tags", []),
            "chars": short.PLAN["chars"], "style_prefix": short.STYLE_PREFIX, "style": short.STYLE,
            "scenes": [{"say": s["say"].strip(), "tts": s["tts"].strip(), "img": s["img"].strip(),
                        "motion": s["motion"].strip()} for s in board["scenes"]]}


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
    plan.update({k: b[k] for k in ("title", "scenes") if k in b})
    for sc in plan["scenes"]:
        for k in list(sc):
            if k not in ("say", "tts", "img", "motion"):
                del sc[k]
    return plan


# ------------------------------------------------------------------ main
def main():
    out = sys.argv[1] if len(sys.argv) > 1 else os.path.join(short.RUN, "plan_brain.json")
    t0 = time.time()
    ev = ideas.collect()
    ideas.write_json(ideas.EVIDENCE_FILE, ev)
    cat = os.environ.get("CATEGORY") or ideas.day_category()
    log(f"category of the day: {cat}")
    REPORT["category"] = cat
    pool = [s for s in ev["hot_shorts"] + ev["proven_shorts"] if category_of(s["query"]) == cat]
    seen, picks = set(), []
    for s in sorted(pool, key=lambda x: -(x["per_day"] or 0)):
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
    idea_list = ideas.invent(ev, 3, generate=text_generate, category=cat)
    idea = max(idea_list, key=lambda x: float(x.get("score", 0)))
    REPORT["ideas"] = idea_list
    log(f"idea [{idea['category']}] {idea['title']}")
    watch_txt = json.dumps([{k: a.get(k) for k in ("title", "views", "hook", "pacing", "emotion", "why_it_works", "ending")}
                            for a in analyses], ensure_ascii=False) or "[]"
    s1 = gemini([{"text": STAGE1.format(format=ideas.FORMAT, idea=json.dumps(idea, ensure_ascii=False),
                                        watch=watch_txt)}], TEXT_PREFS, 0.85,
                validate_stage1, tag="stage1")
    board = gemini([{"text": STAGE2.format(format=ideas.FORMAT, F=short.PLAN["chars"]["F"], S=short.PLAN["chars"]["S"],
                                           script=json.dumps(s1, ensure_ascii=False), title=s1["title"])}],
                   TEXT_PREFS, 0.6, validate_board, tag="stage2")
    rev = gemini([{"text": REVIEW.format(board=json.dumps(board, ensure_ascii=False))}], TEXT_PREFS, 0.3,
                 validate_review, tag="review")
    REPORT["review_changes"] = rev.get("approved_changes", [])
    plan = proof_loop(to_plan(rev["board"], idea))
    json.dump(plan, open(out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    ideas.mark_used(idea)
    REPORT.update({"stage1": s1, "plan_file": out, "seconds": round(time.time() - t0)})
    json.dump(REPORT, open(os.path.splitext(out)[0] + "_report.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    log(f"plan ready: {plan['title']} ({len(plan['scenes'])} scenes, {sum(len(s['say'].split()) for s in plan['scenes'])} words)")


if __name__ == "__main__":
    main()
