#!/usr/bin/env python3
"""One full day of the channel on Kaggle: idea -> plan -> voice + pictures -> video, then the upload package.

Output in /kaggle/working (what the scheduled Kaggle run keeps):
  short.mp4    the finished Short
  meta.json    title, description, tags, category, duration, sha256 (read by the uploader)
  sheet.jpg    12 frames of the video for a quick visual check
  report.json  what the brain did (watched Shorts, ideas, review changes, dialect decisions)
Working files stay in /kaggle/tmp so the saved output holds only those four files.

Before the package is written, Gemini watches the finished Short (brain.py critique). Pictures it names as
broken (text drawn in them, broken bodies, a wrong character, a picture that shows something else) are redrawn
once with new seeds and the video is built again; the scores go into meta.json ("review"). The check never stops
a video: if Gemini cannot answer, the Short goes out as it is.
"""
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
from datetime import datetime, timezone

APP = os.path.dirname(os.path.abspath(__file__))
TMP = os.environ.get("WORK_DIR", "/kaggle/tmp")
OUT = os.environ.get("OUT_DIR", "/kaggle/working")
RUN = os.path.join(TMP, "run")
PLAN = os.path.join(TMP, "plan.json")
REPORT = os.path.join(TMP, "plan_report.json")


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def run(args, env, timeout=None):
    """Run a step and stream its output into the notebook log; a step longer than timeout seconds is stopped."""
    import threading
    p = subprocess.Popen(args, cwd=APP, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                         bufsize=1)
    timer = threading.Timer(timeout, p.kill) if timeout else None
    if timer:
        timer.start()
    for line in p.stdout:
        print(line, end="", flush=True)
    code = p.wait()
    if timer:
        timer.cancel()
    return code


def probe(path):
    r = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration:stream=codec_type",
                        "-of", "json", path], capture_output=True, text=True, check=True)
    js = json.loads(r.stdout)
    return float(js["format"]["duration"]), sorted({s["codec_type"] for s in js.get("streams", [])})


REDRAW = {"garbled_text", "broken_body", "wrong_character", "does_not_match"}
REDRAW_MAX = 4          # more broken pictures than this means the plan, not the drawing, is wrong: keep the video
CRITIQUE_LIMIT = 300    # seconds: when Gemini is busy or out of free quota the Short goes out unchecked
NO_TEXT = "no text, no letters, no writing anywhere in the picture, correct anatomy, every body part complete"


def gate(video):
    dur, streams = probe(video)
    size = os.path.getsize(video)
    if not (15 <= dur <= 175) or streams != ["audio", "video"] or size < 500_000:
        raise SystemExit(f"quality gate failed: {dur:.1f}s, streams {streams}, {size} bytes")
    return dur, size


def critique(video, env, tag):
    out = os.path.join(TMP, f"critique_{tag}.json")
    if os.path.exists(out):
        os.remove(out)
    if run([sys.executable, "brain.py", "critique", video, PLAN, out], env, CRITIQUE_LIMIT) != 0 \
            or not os.path.exists(out):
        log(f"critique ({tag}) gave no answer: the Short goes out as it is")
        return None
    return json.load(open(out, encoding="utf-8"))


def redraw_list(review, n):
    bad = set()
    for b in (review or {}).get("bad_scenes") or []:
        try:
            i = int(b.get("scene")) - 1
        except (TypeError, ValueError):
            continue
        if b.get("problem") in REDRAW and 0 <= i < n:
            bad.add(i)
    return sorted(bad)


def main():
    t0 = time.time()
    env = dict(os.environ, RUN_DIR=RUN, STATE_DIR=os.path.join(TMP, "state"), PYTHONUNBUFFERED="1")
    env.setdefault("VOICE_CHOICE", "gemini")
    if not env.get("GEMINI_API_KEY"):
        raise SystemExit("GEMINI_API_KEY is missing (Kaggle secret not attached)")
    shutil.rmtree(RUN, ignore_errors=True)
    for f in ("short.mp4", "meta.json", "sheet.jpg", "report.json"):
        if os.path.exists(os.path.join(OUT, f)):
            os.remove(os.path.join(OUT, f))
    for attempt in (1, 2):                      # Gemini can be busy for a minute: one more full try
        if run([sys.executable, "brain.py", PLAN], env) == 0:
            break
        log(f"brain failed (attempt {attempt})")
        if attempt == 2:
            raise SystemExit("brain failed twice")
        time.sleep(60)
    if run([sys.executable, "short.py", "all", PLAN], env) != 0:
        raise SystemExit("video build failed")

    video = os.path.join(RUN, "short.mp4")
    dur, size = gate(video)
    review, first = None, None
    if os.environ.get("CRITIQUE", "1") != "0":
        review = first = critique(video, env, "1")
        n_scenes = len(json.load(open(PLAN, encoding="utf-8"))["scenes"])
        bad = redraw_list(review, n_scenes)
        if not bad and os.environ.get("REDRAW_TEST"):      # test switch: force the redraw path on these scenes
            bad = sorted({int(x) - 1 for x in os.environ["REDRAW_TEST"].split(",") if x.strip().isdigit()
                          and 1 <= int(x) <= n_scenes})
        if bad and len(bad) <= REDRAW_MAX:
            log(f"critique: redrawing scenes {[i + 1 for i in bad]} and building the video again")
            for i in bad:
                for f in (f"img_{i:02d}.png", f"clip_{i:02d}.mkv"):
                    if os.path.exists(os.path.join(RUN, f)):
                        os.remove(os.path.join(RUN, f))
            os.remove(video)
            renv = dict(env, SEED_SHIFT="777", EXTRA_PROMPT=NO_TEXT)
            if run([sys.executable, "short.py", "build", PLAN], renv) != 0:
                raise SystemExit("video rebuild after the critique failed")
            dur, size = gate(video)
            review = critique(video, env, "2") or first
            if review is not first:
                review["redrawn"] = [i + 1 for i in bad]
                review["before"] = {k: first.get(k) for k in ("overall", "pictures", "bad_scenes")}
        elif bad:
            log(f"critique: {len(bad)} broken pictures is too many to redraw; the Short goes out as it is")
    shutil.copy(video, os.path.join(OUT, "short.mp4"))
    n = 12
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", video, "-vf",
                    f"fps={n / dur:.5f},scale=240:-2,tile=6x2:padding=4", "-frames:v", "1", "-q:v", "4",
                    os.path.join(OUT, "sheet.jpg")], check=True)
    plan = json.load(open(PLAN, encoding="utf-8"))
    words = os.path.join(RUN, "words.json")
    heard = json.load(open(words, encoding="utf-8")) if os.path.exists(words) else []
    meta = {"title": plan["title"], "description": plan.get("description", ""), "tags": plan.get("tags", []),
            "category": plan.get("category"), "hook": plan.get("hook"), "series": plan.get("series"),
            "episode": plan.get("episode"), "subject": (plan.get("idea") or {}).get("subject"),
            "trend": (plan.get("idea") or {}).get("trend"), "game": (plan.get("idea") or {}).get("game"),
            "premise": (plan.get("idea") or {}).get("premise"), "twist": (plan.get("idea") or {}).get("twist"),
            "punchline": (plan.get("idea") or {}).get("punchline"),
            "speakers": sorted({sc.get("speaker") for sc in plan["scenes"] if sc.get("speaker")}),
            "duration": round(dur, 2), "bytes": size,
            "sha256": hashlib.sha256(open(video, "rb").read()).hexdigest(),
            "made_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "made_for_kids": False, "altered_or_synthetic": True, "language": "ar",
            "script": [sc["say"] for sc in plan["scenes"]],
            "voice_check_cer": round(sum(h["cer"] for h in heard) / len(heard), 3) if heard else None,
            "seed": plan.get("seed"),
            "dialect_ok": plan.get("dialect_ok", []),
            "review": review}
    json.dump(meta, open(os.path.join(OUT, "meta.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    if os.path.exists(REPORT):
        shutil.copy(REPORT, os.path.join(OUT, "report.json"))
    log(f"READY {meta['title']} | {meta['category']} | {dur:.1f}s | {size / 1e6:.2f} MB | "
        f"review {(review or {}).get('overall', '-')}/10 | {(time.time() - t0) / 60:.0f} min")


if __name__ == "__main__":
    main()
