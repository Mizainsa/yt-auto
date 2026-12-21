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
# Agent 10, the quality gate (owner, 2026-12-20: «لا فيديوهات هزيلة»): a Short below these scores, or with too many
# pictures the character inspector could not fix, is not published; the slot is tried again with a new idea
# (tools/collect.py RETRY_MIN).
GATE_MIN = {"overall": float(os.environ.get("GATE_OVERALL", "7")), "hook": float(os.environ.get("GATE_HOOK", "7")),
            "pictures": float(os.environ.get("GATE_PICTURES", "7"))}
GATE_BAD_PICTURES = int(os.environ.get("GATE_BAD_PICTURES", "3"))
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
    rendered = os.path.join(RUN, "plan.json")   # the plan the video was built from (a story's portraits are in it)
    plan_file = rendered if os.path.exists(rendered) else PLAN
    if run([sys.executable, "brain.py", "critique", video, plan_file, out], env, CRITIQUE_LIMIT) != 0 \
            or not os.path.exists(out):
        log(f"critique ({tag}) gave no answer: the Short goes out as it is")
        return None
    return json.load(open(out, encoding="utf-8"))


def contact_sheet(video, dur, path, n=12):
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", video, "-vf",
                    f"fps={n / dur:.5f},scale=240:-2,tile=6x2:padding=4", "-frames:v", "1", "-q:v", "4", path],
                   check=True)


def quality_gate(review):
    """Logs how the finished Short scored (agent 10). Since 2026-12-21 it never stops a Short (owner: «لا تشدد عشان ما
    يفشل المشروع»): every finished Short is published; the critic's redraws still improve it before this."""
    bad = []
    try:
        insp = json.load(open(os.path.join(RUN, "images.json"), encoding="utf-8")).get("inspector") or {}
    except (OSError, ValueError):
        insp = {}
    failed = sorted(int(k) + 1 for k, v in insp.items() if v and v.get("passed") is False)
    if len(failed) >= GATE_BAD_PICTURES:
        bad.append(f"{len(failed)} pictures with a wrong character face (scenes {failed})")
    for k, low in GATE_MIN.items():
        v = (review or {}).get(k)
        if isinstance(v, (int, float)) and v < low:
            bad.append(f"{k} {v} < {low:g}")
    log(f"quality gate: inspector failed scenes {failed or 'none'} | review "
        + " ".join(f"{k}={(review or {}).get(k, '-')}" for k in ("hook", "pictures", "gripping", "overall")))
    if bad:
        log("quality gate: weak spots, published anyway: " + "; ".join(bad))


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
        if os.path.exists(os.path.join(RUN, "judged_out.json")):    # the judge stopped it: another track this time
            env["TRACK_SHIFT"] = "1"
            log("brain: the script judge stopped the idea; the second attempt takes the next track")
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
                for f in [f"img_{i:02d}.png", f"clip_{i:02d}.mkv"] + [f"lips/s{i:02d}_lip{k}.png" for k in range(5)]:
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
            log(f"critique: {len(bad)} broken pictures is too many to redraw")
    if os.environ.get("GATE", "1") != "0":
        try:
            quality_gate(review)
        except SystemExit:
            contact_sheet(video, dur, os.path.join(OUT, "blocked_sheet.jpg"))   # small: what the gate stopped
            raise
    shutil.copy(video, os.path.join(OUT, "short.mp4"))
    contact_sheet(video, dur, os.path.join(OUT, "sheet.jpg"))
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
            "align_fallback": sum(1 for h in heard if not h.get("exact")) if heard else None,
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
