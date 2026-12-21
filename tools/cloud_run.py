#!/usr/bin/env python3
"""Main engine since 2026-12-17: one whole Short on a plain GitHub runner, with no GPU and no queue.

The pictures come from the free image services (ModelScope with the channel's own Z-Image-Turbo model, then
Cloudflare Workers AI when ModelScope's daily credit is used up); the voice is Gemini; Whisper, the captions
and the final video run on the runner's CPU. Started by .github/workflows/cloud-short.yml; everything lands in
CLOUD_OUT (start.json first, done.json and result.json last, whether the run worked or not), which the workflow
uploads as an artifact that tools/collect.py turns into the day's video.

Environment: GEMINI_API_KEY / GEMINI_API_KEY_2 / GEMINI_API_KEY_3, MODELSCOPE_TOKEN, CF_API_TOKEN, CF_ACCOUNT_ID,
TRACK (optional), CLOUD_OUT, RUNNER_TEMP.
"""
import json
import os
import subprocess
import sys
import time
from datetime import datetime, timezone

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "tools"))
OUT = os.environ.get("CLOUD_OUT", os.path.join(ROOT, "dist", "cloud_out"))
TMP = os.path.join(os.environ.get("RUNNER_TEMP", "/tmp"), "ranked")


def now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def last_error(path):
    try:
        lines = open(path, encoding="utf-8", errors="replace").read().splitlines()
    except OSError:
        return ""
    for ln in reversed(lines):
        if "no_images:" in ln:
            return ln[ln.index("no_images:"):][:400]
    tail = [ln for ln in lines if ln.strip()][-6:]
    return " | ".join(tail)[-400:]


def main():
    os.makedirs(OUT, exist_ok=True)
    os.makedirs(TMP, exist_ok=True)
    json.dump({"started_at": now(), "engine": "cloud"}, open(os.path.join(OUT, "start.json"), "w"))
    keys = [os.environ.get(n, "").strip() for n in ("GEMINI_API_KEY", "GEMINI_API_KEY_2", "GEMINI_API_KEY_3", "GEMINI_API_KEY_4")]
    keys = [k for k in keys if k]
    t0, ok, state, error = time.time(), False, "error", ""
    log_path = os.path.join(OUT, "job.log")
    try:
        if not keys:
            raise SystemExit("GEMINI_API_KEY is missing")
        import build_notebook
        mem = os.path.join(TMP, "ideas_all.json")
        json.dump(build_notebook.past_ideas(), open(mem, "w", encoding="utf-8"), ensure_ascii=False)
        env = dict(os.environ, GEMINI_API_KEY=keys[0], GEMINI_API_KEYS=",".join(keys), WORK_DIR=TMP, OUT_DIR=OUT,
                   NODE_DIR=os.path.join(TMP, "node"), IMAGE_ENGINE="api", IDEAS_ALL=mem, PYTHONUNBUFFERED="1")
        with open(log_path, "w", encoding="utf-8") as lg:
            p = subprocess.Popen([sys.executable, "run_daily.py"], cwd=os.path.join(ROOT, "pipeline"), env=env,
                                 stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
            for line in p.stdout:
                print(line, end="", flush=True)
                lg.write(line)
            code = p.wait()
        ok = code == 0 and all(os.path.exists(os.path.join(OUT, f)) for f in ("short.mp4", "meta.json"))
        if ok:
            state = "done"
        else:
            error = last_error(log_path)
            state = "no_images" if error.startswith("no_images:") else "failed"
    except BaseException as e:  # noqa: BLE001
        error = str(e)[:400]
    finally:
        minutes = round((time.time() - t0) / 60, 1)
        json.dump({"ok": ok, "engine": "cloud", "minutes": minutes, "finished_at": now()},
                  open(os.path.join(OUT, "done.json"), "w"))
        line = json.dumps({"state": state, "minutes": minutes, "error": error}, ensure_ascii=False)
        open(os.path.join(OUT, "result.json"), "w", encoding="utf-8").write(line)
        print(line, flush=True)
    if not ok:      # the failure stays in result.json and this run's log; the job itself ends green so GitHub
        print(f"::warning::video not made: {state} {str(error)[:300]}", flush=True)   # sends the owner no e-mail


if __name__ == "__main__":
    main()
