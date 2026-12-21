#!/usr/bin/env python3
"""Second engine: one Short on a free Google Colab T4, used when Kaggle's queue is stuck.

  python tools/colab_run.py run     provision a T4, upload the job (tools/build_notebook.colab_job) with the Gemini
                                    keys, run it while staying connected (about 45 minutes), fetch its files into
                                    COLAB_OUT (default dist/colab_out) and release the machine
Prints ONE line of JSON: {"state": "done" | "busy" | "no_gpu" | "error", ...}.
Started by .github/workflows/colab-short.yml when Kaggle's queue is stuck; the files go up as an artifact that
tools/collect.py turns into the day's video.

Environment: GOOGLE_APPLICATION_CREDENTIALS (an authorized_user file for the channel's Google account, made once
with the Colab CLI sign-in), GEMINI_API_KEY / GEMINI_API_KEY_2 / GEMINI_API_KEY_3 (start), TRACK (optional).
Uses the official Colab CLI (pip install google-colab-cli==0.8.1); the job needs no credentials on the machine.
"""
import json
import os
import subprocess
import sys
import tempfile
import time
from datetime import datetime, timezone

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "tools"))
NAME = "ranked"
OUT = os.environ.get("COLAB_OUT", os.path.join(ROOT, "dist", "colab_out"))
FILES = ["done.json", "start.json", "meta.json", "short.mp4", "sheet.jpg", "report.json", "job.log"]


def emit(**kw):
    """Print the one-line result, and keep it in COLAB_OUT/result.json so the artifact always says what happened."""
    line = json.dumps(kw, ensure_ascii=False)
    print(line, flush=True)
    try:
        os.makedirs(OUT, exist_ok=True)
        open(os.path.join(OUT, "result.json"), "w", encoding="utf-8").write(line)
    except OSError:
        pass


def colab(*args, timeout=600):
    try:
        r = subprocess.run(["colab", "--auth", "adc", *args], capture_output=True, text=True, timeout=timeout)
    except subprocess.TimeoutExpired:
        return 124, f"colab {args[0]} timed out after {timeout}s"
    return r.returncode, (r.stdout + r.stderr).strip()


def gpu_assignments():
    """The account's Colab GPU machines that are assigned right now (from Colab itself, no local state)."""
    from colab_cli.auth import AuthProvider
    from colab_cli.common import state
    state.auth_provider = AuthProvider.ADC
    return [a for a in state.client.list_assignments() if a.variant.name == "GPU"]


def keys():
    vals = [os.environ.get(n, "").strip() for n in ("GEMINI_API_KEY", "GEMINI_API_KEY_2", "GEMINI_API_KEY_3")]
    vals += [k.strip() for k in os.environ.get("GEMINI_API_KEYS", "").split(",")]
    return list(dict.fromkeys(k for k in vals if k))


def new_machine(tries=3):
    """A free T4; Colab sometimes has none for a moment, so it asks up to `tries` times, a minute apart."""
    out = ""
    for k in range(tries):
        code, out = colab("new", "-s", NAME, "--gpu", "T4", timeout=900)
        if code == 0 and "READY" in out:
            return True, out
        time.sleep(60)
    return False, out


def run():
    """The whole Short on a free Colab T4 while this computer stays connected: a free Colab machine is taken back
    after about ten minutes when no client is connected (tested 2026-12-16: detached jobs died at 10-15 minutes, a
    connected one lived on). The job's log streams here into COLAB_OUT/job.log; then the files are fetched and the
    machine is released."""
    if not keys():
        return emit(state="error", error="no Gemini key in the environment")
    try:
        if gpu_assignments():
            return emit(state="busy", note="a Colab GPU machine is already working")
    except Exception as e:  # noqa: BLE001
        return emit(state="error", error=f"Colab sign-in failed: {str(e)[:300]}")
    ok, out = new_machine()
    if not ok:
        return emit(state="no_gpu", error=out[-500:])
    import build_notebook
    tag = datetime.now(timezone.utc).strftime("%Y%m%dT%H%MZ")
    started = datetime.now(timezone.utc).isoformat(timespec="seconds")
    os.makedirs(OUT, exist_ok=True)
    for f in FILES:
        if os.path.exists(os.path.join(OUT, f)):
            os.remove(os.path.join(OUT, f))
    json.dump({"tag": tag, "started_at": started, "engine": "colab"}, open(os.path.join(OUT, "start.json"), "w"))
    work = tempfile.mkdtemp()
    job = os.path.join(work, "job.py")
    open(job, "w", encoding="utf-8").write(build_notebook.colab_job(os.environ.get("TRACK", "").strip()))
    cfg = os.path.join(work, "job_cfg.json")
    fd = os.open(cfg, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w") as f:
        json.dump({"keys": keys(), "tag": tag, "track": os.environ.get("TRACK", "").strip()}, f)
    try:
        for local, remote in ((job, "content/job.py"), (cfg, "content/job_cfg.json")):
            code, out = colab("upload", "-s", NAME, local, remote, timeout=300)
            if code != 0:
                colab("stop", "-s", NAME, timeout=120)
                return emit(state="error", error=f"upload: {out[-300:]}")
    finally:
        os.remove(cfg)
    launch = os.path.join(work, "launch.py")
    open(launch, "w").write(
        "import os, subprocess, sys\n"
        "os.makedirs('/content/out', exist_ok=True)\n"
        "p = subprocess.Popen([sys.executable, '/content/job.py'], stdout=subprocess.PIPE,\n"
        "                     stderr=subprocess.STDOUT, text=True, bufsize=1)\n"
        "with open('/content/out/job.log', 'w') as log:\n"
        "    for line in p.stdout:\n"
        "        log.write(line); log.flush(); print(line, end='', flush=True)\n"
        "print('JOB_EXIT', p.wait(), flush=True)\n")
    log = open(os.path.join(OUT, "job.log"), "w", encoding="utf-8")
    proc = subprocess.Popen(["colab", "--auth", "adc", "exec", "-s", NAME, "--timeout", "0", "-f", launch],
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
    deadline, finished = time.time() + 110 * 60, False
    for line in proc.stdout:
        log.write(line)
        log.flush()
        if line.startswith("JOB_EXIT"):
            finished = True
        if time.time() > deadline:
            proc.kill()
            break
    proc.wait()
    log.close()
    got = ["start.json", "job.log"] + [f for f in ("done.json", "meta.json", "short.mp4", "sheet.jpg", "report.json")
                                       if fetch(f)]
    colab("stop", "-s", NAME, timeout=180)
    done = json.load(open(os.path.join(OUT, "done.json"))) if "done.json" in got else {}
    emit(state="done", ok=bool(done.get("ok")) and "short.mp4" in got and "meta.json" in got,
         finished=finished, tag=tag, started_at=started, minutes=done.get("minutes"), files=got, out=OUT)


def fetch(name):
    os.makedirs(OUT, exist_ok=True)
    dst = os.path.join(OUT, name)
    if os.path.exists(dst):
        os.remove(dst)
    code, out = colab("download", "-s", NAME, f"content/out/{name}", dst, timeout=600)
    return dst if code == 0 and os.path.exists(dst) else None


if __name__ == "__main__":
    {"run": run}.get(sys.argv[1] if len(sys.argv) > 1 else "", lambda: emit(
        state="error", error="usage: colab_run.py run"))()
