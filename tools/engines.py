"""The engines on GitHub's side, read and started by tools/collect.py and tools/kaggle_run.py:

  cloud  .github/workflows/cloud-short.yml — the main engine since 2026-12-17: the whole Short on a GitHub runner,
         pictures from the free image services (ModelScope, then Cloudflare), no GPU and no queue.
  colab  .github/workflows/colab-short.yml — a free Colab T4 that GitHub stays connected to while the Short is
         made; used when the image services have no credit left for the day.

Both upload their files as an artifact (start.json, done.json, result.json, meta.json, short.mp4, sheet.jpg,
report.json, job.log) named after the engine.

Environment: GH_TOKEN (the workflow's own token, with actions: write to start a workflow), GITHUB_REPOSITORY.
"""
import io
import json
import math
import os
import zipfile
from datetime import datetime, timezone

import requests

API = "https://api.github.com/repos/" + os.environ.get("GITHUB_REPOSITORY", "Mizainsa/yt-auto")
WORKFLOWS = {"cloud": "cloud-short.yml", "colab": "colab-short.yml"}
NAMES_AR = {"cloud": "GitHub", "colab": "Colab"}
MONTH_BUDGET = 2000              # free GitHub Actions minutes a month for a private repository
                                 # (a public repository has free, unlimited minutes on standard runners)
RESERVE = 300                    # a run is started only while this many minutes stay free after it
COST = {"cloud": 100,            # what one run costs at most, in GitHub minutes (with the Kaggle motion wait)
        "colab": 110}            # (the first real Colab run took 103 minutes)
WORKFLOW = WORKFLOWS["colab"]    # kept for older callers


def _h():
    return {"Authorization": f"Bearer {os.environ['GH_TOKEN']}", "Accept": "application/vnd.github+json"}


def available():
    return bool(os.environ.get("GH_TOKEN"))


def month_minutes():
    """Minutes the repository's workflow runs used this calendar month (each run rounded up, as GitHub bills)."""
    start = datetime.now(timezone.utc).strftime("%Y-%m-01")
    total, page = 0, 1
    while page <= 10:
        r = requests.get(f"{API}/actions/runs", params={"created": f">={start}", "per_page": 100, "page": page},
                         headers=_h(), timeout=30)
        r.raise_for_status()
        runs_ = r.json().get("workflow_runs", [])
        for x in runs_:
            if x.get("run_started_at") and x.get("updated_at"):
                a = datetime.fromisoformat(x["run_started_at"].replace("Z", "+00:00"))
                b = datetime.fromisoformat(x["updated_at"].replace("Z", "+00:00"))
                total += max(1, math.ceil((b - a).total_seconds() / 60))
        if len(runs_) < 100:
            break
        page += 1
    return total


def public():
    """True when the repository is public (public since 2026-12-21): its Actions minutes are then free and unlimited."""
    r = requests.get(API, headers=_h(), timeout=30)
    r.raise_for_status()
    return r.json().get("private") is False


def can_afford(engine="cloud"):
    """True for a public repository; for a private one, while a run of `engine` leaves RESERVE minutes of this
    month's free GitHub Actions minutes."""
    try:
        return public() or month_minutes() + COST[engine] + RESERVE <= MONTH_BUDGET
    except Exception:  # noqa: BLE001
        return False


def start(track="", engine="cloud"):
    """Start an engine's workflow. Returns an ISO time (now) on success, None otherwise."""
    body = {"ref": "main", "inputs": {"track": track or ""}}
    r = requests.post(f"{API}/actions/workflows/{WORKFLOWS[engine]}/dispatches", json=body, headers=_h(), timeout=30)
    return datetime.now(timezone.utc).isoformat(timespec="seconds") if r.status_code == 204 else None


def runs(n=10, engine=None):
    """The newest runs of one engine, or of both (newest first), each marked with run["_engine"]."""
    out = []
    for name, wf in WORKFLOWS.items():
        if engine and name != engine:
            continue
        r = requests.get(f"{API}/actions/workflows/{wf}/runs", params={"per_page": n}, headers=_h(), timeout=30)
        if r.status_code == 404:      # the workflow file is not on the default branch yet
            continue
        r.raise_for_status()
        for run in r.json().get("workflow_runs", []):
            run["_engine"] = name
            out.append(run)
    return sorted(out, key=lambda x: x["created_at"], reverse=True)[:n]


def busy():
    """True while any engine run is queued or working."""
    return any(r.get("status") != "completed" for r in runs())


def state(seen, dest):
    """The newest engine run: {"state": "running", "engine", "run_id", "started_at"} while it works;
    {"state": "done", "engine", "run_id", "started_at", "ok", "out", "reason", "error"} for a finished run not in
    `seen` (its artifact unpacked into `dest`); {"state": "none"} otherwise."""
    for run in runs():
        rid, eng = run["id"], run["_engine"]
        if run["status"] != "completed":
            return {"state": "running", "engine": eng, "run_id": rid, "started_at": run["created_at"]}
        if rid in seen:
            return {"state": "none"}
        arts = requests.get(f"{API}/actions/runs/{rid}/artifacts", headers=_h(), timeout=30).json()
        got, ids = False, []
        for art in arts.get("artifacts", []):
            if art.get("name", "").startswith(WORKFLOWS[eng].replace(".yml", "")) and not art.get("expired"):
                z = requests.get(art["archive_download_url"], headers=_h(), timeout=300)
                z.raise_for_status()
                zipfile.ZipFile(io.BytesIO(z.content)).extractall(dest)
                got = True
                ids.append(art["id"])
        start_file = os.path.join(dest, "start.json")
        done_file = os.path.join(dest, "done.json")
        started = json.load(open(start_file)).get("started_at") if os.path.exists(start_file) else run["created_at"]
        done = json.load(open(done_file)) if os.path.exists(done_file) else {}
        res_file = os.path.join(dest, "result.json")
        result = json.load(open(res_file)) if os.path.exists(res_file) else {}
        ok = got and bool(done.get("ok")) and all(os.path.exists(os.path.join(dest, f))
                                                  for f in ("short.mp4", "meta.json"))
        return {"state": "done", "engine": eng, "run_id": rid, "started_at": started or run["created_at"], "ok": ok,
                "out": dest, "conclusion": run.get("conclusion"), "reason": result.get("state"),
                "error": str(result.get("error") or "")[-300:], "artifacts": ids}
    return {"state": "none"}


def drop_artifacts(ids):
    """Delete a run's stored files once the video is on the branch `daily`: no copy of a video is kept anywhere
    else (the owner, 2026-12-19: no stored videos taking up any quota)."""
    for i in ids or []:
        try:
            r = requests.delete(f"{API}/actions/artifacts/{i}", headers=_h(), timeout=30)
            print(f"artifact {i} deleted" if r.status_code == 204 else f"artifact {i}: HTTP {r.status_code}")
        except Exception as e:  # noqa: BLE001
            print(f"artifact {i} not deleted: {str(e)[:120]}")
