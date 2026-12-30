#!/usr/bin/env python3
"""Start the Short of this slot (GitHub Actions at each slot, or by hand).

Since 2026-12-17 the slot goes first to the GitHub engine (.github/workflows/cloud-short.yml: the whole Short on
a GitHub runner, pictures from the free image services, no GPU queue). Kaggle below is used only when that engine
cannot start (no GH_TOKEN, this month's free GitHub minutes nearly used, or FORCE_KAGGLE=1):

  1. Makes sure the private Kaggle dataset "ashan-keda-keys" holds the Gemini key (gemini_key.txt).
     Kaggle gives no notebook secrets to runs started through its API, so the key travels this way.
  2. Packs the pipeline into the notebook (tools/build_notebook.py).
  3. Pushes it to wondervault/ashan-keda-shorts on GPU T4 x2 with internet on; Kaggle runs it at once.

Environment: KAGGLE_API_TOKEN (Kaggle access token), GEMINI_API_KEY (needed only when the keys dataset is
missing or KEY_REFRESH=1). Exit code 0 = the run was started (or one is already running today).
"""
import json
import os
import subprocess
import sys
import tempfile
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OWNER = os.environ.get("KAGGLE_OWNER", "wondervault")
KERNEL = f"{OWNER}/ashan-keda-shorts"
KEYS = f"{OWNER}/ashan-keda-keys"
ACCELERATOR = os.environ.get("KAGGLE_ACCELERATOR", "NvidiaTeslaT4")


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def kaggle(*args, check=True):
    r = subprocess.run(["kaggle", *args], capture_output=True, text=True)
    out = (r.stdout + r.stderr).strip()
    if check and r.returncode != 0:
        raise SystemExit(f"kaggle {' '.join(args[:3])} failed: {out[-800:]}")
    return r.returncode, out


def wanted_keys():
    """GEMINI_API_KEY first, then the backups GEMINI_API_KEY_2 ... GEMINI_API_KEY_5 (each a separate Google
    project: Gemini limits are per project), as {file name: key}."""
    out = {}
    for i, name in enumerate(["GEMINI_API_KEY"] + [f"GEMINI_API_KEY_{n}" for n in range(2, 6)]):
        k = os.environ.get(name, "").strip()
        if k:
            out["gemini_key.txt" if i == 0 else f"gemini_key{i + 1}.txt"] = k
    return out


def stored_keys():
    with tempfile.TemporaryDirectory() as d:
        code, _ = kaggle("datasets", "download", KEYS, "-p", d, "--unzip", check=False)
        if code != 0:
            return None
        return {f: open(os.path.join(d, f)).read().strip() for f in os.listdir(d) if f.startswith("gemini_key")}


def keys_dataset():
    code, out = kaggle("datasets", "status", KEYS, check=False)
    exists = code == 0 and "ready" in out.lower()
    keys = wanted_keys()
    # the main key went in when the dataset was made: read the dataset back only when backups are set
    if exists and os.environ.get("KEY_REFRESH") != "1" and (len(keys) <= 1 or stored_keys() == keys):
        notice(f"keys dataset ready ({len(keys) or '?'} Gemini key(s))")
        return
    if not keys:
        raise SystemExit("GEMINI_API_KEY is missing and the keys dataset must be created or refreshed")
    with tempfile.TemporaryDirectory() as d:
        for name, key in keys.items():
            with open(os.path.join(d, name), "w") as f:
                f.write(key)
        json.dump({"title": "ashan-keda-keys", "id": KEYS, "licenses": [{"name": "other"}]},
                  open(os.path.join(d, "dataset-metadata.json"), "w"))
        if exists:
            kaggle("datasets", "version", "-p", d, "-m", "key refresh", "--delete-old-versions")
        else:
            kaggle("datasets", "create", "-p", d)          # private unless --public is given
    for _ in range(60):                                       # wait until Kaggle has processed it
        code, out = kaggle("datasets", "status", KEYS, check=False)
        if code == 0 and "ready" in out.lower():
            notice(f"keys dataset updated ({len(keys)} Gemini key(s))")
            return
        time.sleep(5)
    raise SystemExit(f"keys dataset not ready: {out[-300:]}")


def evening_slot(now=None, count=None) -> bool:
    """True for the control page's own 20:07 start, which no longer makes a video. The page starts each slot once, so
    the first start after 20:00 Riyadh is the slot; any later one that evening is the owner's button and goes on."""
    import urllib.request
    from datetime import datetime, timedelta, timezone
    now = now or datetime.now(timezone(timedelta(hours=3)))
    if now.hour < 20:
        return False
    if count is None:
        since = now.replace(hour=20, minute=0, second=0, microsecond=0).astimezone(timezone.utc)
        url = (f"https://api.github.com/repos/{os.environ.get('GITHUB_REPOSITORY', 'Mizainsa/yt-auto')}/actions/workflows/"
               f"daily-short.yml/runs?per_page=20&created=%3E%3D{since:%Y-%m-%dT%H:%M:%SZ}")
        try:
            req = urllib.request.Request(url, headers={"Authorization": f"Bearer {os.environ.get('GH_TOKEN', '')}"})
            count = json.load(urllib.request.urlopen(req, timeout=30))["total_count"]
        except Exception as e:  # noqa: BLE001
            log(f"could not count this evening's starts: {str(e)[:150]}")
            count = 1
    return count <= 1


def main():
    if not os.environ.get("KAGGLE_API_TOKEN"):
        raise SystemExit("KAGGLE_API_TOKEN is missing")
    try:
        ctrl = json.load(open(os.path.join(ROOT, "control.json"), encoding="utf-8"))
    except (OSError, ValueError):
        ctrl = {}
    if ctrl.get("paused") and os.environ.get("FORCE") != "1":
        notice("paused in control.json: no video today")
        return
    sys.path.insert(0, os.path.join(ROOT, "tools"))
    import engines
    track = os.environ.get("TRACK", "").strip()
    if not track and evening_slot():
        notice("one video a day (owner, 2026-12-30): the evening slot makes no video")
        return
    # Main engine since 2026-12-17: the whole Short on a GitHub runner with the free image services (no GPU queue).
    # Kaggle is used only when that engine cannot start (no token, or this month's free GitHub minutes are used).
    if engines.available() and os.environ.get("FORCE_KAGGLE") != "1":
        try:
            if engines.busy():
                notice("a video is already being made on GitHub: this slot waits for it")
                return
            if engines.can_afford("cloud"):
                at = engines.start(track, "cloud")
                if at:
                    notice(f"the video is being made on GitHub (no GPU, no queue): started {at}")
                    return
                notice("the GitHub engine did not start: trying Kaggle", "warning")
            else:
                notice("this month's free GitHub minutes are nearly used: this slot goes to Kaggle", "warning")
        except Exception as e:  # noqa: BLE001
            notice(f"GitHub engine check failed ({str(e)[:200]}): trying Kaggle", "warning")
    code, out = kaggle("kernels", "status", KERNEL, check=False)
    log(f"current run: {out.splitlines()[-1] if out else code}")
    if ("RUNNING" in out or "QUEUED" in out) and os.environ.get("FORCE") != "1":
        notice("a run is already running or waiting in Kaggle's queue: not starting another there "
               "(a second queued version would only make a duplicate video later)")
        return
    keys_dataset()
    subprocess.run([sys.executable, os.path.join(ROOT, "tools", "build_notebook.py")], check=True)
    with tempfile.TemporaryDirectory() as d:
        nb = os.path.join(ROOT, "dist", "ashan_keda_daily.ipynb")
        with open(nb, encoding="utf-8") as src, open(os.path.join(d, "ashan-keda-shorts.ipynb"), "w",
                                                     encoding="utf-8") as dst:
            dst.write(src.read())
        json.dump({"id": KERNEL, "title": "ashan-keda-shorts", "code_file": "ashan-keda-shorts.ipynb",
                   "language": "python", "kernel_type": "notebook", "is_private": True, "enable_gpu": True,
                   "enable_internet": True, "machine_shape": ACCELERATOR, "dataset_sources": [KEYS],
                   "competition_sources": [], "kernel_sources": [], "model_sources": []},
                  open(os.path.join(d, "kernel-metadata.json"), "w"), indent=1)
        _, out = kaggle("kernels", "push", "-p", d, "--accelerator", ACCELERATOR)
        notice(out.splitlines()[-1])
    time.sleep(20)
    _, out = kaggle("kernels", "status", KERNEL, check=False)
    notice(f"now: {out.splitlines()[-1] if out else '?'}")


def notice(msg, level="notice"):
    """On GitHub the message also becomes an annotation of the run (readable without opening its log)."""
    log(msg)
    if os.environ.get("GITHUB_ACTIONS") == "true":
        one_line = " | ".join(x.strip() for x in str(msg).splitlines() if x.strip())[-900:]
        print(f"::{level}::{one_line}", flush=True)


if __name__ == "__main__":
    notice(f"secrets present: KAGGLE_API_TOKEN={'yes' if os.environ.get('KAGGLE_API_TOKEN', '').strip() else 'NO'}, "
           f"GEMINI_API_KEY={'yes' if os.environ.get('GEMINI_API_KEY', '').strip() else 'NO'}")
    try:
        main()
    except SystemExit as e:
        if e.code not in (None, 0):
            notice(str(e.code), "error")
            sys.exit(1)
        raise
    except Exception as e:  # noqa: BLE001
        notice(f"{type(e).__name__}: {e}", "error")
        sys.exit(1)
    notice("done")
