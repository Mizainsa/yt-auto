#!/usr/bin/env python3
"""Pack pipeline/*.py and the Remotion captions project into one self-contained Kaggle notebook cell
(dist/ashan_keda_daily.ipynb).

tools/kaggle_run.py pushes it to the Kaggle notebook "ashan-keda-shorts" (GPU T4 x2, internet on) with the
private dataset "ashan-keda-keys" attached: Kaggle gives no secrets to runs started through its API, so the
Gemini key reaches the run as /kaggle/input/.../gemini_key.txt. Every run makes one Short.
The full idea memory (ideas.json and history.json on the branch `daily`) is packed in too, so the writer and the
repeat check see every idea the channel ever made (the cloud run keeps no files of its own).
"""
import base64
import hashlib
import io
import json
import gzip
import os
import subprocess
import tarfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FILES = ["short.py", "brain.py", "ideas.py", "run_daily.py", "guard.py", "calendar_sa.py",
         "assets/sfx/boom.wav", "assets/sfx/ding.wav", "assets/sfx/scratch.wav", "assets/sfx/LICENSE.txt",
         "assets/emoji/laugh.png", "assets/emoji/shock.png", "assets/emoji/cry.png", "assets/emoji/skull.png",
         "assets/emoji/smirk.png", "assets/emoji/flushed.png", "assets/emoji/LICENSE.txt"]
PIP = ("diffusers==0.43.0 peft==0.22.0 bitsandbytes==0.51.0 faster-whisper==1.2.1 spylls==0.1.7 uv "
       "hijridate==2.5.0 trendspy==0.1.6")


CAPTIONS = ["captions/package.json", "captions/package-lock.json", "captions/tsconfig.json",
            "captions/src/index.ts", "captions/src/Root.tsx", "captions/src/Captions.tsx"]
# From the repository root: the story libraries, their picker and the permanent episode history. They land beside
# the pipeline files, where ideas.library_seed() and ideas.history_path() look for them; a missing one is skipped
# (then the library series use the normal story ideas).
ROOT_FILES = ["story_library.py", "library/world.jsonl.gz", "library/legend.jsonl.gz", "library/arab.jsonl.gz",
              "library/make.jsonl.gz", "data/history.jsonl"]


def pack():
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tar:
        for path, name in [(os.path.join(ROOT, "pipeline", f), f) for f in FILES + CAPTIONS] + \
                          [(os.path.join(ROOT, f), f) for f in ROOT_FILES if os.path.exists(os.path.join(ROOT, f))]:
            info = tar.gettarinfo(path, arcname=name)
            info.mtime, info.uid, info.gid, info.uname, info.gname = 0, 0, 0, "", ""
            with open(path, "rb") as fh:
                tar.addfile(info, fh)
    return buf.getvalue()


def past_ideas():
    """Every earlier idea from the branch `daily` (ideas.json, then the titles in history.json), oldest first."""
    rows = []
    try:
        subprocess.run(["git", "fetch", "-q", "origin", "+refs/heads/daily:refs/remotes/origin/daily"],
                       cwd=ROOT, check=True, capture_output=True, timeout=120)
        for name in ("ideas.json", "history.json"):
            r = subprocess.run(["git", "show", f"origin/daily:{name}"], cwd=ROOT, capture_output=True, text=True)
            if r.returncode == 0:
                rows += [x for x in json.loads(r.stdout) if isinstance(x, dict) and x.get("title")]
    except Exception as e:  # noqa: BLE001
        print("idea memory unavailable:", str(e)[:300])
    out = {}
    for x in rows:
        out[x["title"]] = {**out.get(x["title"], {}), **{k: v for k, v in x.items()
                                                       if v and k not in ("state", "state_ar", "published", "slot")}}
    return list(out.values())


def main():
    raw = pack()
    past = past_ideas()
    mem = base64.b64encode(gzip.compress(json.dumps(past, ensure_ascii=False).encode("utf-8"))).decode()
    b64 = base64.b64encode(raw).decode()
    sha = hashlib.sha256(raw).hexdigest()[:12]
    src = (
        "import base64, hashlib, io, os, subprocess, sys, tarfile\n"
        f"subprocess.run('pip install -q {PIP}', shell=True, check=True)\n"
        f"B = '{b64}'\n"
        "raw = base64.b64decode(B)\n"
        f"assert hashlib.sha256(raw).hexdigest()[:12] == '{sha}', 'package damaged'\n"
        "tarfile.open(fileobj=io.BytesIO(raw), mode='r:gz').extractall('/kaggle/tmp/app', filter='data')\n"
        "import glob\n"
        "keys = sorted(glob.glob('/kaggle/input/**/gemini_key*.txt', recursive=True), key=lambda p: (len(os.path.basename(p)), p))\n"
        "if keys:\n"
        "    vals = [open(k).read().strip() for k in keys]\n"
        "    os.environ['GEMINI_API_KEY'] = vals[0]\n"
        "    os.environ['GEMINI_API_KEYS'] = ','.join(v for v in vals if v)\n"
        "else:\n"
        "    from kaggle_secrets import UserSecretsClient\n"
        "    os.environ['GEMINI_API_KEY'] = UserSecretsClient().get_secret('GEMINI_API_KEY')\n"
        + (f"os.environ['TRACK'] = {json.dumps(os.environ.get('TRACK', '').strip(), ensure_ascii=False)}\n"
           if os.environ.get("TRACK", "").strip() else "")
        + f"open('/kaggle/tmp/app/ideas_all.json', 'wb').write(__import__('gzip').decompress(base64.b64decode('{mem}')))\n"
        "os.environ['IDEAS_ALL'] = '/kaggle/tmp/app/ideas_all.json'\n"
        "sys.path.insert(0, '/kaggle/tmp/app')\n"
        "import run_daily\n"
        "run_daily.main()\n"
    )
    nb = {"cells": [{"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [],
                     "source": src.splitlines(keepends=True)}],
          "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                       "language_info": {"name": "python"}},
          "nbformat": 4, "nbformat_minor": 5}
    os.makedirs(os.path.join(ROOT, "dist"), exist_ok=True)
    out = os.path.join(ROOT, "dist", "ashan_keda_daily.ipynb")
    json.dump(nb, open(out, "w", encoding="utf-8"), ensure_ascii=False)
    print(out, len(raw), "bytes packed, sha", sha, "notebook", os.path.getsize(out), "bytes,", len(past),
          "earlier ideas carried")


def colab_job(track=""):
    """The same Short as the Kaggle notebook, as one script for a free Colab T4 (tools/colab_run.py uploads it with
    /content/job_cfg.json: the Gemini keys and the run tag). Everything lands in /content/out; done.json is written
    last, whether the run worked or not, so the checker knows the machine can be released."""
    raw = pack()
    b64 = base64.b64encode(raw).decode()
    sha = hashlib.sha256(raw).hexdigest()[:12]
    mem = base64.b64encode(gzip.compress(json.dumps(past_ideas(), ensure_ascii=False).encode("utf-8"))).decode()
    return (
        "import base64, gzip, hashlib, io, json, os, subprocess, sys, tarfile, time, traceback\n"
        "from datetime import datetime, timezone\n"
        "OUT = '/content/out'\n"
        "os.makedirs(OUT, exist_ok=True)\n"
        "cfg = json.load(open('/content/job_cfg.json'))\n"
        "os.remove('/content/job_cfg.json')\n"
        "keys = [k for k in cfg['keys'] if k]\n"
        "os.environ.update(GEMINI_API_KEY=keys[0], GEMINI_API_KEYS=','.join(keys), WORK_DIR='/content/tmp',\n"
        "                  OUT_DIR=OUT, NODE_DIR='/content/tmp/node', PYTHONUNBUFFERED='1')\n"
        f"track = cfg.get('track') or {json.dumps(track, ensure_ascii=False)}\n"
        "if track:\n"
        "    os.environ['TRACK'] = track\n"
        "t0, ok = time.time(), False\n"
        "try:\n"
        f"    subprocess.run('pip install -q {PIP}', shell=True, check=True)\n"
        f"    raw = base64.b64decode('{b64}')\n"
        f"    assert hashlib.sha256(raw).hexdigest()[:12] == '{sha}', 'package damaged'\n"
        "    tarfile.open(fileobj=io.BytesIO(raw), mode='r:gz').extractall('/content/app', filter='data')\n"
        f"    open('/content/app/ideas_all.json', 'wb').write(gzip.decompress(base64.b64decode('{mem}')))\n"
        "    os.environ['IDEAS_ALL'] = '/content/app/ideas_all.json'\n"
        "    sys.path.insert(0, '/content/app')\n"
        "    os.chdir('/content/app')\n"
        "    import run_daily\n"
        "    run_daily.main()\n"
        "    ok = True\n"
        "except BaseException:\n"
        "    traceback.print_exc()\n"
        "finally:\n"
        "    json.dump({'ok': ok, 'tag': cfg.get('tag'), 'engine': 'colab', 'minutes': round((time.time() - t0) / 60, 1),\n"
        "               'finished_at': datetime.now(timezone.utc).isoformat(timespec='seconds')},\n"
        "              open(os.path.join(OUT, 'done.json'), 'w'))\n"
    )


if __name__ == "__main__":
    main()
