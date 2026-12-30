#!/usr/bin/env python3
"""Collect today's Short from Kaggle and write the channel status page (runs on GitHub Actions).

  1. Reads the Kaggle run: finished, still running, or failed (with the last error lines of its log).
  2. When it finished today, puts short.mp4, meta.json and sheet.jpg on the branch `daily`
     (one commit, replaced every day, so the repository does not grow) for the publishing task.
  3. Keeps ideas.json on the same branch: EVERY idea ever made (title, family, situation, twist), plus every
     channel title, so each new run can avoid repeating any of them (tools/build_notebook.py carries it in).
  4. Writes STATUS.md (and the same data as status.json for the control page) on the same branch: today's video, the videos on the channel, the Kaggle GPU hours
     left, warnings (Gemini limits, fallbacks), the switches of control.json and the last 21 runs (three a day).
  5. Adds each new video as one line to data/history.jsonl on main: the PERMANENT episode list (never trimmed), with
     the story-library seed key «label|entry id|way», so story_library.py never gives the same tale and way again.
Exit code 1 when today's run failed: GitHub then e-mails the owner.

Environment: KAGGLE_API_TOKEN. Run from the repository root (git push uses the checkout's credentials).
"""
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from datetime import datetime, timedelta, timezone

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "pipeline"))
sys.path.insert(0, os.path.join(ROOT, "tools"))
import engines  # noqa: E402
KERNEL = "wondervault/ashan-keda-shorts"
BRANCH = "daily"
RIYADH = timezone(timedelta(hours=3))
NOW = datetime.now(RIYADH)
TODAY = NOW.date().isoformat()


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def notice(msg, level="notice"):
    log(msg)
    if os.environ.get("GITHUB_ACTIONS") == "true":
        one = " | ".join(x.strip() for x in str(msg).splitlines() if x.strip())[-900:]
        print(f"::{level}::{one}", flush=True)


def run(cmd, cwd=None, check=True):
    r = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True)
    if check and r.returncode != 0:
        raise RuntimeError(f"{' '.join(cmd[:4])}: {(r.stdout + r.stderr).strip()[-600:]}")
    return r


def rejected_ar(r):
    """The panel's line for an idea the writer threw away (a repeat, a real person, or a danger to copy)."""
    why = str(r.get("repeat_of") or "")
    if why.startswith("real person:"):
        return f"استُبعدت فكرة: «{r.get('title')}» لأنها عن شخص حقيقي ({why.split(':', 1)[1].strip()})."
    if why.startswith("dangerous for children to copy:"):
        return f"استُبعدت فكرة: «{r.get('title')}» لأن فيها شي خطير ممكن يقلده الصغار."
    return f"استُبعدت فكرة مكررة: «{r.get('title')}» لأنها تشبه «{why}»."


def kaggle(*args, check=True):
    r = run(["kaggle", *args], check=False)
    out = (r.stdout + r.stderr).strip()
    if check and r.returncode != 0:
        raise RuntimeError(f"kaggle {' '.join(args[:3])}: {out[-600:]}")
    return r.returncode, out


def control():
    try:
        return json.load(open(os.path.join(ROOT, "control.json"), encoding="utf-8"))
    except (OSError, ValueError):
        return {"paused": False, "auto_publish": True}


def gpu_quota():
    code, out = kaggle("quota", "--format", "json", check=False)
    try:
        for row in json.loads(out[out.index("["):]):
            if str(row.get("resource", "")).upper() == "GPU":
                return row
    except (ValueError, TypeError):
        pass
    return None


def read_log(path):
    """Kaggle run log (JSON list of stream records) -> plain lines."""
    try:
        data = json.load(open(path, encoding="utf-8", errors="replace"))
        text = "".join(x.get("data", "") for x in data if isinstance(x, dict))
    except (OSError, ValueError):
        text = open(path, encoding="utf-8", errors="replace").read() if os.path.exists(path) else ""
    return text.splitlines()


def warnings_from(lines):
    out = []
    n429 = sum(1 for l in lines if "429" in l and "gemini" in l.lower())
    if n429:
        out.append(f"Gemini رفض {n429} طلب لأن الحد المجاني اليومي امتلأ مؤقتاً، والبرنامج أعاد المحاولة أو استعمل نموذجاً أخف.")
    if any("switched to backup Gemini key" in l for l in lines):
        out.append("مفتاح Gemini الأساسي وصل حده، والبرنامج كمّل بالمفتاح الاحتياطي.")
    if any("no longer available" in l for l in lines):
        out.append("نموذج من نماذج Gemini لم يعد متاحاً وتم تخطيه تلقائياً.")
    if any("kept with the fewest noisy frames" in l for l in lines):
        out.append("سطر صوتي فيه تشويش بسيط وتم اختيار أنظف نسخة منه.")
    if any("YouTube search refused" in l for l in lines):
        out.append("يوتيوب رفض بعض عمليات البحث عن الترند، والفكرة بنيت على بقية المصادر.")
    return out


def last_error(lines):
    keep = [l for l in lines if re.search(r"Error|failed|Traceback|SystemExit", l)]
    return "\n".join(keep[-6:]) or "\n".join(lines[-6:])


def channel_shorts():
    try:
        import ideas
        return ideas.channel_titles()
    except Exception as e:  # noqa: BLE001
        notice(f"channel titles unavailable: {e}", "warning")
        return None


def channel_links():
    """title -> https://youtube.com/shorts/<id> for the latest uploads (YouTube's public feed)."""
    import requests
    try:
        r = requests.get("https://www.youtube.com/feeds/videos.xml",
                         params={"channel_id": "UCr2Di-slODd5csz8aO2ANow"}, timeout=30)
        r.raise_for_status()
        out = {}
        for vid, title in re.findall(r"<yt:videoId>([^<]+)</yt:videoId>\s*<yt:channelId>[^<]+</yt:channelId>\s*"
                                     r"<title>([^<]+)</title>", r.text):
            import html
            out[html.unescape(title)] = f"https://youtube.com/shorts/{vid}"
        return out
    except Exception as e:  # noqa: BLE001
        notice(f"channel feed unavailable: {e}", "warning")
        return {}


def pushed_run():
    """The newest Kaggle version that tools/kaggle_run.py really pushed, from the note GitHub keeps on each start
    run («Kernel version N successfully pushed»): {"version": N, "started_at": ISO time of that start run}.
    A start run that found a video already waiting pushes nothing and is skipped. None when unknown."""
    token = os.environ.get("GH_TOKEN") or os.environ.get("GITHUB_TOKEN")
    if not token:
        return None
    import requests
    api = "https://api.github.com/repos/" + os.environ.get("GITHUB_REPOSITORY", "Mizainsa/yt-auto")
    h = {"Authorization": f"Bearer {token}", "Accept": "application/vnd.github+json"}
    try:
        runs = requests.get(f"{api}/actions/workflows/daily-short.yml/runs", params={"per_page": 12},
                            headers=h, timeout=30).json().get("workflow_runs", [])
        for r in runs:
            if r.get("status") != "completed":
                continue
            for j in requests.get(f"{api}/actions/runs/{r['id']}/jobs", headers=h, timeout=30).json().get("jobs", []):
                notes = requests.get(f"{api}/check-runs/{j['id']}/annotations", headers=h, timeout=30).json()
                for n in notes if isinstance(notes, list) else []:
                    m = re.search(r"Kernel version (\d+) successfully pushed", n.get("message") or "")
                    if m:
                        return {"version": int(m.group(1)), "started_at": r["created_at"]}
    except Exception as e:  # noqa: BLE001
        notice(f"start time of the Kaggle run unavailable: {e}", "warning")
    return None


def close_stale(history, keep):
    """Only one Kaggle run and one Colab run can be active at a time: any other row still «running» or «queued»
    belongs to a run that was stopped or replaced, so it is marked «لم يكتمل»."""
    for h in history:
        if not any(h is k for k in keep) and h.get("state") in ("running", "queued"):
            h["state"], h["state_ar"] = "incomplete", "لم يكتمل"
    return history


# ------------------------------------------------------------------ engines on GitHub's side (tools/engines.py)
# cloud: the main engine since 2026-12-17 (GitHub runner + free image services); colab: a free Colab T4.
FAILOVER_MIN = 10        # a Kaggle run still waiting this long after it was started moves to GitHub
KAGGLE_STALE_H = 30      # a Kaggle run started longer ago than this says nothing about today
RETRY_MIN = 45           # a failed GitHub/Colab try for the slot of now is repeated no sooner than this
MAX_TRIES = 3            # tries per slot on GitHub's side, so a run that keeps failing cannot use up the minutes
BACKUP = ("cloud", "colab")
# Riyadh times of the daily slots (apps-script SLOTS). Since 2026-12-17 two a day: afternoon and evening; the morning
# run (0) is no longer made, so the hours before 14:07 get no extra tries.
SLOT_START = {1: (14, 7)}       # owner, 2026-12-30: one video a day, the afternoon one


def fetch_branch():
    r = run(["git", "fetch", "origin", f"+refs/heads/{BRANCH}:refs/remotes/origin/{BRANCH}"], cwd=ROOT, check=False)
    return r.returncode == 0


def branch_file(name):
    r = run(["git", "show", f"origin/{BRANCH}:{name}"], cwd=ROOT, check=False)
    return r.stdout if r.returncode == 0 else None


SLOT_AR = {0: "الصبح", 1: "الظهر", 2: "الليل"}
HOOK_AR = {"result": "النتيجة الصادمة", "trap": "الفخ", "challenge": "التحدي"}


def slot_of(iso):
    """Run of the day (0 morning — not scheduled since 2026-12-17, 1 afternoon, 2 evening, Riyadh time) of a video made
    at `iso`, or of now."""
    t = datetime.fromisoformat(iso).astimezone(RIYADH) if iso else NOW
    return 0 if t.hour < 14 else (1 if t.hour < 20 else 2)


def merge_history(history, rec):
    """One line per run: a new record replaces the same day's record of the same run (or of the same title)."""
    def same(h):
        if h.get("date") != rec["date"] or h.get("engine") != rec.get("engine"):   # Kaggle rows have no engine
            return False
        if rec.get("title") and h.get("title") == rec["title"]:
            return True
        return h.get("slot") is not None and h.get("slot") == rec.get("slot")
    return [h for h in history if not same(h)] + [rec]


IDEA_KEYS = ("title", "series", "category", "subject", "premise", "twist", "punchline", "trend", "game")
HISTORY_FILE = "data/history.jsonl"     # on main: one line per episode, never trimmed


def record_episode(meta):
    """Append this video to data/history.jsonl on main, once (known by its sha256, else its title and time). Main may
    move while this runs, so a refused push is tried again on top of the new main."""
    made = meta.get("made_at")
    day = datetime.fromisoformat(made).astimezone(RIYADH).date().isoformat() if made else TODAY
    row = {"date": day, "title": meta.get("title") or "", "series": meta.get("series") or "",
           "episode": meta.get("episode"), "seed": meta.get("seed") or "", "made_at": made,
           "sha256": meta.get("sha256")}
    mark = f'"sha256": "{meta["sha256"]}"' if meta.get("sha256") else json.dumps(row["title"], ensure_ascii=False)
    for attempt in range(3):
        wt = tempfile.mkdtemp()
        shutil.rmtree(wt)
        run(["git", "fetch", "-q", "origin", "main"], cwd=ROOT)
        run(["git", "worktree", "add", "--detach", wt, "FETCH_HEAD"], cwd=ROOT)
        try:
            path = os.path.join(wt, HISTORY_FILE)
            old = open(path, encoding="utf-8").read() if os.path.exists(path) else ""
            if mark in old:
                return
            os.makedirs(os.path.dirname(path), exist_ok=True)
            with open(path, "a", encoding="utf-8") as f:
                f.write(("" if not old or old.endswith("\n") else "\n") + json.dumps(row, ensure_ascii=False) + "\n")
            run(["git", "add", HISTORY_FILE], cwd=wt)
            run(["git", "-c", "user.name=yt-auto", "-c", "user.email=yt-auto@users.noreply.github.com",
                 "commit", "-q", "-m", f"history: {row['title'][:60]}"], cwd=wt)
            if run(["git", "push", "origin", "HEAD:refs/heads/main"], cwd=wt, check=False).returncode == 0:
                log(f"history: added «{row['title']}» seed {row['seed'] or '-'}")
                return
        finally:
            run(["git", "worktree", "remove", "--force", wt], cwd=ROOT, check=False)
        time.sleep(5 * (attempt + 1))
    notice(f"history: could not add «{row['title']}» to {HISTORY_FILE}", "warning")


def merge_ideas(log_rows, history, meta, titles):
    """The full idea memory: earlier rows, every title in the run history and on the channel, and today's idea."""
    out = {}
    def add(row):
        t = str(row.get("title") or "").strip()
        if t:
            out[t] = {**out.get(t, {}), **{k: v for k, v in row.items() if v}}
    for r in log_rows:
        add(r)
    for h in history:
        if h.get("title"):
            add({"title": h["title"], "date": h.get("date")})
    for t in reversed(titles or []):
        add({"title": t})
    if meta:
        add({**{k: meta.get(k) for k in IDEA_KEYS},
             "date": datetime.fromisoformat(meta["made_at"]).astimezone(RIYADH).date().isoformat()
             if meta.get("made_at") else TODAY})
    return list(out.values())


def status_md(ctrl, today, titles, quota, history):
    L = ["# حالة قناة رانكد", "", f"آخر تحديث: {NOW:%Y-%m-%d %H:%M} بتوقيت الرياض", ""]
    L += ["## فيديو اليوم", ""]
    state = {"ready": "جاهز", "failed": "فشل", "running": "ما زال يُصنع",
             "queued": "ينتظر دوره في Kaggle (أجهزتهم مزدحمة)", "none": "لم يبدأ اليوم",
             "paused": "متوقف من ملف التحكم"}[today["state"]]
    L.append(f"- الحالة: {state}")
    if today.get("title"):
        L.append(f"- العنوان: {today['title']}")
        L.append(f"- الترند: {today.get('trend') or '-'} (اللعبة: {today.get('game') or '-'})")
        L.append(f"- المدة: {today.get('duration', 0):.0f} ثانية")
        L.append(f"- منشور على القناة: {'نعم' if today.get('published') else 'لا (ينشر في موعد النشر)'}")
    if today.get("error"):
        L += ["- سبب الفشل:", "", "```", today["error"], "```"]
    L += ["", "## القناة", ""]
    if titles is None:
        L.append("- تعذر قراءة القناة هذه المرة.")
    else:
        L.append(f"- عدد الفيديوهات المنشورة: {len(titles)}")
        L += [f"  - {t}" for t in titles[:10]]
    L += ["", "## الأرصدة", ""]
    if quota:
        L.append(f"- كروت Kaggle هذا الأسبوع: باقي {quota.get('remaining')} من {quota.get('total')} "
                 f"(تتجدد {str(quota.get('refreshAt', ''))[:10]}). الفيديو الواحد يأخذ حوالي 40 دقيقة.")
    else:
        L.append("- تعذر قراءة رصيد Kaggle هذه المرة.")
    L.append("- Gemini مجاني بحد يومي: إذا امتلأ يظهر تنبيه هنا، ويرجع الحد في اليوم التالي.")
    L.append("- GitHub Actions: التشغيل اليومي يأخذ دقائق قليلة من 2000 دقيقة مجانية في الشهر.")
    L += ["", "## تنبيهات اليوم", ""]
    L += [f"- {w}" for w in today.get("warnings") or ["لا يوجد."]]
    L += ["", "## التحكم (الملف control.json في الفرع main)", ""]
    L.append(f"- متوقف: {'نعم' if ctrl.get('paused') else 'لا'}")
    L.append(f"- النشر التلقائي: {'نعم' if ctrl.get('auto_publish', True) else 'لا (أراجع الفيديو قبل النشر)'}")
    L += ["", "## آخر الفيديوهات (3 في اليوم)", "", "| التاريخ | الوقت | العنوان | الهوك | الحالة | منشور |", "|---|---|---|---|---|---|"]
    for h in history[-21:][::-1]:
        L.append(f"| {h['date']} | {SLOT_AR.get(h.get('slot'), '-')} | {h.get('title') or '-'} | "
                 f"{HOOK_AR.get(h.get('hook'), '-')} | {h.get('state_ar', '-')} | "
                 f"{'نعم' if h.get('published') else 'لا'} |")
    return "\n".join(L) + "\n"


def main():
    ctrl = control()
    have_branch = fetch_branch()
    history = json.loads(branch_file("history.json") or "[]") if have_branch else []
    prev_meta = json.loads(branch_file("meta.json") or "null") if have_branch else None
    idea_log = json.loads(branch_file("ideas.json") or "[]") if have_branch else []
    prev_status = json.loads(branch_file("status.json") or "{}") if have_branch else {}
    prev_today = prev_status.get("today") or {}
    colab_seen = list(prev_status.get("colab_seen") or [])
    tries = dict(prev_status.get("tries") or {})
    push = pushed_run()
    started = datetime.fromisoformat(push["started_at"].replace("Z", "+00:00")).astimezone(RIYADH) if push else None

    code, out = kaggle("kernels", "status", KERNEL, check=False)
    st = out.splitlines()[-1] if out else ""
    log(f"kaggle: {st}")
    if not started or (NOW - started).total_seconds() > KAGGLE_STALE_H * 3600:
        log("kaggle: no Kaggle run was started for today, its state is not today's")
        st = ""
    work = tempfile.mkdtemp()
    today = {"state": "none", "warnings": []}
    files = []
    meta = None
    if "RUNNING" in st:
        today["state"] = "running"
    elif "QUEUED" in st:
        today["state"] = "queued"
    else:
        kaggle("kernels", "output", KERNEL, "-p", work, check=False)
        logs = [os.path.join(work, f) for f in os.listdir(work) if f.endswith(".log")]
        lines = read_log(logs[0]) if logs else []
        today["warnings"] = warnings_from(lines)
        meta_path = os.path.join(work, "meta.json")
        meta = json.load(open(meta_path, encoding="utf-8")) if os.path.exists(meta_path) else None
        made_day = None
        if meta and meta.get("made_at"):
            made_day = datetime.fromisoformat(meta["made_at"]).astimezone(RIYADH).date().isoformat()
        if "COMPLETE" in st and meta and made_day == TODAY and os.path.exists(os.path.join(work, "short.mp4")):
            today.update({"state": "ready", **{k: meta.get(k) for k in ("title", "trend", "game", "duration", "hook", "series", "episode", "category")}})
            files = ["short.mp4", "meta.json", "sheet.jpg"]
            rpt = os.path.join(work, "report.json")
            report = json.load(open(rpt, encoding="utf-8")) if os.path.exists(rpt) else {}
            for r in report.get("rejected") or []:
                today["warnings"].append(rejected_ar(r))
        elif "ERROR" in st or "CANCEL" in st:
            today.update({"state": "failed", "error": last_error(lines)})
        elif ctrl.get("paused"):
            today["state"] = "paused"
    # --- GitHub's side: collect a finished video of the cloud or Colab engine, or start one for the slot of now
    col, src = None, work
    if engines.available():
        if today["state"] != "ready":
            try:
                col = engines.state(set(colab_seen), tempfile.mkdtemp())
            except Exception as e:  # noqa: BLE001
                col = {"state": "error", "error": str(e)[:300]}
            log(f"engine: {col.get('engine', '-')} {col.get('state')} {col.get('error') or ''}")
            if col.get("state") == "done":
                colab_seen = (colab_seen + [col["run_id"]])[-30:]
        stuck = (started is not None and today["state"] == "queued"
                 and (NOW - started).total_seconds() >= FAILOVER_MIN * 60)
        # One video per slot. The slot normally starts the cloud engine itself (tools/kaggle_run.py); a try that
        # failed, or a slot Kaggle holds in its queue, gets another try at most every RETRY_MIN minutes and at most
        # MAX_TRIES times. When the image services had no credit left, the next try goes to Colab.
        cur_day, cur_slot = TODAY, slot_of(None)
        eng_rows = [h for h in history if h.get("engine") in BACKUP and h.get("started_at")]
        slot_rows = [h for h in eng_rows if h["date"] == cur_day and h.get("slot") == cur_slot]
        # Only one engine run at a time: a history row still saying «running» is stale once the engine itself is not
        # running (2026-12-20 18:00: the slot's failed run was still «running» in the history, so the slot got no
        # new try until the owner's next refresh).
        served = any(h["state"] == "ready" for h in slot_rows) or (col or {}).get("state") == "running" \
            or (col or {}).get("state") == "done" and col.get("ok")
        failed = any(h["state"] == "failed" for h in slot_rows) or (col or {}).get("state") == "done" and not col.get("ok")
        # A run that has just finished (col «done») is the try itself, not a reason to wait: a failed run that ended
        # in less than RETRY_MIN (2026-12-20 20:31, 39 minutes) left the evening slot with no new try.
        recent = (col or {}).get("state") != "done" and any(
            (NOW - datetime.fromisoformat(h["started_at"].replace("Z", "+00:00"))).total_seconds() < RETRY_MIN * 60
            for h in eng_rows)
        key = f"{cur_day}/{cur_slot}"
        tries = {k: v for k, v in tries.items() if k >= (NOW - timedelta(days=2)).date().isoformat()}
        # a slot whose start found an engine still busy with an earlier video gets its own run once that one ends
        active = cur_slot in SLOT_START
        hh, mm = SLOT_START.get(cur_slot, (0, 0))
        begun = active and NOW >= NOW.replace(hour=hh, minute=mm, second=0, microsecond=0) + timedelta(minutes=20)
        unserved = begun and not slot_rows and today["state"] not in ("running", "ready")
        if active and (stuck or failed or unserved) and not served and not recent and not ctrl.get("paused") \
                and (col or {}).get("state") in ("none", "done") and tries.get(key, 0) < MAX_TRIES:
            last_reason = (col or {}).get("reason") or next((h.get("reason") for h in reversed(slot_rows)
                                                             if h.get("reason")), None)
            eng = "colab" if last_reason == "no_images" else "cloud"
            if not engines.can_afford(eng):
                today["warnings"].append(f"ما شغّلت {engines.NAMES_AR[eng]} لأن دقائق GitHub المجانية لهذا الشهر قربت تخلص.")
            else:
                at = engines.start(engine=eng)
                log(f"{eng} start: {at}")
                tries[key] = tries.get(key, 0) + 1
                if at and (col or {}).get("state") != "done":
                    col = {"state": "running", "engine": eng, "started_at": at}
                elif not at:
                    today["warnings"].append(f"ما قدرت أشغّل {engines.NAMES_AR[eng]} الحين.")
    kaggle_today = dict(today)
    eng = (col or {}).get("engine", "colab")
    eng_ar = engines.NAMES_AR.get(eng, eng)
    if col and col.get("state") == "done":
        cmeta_path = os.path.join(col.get("out") or "", "meta.json")
        if col.get("ok") and os.path.exists(cmeta_path):
            meta = json.load(open(cmeta_path, encoding="utf-8"))
            src = col["out"]
            files = ["short.mp4", "meta.json", "sheet.jpg"]
            today = {"state": "ready", "engine": eng, "warnings": today["warnings"],
                     **{k: meta.get(k) for k in ("title", "trend", "game", "duration", "hook", "series", "episode", "category")}}
            rpt = os.path.join(src, "report.json")
            report = json.load(open(rpt, encoding="utf-8")) if os.path.exists(rpt) else {}
            for r in report.get("rejected") or []:
                today["warnings"].append(rejected_ar(r))
        else:
            log_path = os.path.join(col.get("out") or "", "job.log")
            lines = open(log_path, encoding="utf-8", errors="replace").read().splitlines() if os.path.exists(log_path) else []
            if col.get("reason") == "no_gpu":
                today["warnings"].append("Colab ما عنده كرت مجاني فاضي الحين (يرد Google بالانشغال)، "
                                         f"وأعيد المحاولة كل {RETRY_MIN} دقيقة لين ينصنع فيديو هذا الموعد.")
            elif col.get("reason") == "no_images":
                today["warnings"].append("خدمات الرسم المجانية (ModelScope وCloudflare) خلصت حصتها لهذا اليوم، "
                                         "فالمحاولة الجاية تروح لـ Colab.")
            else:
                today["warnings"].append(f"فيديو {eng_ar} ما اكتمل: " + (last_error(lines)[-300:]
                                         or str(col.get("error") or col.get("reason") or "بدون سجل")))
    elif col and col.get("state") == "running" and today["state"] in ("queued", "none", "failed", "paused"):
        why = "الفيديو يُصنع الحين على GitHub (بدون كرت ولا طابور)." if eng == "cloud" \
            else "Kaggle مزدحم، فالفيديو يُصنع الحين على Colab (المحرك الاحتياطي)."
        today = {"state": "running", "engine": eng, "warnings": today["warnings"] + [why],
                 "started_at": col.get("started_at"), "running_since": col.get("started_at")}
    titles = channel_shorts()
    links = channel_links()
    if today.get("title") and titles is not None:
        today["published"] = today["title"] in titles
    if titles:                       # a row's video may go public after the pass that wrote the row
        for h in history:
            if h.get("title") and h["title"] in titles:
                h["published"] = True
    if today.get("title") in links:
        today["link"] = links[today["title"]]
    quota = gpu_quota()
    try:      # GitHub Actions minutes of this month (the main engine), shown on the panel
        minutes = {"used": engines.month_minutes(), "limit": None if engines.public() else engines.MONTH_BUDGET}
    except Exception as e:  # noqa: BLE001
        minutes = None
        log(f"minutes: {str(e)[:160]}")
    if started and today.get("engine") not in BACKUP:
        today.update({"started_at": started.isoformat(timespec="minutes"), "version": push["version"]})
    if today["state"] == "running" and today.get("engine") not in BACKUP:   # first time seen running ≈ when Kaggle began it
        same = prev_today.get("state") == "running" and prev_today.get("version") == today.get("version")
        today["running_since"] = prev_today.get("running_since") if same and prev_today.get("running_since") \
            else NOW.isoformat(timespec="minutes")
    state_ar = {"ready": "جاهز", "failed": "فشل", "running": "يُصنع", "queued": "ينتظر في Kaggle", "none": "لم يبدأ",
                "paused": "متوقف"}
    keep = []
    # the Kaggle run's row is the slot it was started for (the start run's time), not the time this page looked
    k = kaggle_today if today.get("engine") in BACKUP else today
    if started and k["state"] in ("ready", "running", "queued", "failed"):
        day, slot = started.date().isoformat(), slot_of(started.isoformat())
    else:
        day = TODAY
        slot = slot_of(meta.get("made_at")) if k["state"] == "ready" and meta else slot_of(None)
    already_failed = any(h.get("date") == day and h.get("slot") == slot and h.get("state") == "failed" for h in history)
    if not (today.get("engine") in BACKUP and k["state"] in ("none", "paused")):
        rec = {"date": day, "slot": slot, "title": k.get("title"), "state": k["state"], "state_ar": state_ar[k["state"]],
               "published": bool(k.get("title") and k.get("published"))}
        if k.get("hook"):
            rec["hook"] = k["hook"]
        history = merge_history(history, rec)
        keep.append(rec)
    if col and col.get("state") in ("running", "done") and col.get("started_at"):
        cst = datetime.fromisoformat(col["started_at"].replace("Z", "+00:00")).astimezone(RIYADH)
        mine = today.get("engine") == eng
        cstate = today["state"] if mine else ("running" if col["state"] == "running" else "failed")
        crec = {"date": cst.date().isoformat(), "slot": slot_of(cst.isoformat()), "engine": eng,
                "started_at": col["started_at"],
                "title": today.get("title") if mine else None, "state": cstate,
                "state_ar": {"ready": f"جاهز ({eng_ar})", "running": f"يُصنع على {eng_ar}",
                             "failed": f"فشل على {eng_ar}"}.get(cstate, cstate),
                "published": bool(mine and today.get("published"))}
        if cstate == "failed" and col.get("reason"):
            crec["reason"] = col["reason"]
        if mine and today.get("hook"):
            crec["hook"] = today["hook"]
        history = merge_history(history, crec)
        keep.append(crec)
    if started or col:
        history = close_stale(history, keep)
    rec = keep[-1] if keep else {"state": today["state"], "state_ar": state_ar.get(today["state"], today["state"])}
    idea_log = merge_ideas(idea_log, history, meta if today["state"] == "ready" else None, titles)

    # the branch keeps a single commit: today's files + status + history
    wt = tempfile.mkdtemp()
    shutil.rmtree(wt)
    run(["git", "worktree", "add", "--detach", wt], cwd=ROOT)
    try:
        run(["git", "checkout", "--orphan", f"{BRANCH}-new"], cwd=wt)
        run(["git", "rm", "-rf", "--quiet", "."], cwd=wt, check=False)
        for f in os.listdir(wt):
            if f != ".git":
                p = os.path.join(wt, f)
                shutil.rmtree(p) if os.path.isdir(p) else os.remove(p)
        if files:
            for f in files:
                if os.path.exists(os.path.join(src, f)):
                    shutil.copy(os.path.join(src, f), os.path.join(wt, f))
        elif prev_meta:                       # keep yesterday's files when today has nothing new
            for f in ("short.mp4", "meta.json", "sheet.jpg"):
                r = subprocess.run(["git", "show", f"origin/{BRANCH}:{f}"], cwd=ROOT, capture_output=True)
                if r.returncode == 0:
                    open(os.path.join(wt, f), "wb").write(r.stdout)
        json.dump(history[-60:], open(os.path.join(wt, "history.json"), "w", encoding="utf-8"),
                  ensure_ascii=False, indent=1)
        json.dump(idea_log, open(os.path.join(wt, "ideas.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
        status = {"updated_at": NOW.isoformat(timespec="minutes"), "today": today, "colab_seen": colab_seen,
                  "tries": tries,
                  "channel": {"count": len(titles) if titles is not None else None,
                              "titles": (titles or [])[:10],
                              "links": {t: links[t] for t in (titles or [])[:10] if t in links}},
                  "quota": quota, "minutes": minutes, "control": ctrl, "history": history[-21:]}
        json.dump(status, open(os.path.join(wt, "status.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
        open(os.path.join(wt, "STATUS.md"), "w", encoding="utf-8").write(status_md(ctrl, today, titles, quota, history))
        run(["git", "add", "-A"], cwd=wt)
        run(["git", "-c", "user.name=yt-auto", "-c", "user.email=yt-auto@users.noreply.github.com",
             "commit", "-q", "-m", f"status {NOW:%Y-%m-%d %H:%M} ({today['state']})"], cwd=wt)
        run(["git", "push", "-f", "origin", f"HEAD:refs/heads/{BRANCH}"], cwd=wt)
        if col and col.get("state") == "done" and files and src == col.get("out"):
            engines.drop_artifacts(col.get("artifacts"))      # the video now lives on `daily` only
        if files and meta and today["state"] == "ready":
            record_episode(meta)
    finally:
        run(["git", "worktree", "remove", "--force", wt], cwd=ROOT, check=False)
        run(["git", "branch", "-D", f"{BRANCH}-new"], cwd=ROOT, check=False)
    notice(f"status: {rec['state_ar']} | {today.get('title') or '-'} | ideas remembered: {len(idea_log)} | videos on channel: "
           f"{len(titles) if titles is not None else '?'} | GPU left: {(quota or {}).get('remaining', '?')}")
    if today["state"] == "failed" and not already_failed:   # kept in the run's own log only: no message to the owner
        notice("today's run failed:\n" + (today.get("error") or ""), "warning")


if __name__ == "__main__":
    main()
