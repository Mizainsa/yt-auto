"""Agent 8b, the motion maker (owner, 2026-12-21: «ركب»): the scenes move and the characters talk, drawn by the free
open model Wan2.2-I2V-A14B on Kaggle's free T4 x2 (pipeline/motion_kernel.py runs there).

  start(plan)   right after the pictures: sends every scene picture with its words to a Kaggle GPU job.
  result(plan)  before the render: waits for that job (at most WAIT seconds after the start) and returns
                {scene: motion clip} for the scenes whose picture is still the one that was sent.
Every step degrades instead of failing: no Kaggle key, a push that fails, a job that is late or broken -> those
scenes keep the still picture with the drawn mouth (talking.py), and the Short is always made.

Second choice for the same model (not used automatically): the free Hugging Face space
Saravutw/WAN2.2_I2V_LIGHTNING_4-8step_custom made the same quality in 17 s (probe run 50745047589), but a free
account may run ZeroGPU spaces only 3 times a day.
"""
import base64
import hashlib
import io
import json
import os
import re
import subprocess
import tempfile
import time

OWNER = os.environ.get("KAGGLE_OWNER", "wondervault")
KERNEL = f"{OWNER}/ranked-motion"
SIZE = (640, 352)            # height, width: 9:16, 258 s a clip on a T4 (832x480 took 524 s)
FRAMES = 49                  # 3.06 s at 16 fps; longer scenes play the clip forward and back
WAIT = float(os.environ.get("MOTION_WAIT", "3300"))        # seconds from the push until the render goes on
BUDGET = float(os.environ.get("MOTION_BUDGET", "2700"))    # seconds the Kaggle job may spend before it stops
STATE = "motion.json"


def log(*a):
    print(time.strftime("%H:%M:%S"), "[motion]", *a, flush=True)


def enabled():
    return os.environ.get("MOTION", "kaggle") == "kaggle" and bool(os.environ.get("KAGGLE_API_TOKEN")
                                                                    or os.path.exists(os.path.expanduser(
                                                                        "~/.kaggle/kaggle.json")))


def _kaggle(*args, timeout=180):
    r = subprocess.run(["kaggle", *args], capture_output=True, text=True, timeout=timeout)
    return r.returncode, (r.stdout + r.stderr).strip()


def _sha(path):
    return hashlib.sha1(open(path, "rb").read()).hexdigest()


def prompt(plan, scene):
    """The scene's action for the video model: who is there and what they do, the speaker talking."""
    import short
    names = plan.get("names") or short.FAMILY_NAMES
    text = re.sub(r"\{([A-Z])\}", lambda m: names.get(m.group(1), "the character"), scene.get("img", ""))
    who = short.visible_speaker(plan, scene)
    talk = ""
    if who:
        k = short.speaker_key(plan, who)
        talk = f"{names.get(k, 'the speaker')} talks, the mouth moving as the words are spoken, "
    return (f"{text[:500]}. {talk}small natural head and hand gestures, gentle lively motion, the camera holds still, "
            "the same flat 2D cartoon style and colours, every character keeps exactly the same look and clothes")


def start(plan, run_dir, img_path):
    """Push the Kaggle job for every scene picture. Writes run_dir/motion.json; False when motion is off."""
    from PIL import Image
    st_path = os.path.join(run_dir, STATE)
    if os.path.exists(st_path) or not enabled():
        return os.path.exists(st_path)
    jobs, sent = [], {}
    for i, sc in enumerate(plan["scenes"]):
        path = img_path(i)
        if not os.path.exists(path):
            continue
        im = Image.open(path).convert("RGB").resize((SIZE[1], SIZE[0]), Image.LANCZOS)
        b = io.BytesIO()
        im.save(b, "JPEG", quality=93)
        jobs.append({"i": i, "prompt": prompt(plan, sc), "img": base64.b64encode(b.getvalue()).decode()})
        sent[str(i)] = _sha(path)
    if not jobs:
        return False
    body = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "motion_kernel.py"), encoding="utf-8").read()
    head = (f"JOBS = {json.dumps(jobs)}\nSIZE = {SIZE!r}\nFRAMES = {FRAMES}\nBUDGET = {BUDGET}\n")
    with tempfile.TemporaryDirectory() as d:
        open(os.path.join(d, "motion.py"), "w", encoding="utf-8").write(head + body)
        json.dump({"id": KERNEL, "title": "ranked-motion", "code_file": "motion.py", "language": "python",
                   "kernel_type": "script", "is_private": True, "enable_gpu": True, "enable_internet": True,
                   "machine_shape": "NvidiaTeslaT4", "dataset_sources": [], "competition_sources": [],
                   "kernel_sources": [], "model_sources": []}, open(os.path.join(d, "kernel-metadata.json"), "w"))
        try:
            code, out = _kaggle("kernels", "push", "-p", d, "--accelerator", "NvidiaTeslaT4")
        except Exception as e:  # noqa: BLE001
            code, out = 1, str(e)
    if code != 0 or "error" in out.lower():
        log(f"Kaggle push failed, the scenes stay still: {out[-300:]}")
        return False
    json.dump({"pushed": time.time(), "sent": sent, "kernel": KERNEL}, open(st_path, "w"), indent=1)
    log(f"{len(jobs)} scenes sent to Kaggle ({KERNEL}): {out.splitlines()[-1][:160] if out else ''}")
    return True


def result(plan, run_dir, img_path):
    """{scene index: motion clip path} once the Kaggle job is done (or {} when it is late, broken or off)."""
    st_path = os.path.join(run_dir, STATE)
    if not os.path.exists(st_path):
        return {}
    st = json.load(open(st_path))
    out_dir = os.path.join(run_dir, "motion")
    if not st.get("fetched"):
        status = ""
        while time.time() - st["pushed"] < WAIT:
            try:
                _, status = _kaggle("kernels", "status", st["kernel"])
            except Exception as e:  # noqa: BLE001
                status = str(e)
            s = status.lower()
            if "complete" in s or "error" in s or "cancel" in s:
                break
            time.sleep(30)
        log(f"Kaggle job after {time.time() - st['pushed']:.0f}s: {status[-120:]}")
        if "complete" in status.lower():
            os.makedirs(out_dir, exist_ok=True)
            try:
                _kaggle("kernels", "output", st["kernel"], "-p", out_dir, timeout=600)
            except Exception as e:  # noqa: BLE001
                log(f"fetching the clips failed: {str(e)[:160]}")
        st["fetched"] = True
        st["status"] = status[-200:]
        json.dump(st, open(st_path, "w"), indent=1)
        done = os.path.join(out_dir, "done.json")
        if os.path.exists(done):
            d = json.load(open(done))
            log(f"Kaggle made {len(d.get('done', []))} clips in {d.get('secs')}s on {d.get('gpu')}; "
                f"not made: {sorted(d.get('failed', {}))}" + (f"; fatal: {d['fatal'][-300:]}" if d.get("fatal") else ""))
    clips = {}
    for i in range(len(plan["scenes"])):
        clip = os.path.join(out_dir, f"scene_{i:02d}.mp4")
        if not os.path.exists(clip) or os.path.getsize(clip) < 10_000:
            continue
        if st["sent"].get(str(i)) != (_sha(img_path(i)) if os.path.exists(img_path(i)) else None):
            continue                                   # the picture was redrawn after the clip was made
        clips[i] = clip
    if clips:
        log(f"moving scenes: {sorted(clips)}")
    return clips
