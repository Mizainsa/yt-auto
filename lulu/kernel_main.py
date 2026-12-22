# Body of the Lulu motion job on Kaggle (free T4 x2). lulu/make.py puts JOBS, BUDGET and WORKER (the text of
# lulu/kernel_worker.py) in front of it. Each step runs in a fresh Python process (see kernel_worker.py).
# Writes /kaggle/working/up_NN.mp4 per scene and done.json (per clip: seconds, size, errors).
import json, os, subprocess, sys, time
T0 = time.time()
OUT, TMP = "/kaggle/working", "/kaggle/tmp"
os.makedirs(TMP, exist_ok=True)
state = {"clips": {}, "failed": {}}


def save():
    state["secs"] = round(time.time() - T0)
    json.dump(state, open(os.path.join(OUT, "done.json"), "w"), indent=1)


def step(args, timeout):
    r = subprocess.run([sys.executable, os.path.join(TMP, "worker.py"), *args], capture_output=True, text=True,
                       timeout=timeout)
    return r.returncode, (r.stdout + r.stderr)[-1500:]


subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-U", "diffusers", "transformers", "accelerate", "ftfy",
                "gguf", "peft", "imageio", "imageio-ffmpeg", "spandrel"], check=False)
json.dump(JOBS, open(os.path.join(TMP, "jobs.json"), "w"))
open(os.path.join(TMP, "worker.py"), "w", encoding="utf-8").write(WORKER)
code, tail = step(["encode"], 3600)
state["encoded_s"] = round(time.time() - T0)
if code != 0:
    state["fatal"] = "text encoder: " + tail
    save()
    raise SystemExit(0)
save()
for job in JOBS:
    i = job["i"]
    if time.time() - T0 > BUDGET:
        state["failed"][str(i)] = "time budget"
        continue
    try:
        code, tail = step(["clip", str(i)], 3600)
    except subprocess.TimeoutExpired:
        code, tail = -1, "over one hour"
    res_path = os.path.join(TMP, f"clip_{i:02d}.json")
    res = json.load(open(res_path)) if os.path.exists(res_path) else {}
    if res.get("ok") and any(os.path.exists(os.path.join(OUT, f"{p}_{i:02d}.mp4")) for p in ("up", "clip")):
        state["clips"][str(i)] = res
    else:
        state["failed"][str(i)] = {"exit": code, "result": res, "log": tail}
    save()
save()
