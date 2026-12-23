"""GPU helper for the separate channel Lulu's Little Mischief (repository Mizainsa/lulu-shorts).

Owner's decision 2026-12-22: that channel may use this account's Kaggle GPU (Kaggle allows one account per person,
so the channel's own Kaggle account cannot get a GPU). Nothing of this channel's engine is used or changed here.

Every run (.github/workflows/lulu-gpu.yml):
  1. reads the job the Lulu engine left in Mizainsa/lulu-shorts (public branch state, pending.json),
  2. pushes it to the Kaggle kernel wondervault/lulu-motion with the Lulu engine's own GPU code (engine/kernel_*.py),
  3. when Kaggle has finished, puts the pictures and clips on this repository's branch lulu-gpu (manifest.json +
     files), where the Lulu engine picks them up.
Writes the branch content to GPU_OUT; the workflow force-pushes that folder as the lulu-gpu branch.
"""
import json, os, shutil, subprocess, tempfile, time, urllib.error, urllib.request

LULU_RAW = "https://raw.githubusercontent.com/Mizainsa/lulu-shorts/"
OWN_RAW = "https://raw.githubusercontent.com/Mizainsa/yt-auto/lulu-gpu/"
KERNEL = "wondervault/lulu-motion"
BUDGET = 4.0 * 3600
GIVE_UP_HOURS = 12        # Kaggle stops a kernel after 12 h: a job still "running" by then is pushed again
OUT = os.environ.get("GPU_OUT", "gpu_out")


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def get(url, binary=False):
    try:
        with urllib.request.urlopen(url + ("&" if "?" in url else "?") + f"t={int(time.time())}", timeout=120) as r:
            data = r.read()
            return data if binary else data.decode("utf-8")
    except urllib.error.HTTPError as e:
        if e.code == 404:
            return None
        raise


def own_manifest():
    """This helper's own manifest straight from the GitHub API (no CDN cache, so a running Kaggle job is never
    pushed twice); raw file as a fallback."""
    token = os.environ.get("GH_TOKEN")
    if token:
        req = urllib.request.Request(
            "https://api.github.com/repos/Mizainsa/yt-auto/contents/manifest.json?ref=lulu-gpu",
            headers={"Authorization": f"Bearer {token}", "Accept": "application/vnd.github.raw"})
        try:
            with urllib.request.urlopen(req, timeout=60) as r:
                return r.read().decode("utf-8")
        except urllib.error.HTTPError as e:
            if e.code == 404:
                return None
            log(f"manifest via API: {e.code}; raw file instead")
        except Exception as e:  # noqa: BLE001
            log(f"manifest via API: {e}; raw file instead")
    return get(OWN_RAW + "manifest.json")


def kaggle(*args, timeout=600):
    r = subprocess.run(["kaggle", *args], capture_output=True, text=True, timeout=timeout)
    return r.returncode, (r.stdout + r.stderr).strip()


def status():
    _, out = kaggle("kernels", "status", KERNEL, timeout=120)
    s = out.lower()
    for word in ("complete", "error", "cancel", "running", "queued"):
        if word in s:
            return word, out[-200:]
    return "unknown", out[-200:]


def push(jobs):
    body = get(LULU_RAW + "main/engine/kernel_main.py")
    worker = get(LULU_RAW + "main/engine/kernel_worker.py")
    if not body or not worker:
        raise SystemExit("the Lulu engine's GPU code could not be read")
    with tempfile.TemporaryDirectory() as d:
        open(os.path.join(d, "job.py"), "w", encoding="utf-8").write(
            f"JOBS = {json.dumps(jobs)}\nBUDGET = {BUDGET}\nWORKER = {json.dumps(worker)}\n" + body)
        json.dump({"id": KERNEL, "title": KERNEL.split("/")[1], "code_file": "job.py", "language": "python",
                   "kernel_type": "script", "is_private": True, "enable_gpu": True, "enable_internet": True,
                   "machine_shape": "NvidiaTeslaT4", "dataset_sources": [], "competition_sources": [],
                   "kernel_sources": [], "model_sources": []}, open(os.path.join(d, "kernel-metadata.json"), "w"))
        code, out = kaggle("kernels", "push", "-p", d, "--accelerator", "NvidiaTeslaT4")
    log(f"kaggle push: {code} {out[-300:]}")
    if code != 0 or "error" in out.lower():
        raise RuntimeError(f"Kaggle push failed: {out[-400:]}")


def write(manifest, files_from=None):
    os.makedirs(OUT, exist_ok=True)
    if files_from:
        for name in os.listdir(files_from):
            if name.endswith((".png", ".mp4")) or name == "done.json":
                shutil.copy(os.path.join(files_from, name), os.path.join(OUT, name))
    manifest["at"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    json.dump(manifest, open(os.path.join(OUT, "manifest.json"), "w"), indent=1)
    open(os.path.join(OUT, "PUBLISH"), "w").write("1")
    log("manifest: " + json.dumps(manifest)[:500])


def main():
    raw = get(LULU_RAW + "state/pending.json")
    if not raw:
        log("no Lulu job waiting")
        return
    pending = json.loads(raw)
    key = f"{pending['id']}#{pending.get('attempt', 1)}"
    mraw = own_manifest()
    manifest = json.loads(mraw) if mraw else {}
    if manifest.get("key") != key:
        push(pending["jobs"])
        write({"key": key, "status": "pushed", "pushed": time.time()})
        return
    if manifest.get("status") != "pushed":
        log(f"job {key} already {manifest.get('status')}")
        return
    st, text = status()
    age = (time.time() - manifest.get("pushed", time.time())) / 3600
    log(f"kaggle {st} after {age:.1f} h: {text}")
    if st in ("running", "queued"):
        if age > GIVE_UP_HOURS:
            push(pending["jobs"])
            write({"key": key, "status": "pushed", "pushed": time.time(), "note": f"pushed again after {age:.0f} h"})
        return
    if st == "unknown":
        return
    d = tempfile.mkdtemp()
    try:
        code, out = kaggle("kernels", "output", KERNEL, "-p", d, timeout=1500)
    except subprocess.TimeoutExpired:
        code, out = 1, "download timed out"
    if code != 0:
        log(f"kaggle output: {out[-300:]}")
        if age < GIVE_UP_HOURS:          # a failed download is tried again on the next run, not handed back half
            log("download failed: the next run tries again")
            return
    done = json.load(open(os.path.join(d, "done.json"))) if os.path.exists(os.path.join(d, "done.json")) else {}
    write({"key": key, "status": "done", "kaggle": st, "secs": done.get("secs"), "drawn": done.get("drawn", []),
           "clips": sorted(done.get("clips", {})), "failed": json.dumps(done.get("failed", {}))[:1500],
           "files": sorted(n for n in os.listdir(d) if n.endswith((".png", ".mp4")))}, d)


if __name__ == "__main__":
    main()
