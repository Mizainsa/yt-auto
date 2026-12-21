"""Motion quality test (owner, 2026-12-21: «اريد نفس الجودة... مفتوحه المصدر مجانية»): two scenes in the style of the
reel he sent (a 3D toddler spoiling her mother's things), drawn by Z-Image on ModelScope at 720x1280 and moved by
Wan2.2-I2V-A14B on Kaggle's free T4 x2 (tools/motion_test_kernel.py). Publishes nothing: the stills, the raw clips
and the finished 1080x1920 clips go to MT_OUT, which the workflow keeps for one day.
"""
import base64, io, json, os, subprocess, sys, tempfile, time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "pipeline"))
import short  # noqa: E402

OUT = os.environ.get("MT_OUT", "mt_out")
KERNEL = "wondervault/ranked-motion-test"
BUDGET = 5.5 * 3600
STYLE = ("3D animated movie still, Pixar-style high quality CGI render, soft global illumination, rich detail, "
         "shallow depth of field, vertical frame, ")
GIRL = ("a cute chubby 3-year-old toddler girl with big round brown eyes, curly light-brown hair in two puffy "
        "pigtails with yellow bows, wearing a mint green romper")
SCENES = [
    {"img": STYLE + GIRL + ", kneeling on a soft cream bedroom carpet and carefully pouring a small bottle of "
                           "glittery pink nail polish into her mother's white high-heel shoe, tongue out in "
                           "concentration, warm morning light from the window, cozy bedroom",
     "move": "the toddler slowly tilts the bottle and shiny pink glitter polish pours into the white shoe, then she "
             "giggles and looks up with a guilty smile, natural gentle motion, the camera slowly pushes in, "
             "Pixar-style 3D animation, smooth motion, the same girl and the same room"},
    {"img": STYLE + "a young mother with a brown hair bun and a cream sweater standing in a bedroom doorway, hands on "
                    "her hips, surprised face, and " + GIRL + " sitting on the carpet holding a small bottle, pink "
                    "glitter spilled over a pair of white high-heel shoes, warm light, cozy bedroom",
     "move": "the mother gasps and puts a hand on her cheek, the toddler hides the bottle behind her back and smiles "
             "sweetly, natural gentle motion, the camera holds still, Pixar-style 3D animation, smooth motion, the "
             "same people and the same room"},
]


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def kaggle(*args, timeout=600):
    r = subprocess.run(["kaggle", *args], capture_output=True, text=True, timeout=timeout)
    return r.returncode, (r.stdout + r.stderr).strip()


def main():
    os.makedirs(OUT, exist_ok=True)
    short.IMG_W, short.IMG_H = 720, 1280
    jobs = []
    for i, sc in enumerate(SCENES):
        t = time.time()
        prev = os.path.join(os.environ.get("MT_STILLS", ""), f"still_{i:02d}.png")
        if os.environ.get("MT_STILLS") and os.path.exists(prev):     # the stills of an earlier test run
            from PIL import Image
            img = Image.open(prev).convert("RGB")
        else:
            img = short.ms_draw(sc["img"], 777 + i)
        img.save(os.path.join(OUT, f"still_{i:02d}.png"))
        b = io.BytesIO()
        img.save(b, "JPEG", quality=95)
        jobs.append({"i": i, "prompt": sc["move"], "img": base64.b64encode(b.getvalue()).decode()})
        log(f"still {i}: {img.size} in {time.time() - t:.0f}s")
    body = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "motion_test_kernel.py"),
                encoding="utf-8").read()
    with tempfile.TemporaryDirectory() as d:
        open(os.path.join(d, "motion.py"), "w", encoding="utf-8").write(
            f"JOBS = {json.dumps(jobs)}\nBUDGET = {BUDGET}\n" + body)
        json.dump({"id": KERNEL, "title": "ranked-motion-test", "code_file": "motion.py", "language": "python",
                   "kernel_type": "script", "is_private": True, "enable_gpu": True, "enable_internet": True,
                   "machine_shape": "NvidiaTeslaT4", "dataset_sources": [], "competition_sources": [],
                   "kernel_sources": [], "model_sources": []}, open(os.path.join(d, "kernel-metadata.json"), "w"))
        code, out = kaggle("kernels", "push", "-p", d, "--accelerator", "NvidiaTeslaT4")
    log(f"push: {code} {out[-300:]}")
    if code != 0 or "error" in out.lower():
        raise SystemExit("Kaggle push failed")
    t0 = time.time()
    status = ""
    while time.time() - t0 < BUDGET + 1800:
        time.sleep(60)
        _, status = kaggle("kernels", "status", KERNEL, timeout=120)
        s = status.lower()
        if "complete" in s or "error" in s or "cancel" in s:
            break
    log(f"Kaggle after {time.time() - t0:.0f}s: {status[-200:]}")
    raw = os.path.join(OUT, "raw")
    os.makedirs(raw, exist_ok=True)
    kaggle("kernels", "output", KERNEL, "-p", raw, timeout=900)
    done = os.path.join(raw, "done.json")
    if os.path.exists(done):
        log("done.json: " + open(done).read()[:3000])
    for name in sorted(os.listdir(raw)):
        if not name.startswith(("clip_", "up_")) or not name.endswith(".mp4"):
            continue
        if name.startswith("clip_") and os.path.exists(os.path.join(raw, name.replace("clip_", "up_"))):
            continue                                   # the upscaled clip is finished instead of the raw one
        src = os.path.join(raw, name)
        dst = os.path.join(OUT, "final_" + name.split("_", 1)[1])
        vf = ("minterpolate=fps=32:mi_mode=mci:mc_mode=aobmc:me_mode=bidir:vsbmc=1,"
              "scale=1080:1920:flags=lanczos,format=yuv420p")
        r = subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", src, "-vf", vf, "-c:v", "libx264", "-preset", "slow",
                            "-crf", "16", dst], capture_output=True, text=True)
        log(f"{name} -> {os.path.basename(dst)}: {'ok' if r.returncode == 0 else r.stderr[-300:]}")


if __name__ == "__main__":
    main()
