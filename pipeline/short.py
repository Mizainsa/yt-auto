#!/usr/bin/env python3
"""رانكد — builds one vertical Short on a Kaggle GPU session (T4 x2).

Stages (each one skips work whose output already exists, so a crashed run resumes):
  images  Z-Image-Turbo, one worker per GPU (claim files); with no GPU the same model through ModelScope,
          and Cloudflare (FLUX.2 klein) when ModelScope is used up.
  voice   Saudi-dialect TTS with commercial licences only. Candidates are tested on three
          lines, scored by Whisper character error rate (pronunciation), the best one voices
          every line. NAMAA-Saudi-TTS (MIT, Chatterbox) and Fasee7-Najdi (Apache-2.0, VoxCPM2+LoRA).
  align   Whisper word timestamps for every line, mapped onto the script words.
  render  per-scene clips with varied camera motion, word-by-word pop-in captions synced to
          the voice (current word highlighted), loudness-normalised audio, one final mp4.

    python short.py images-bg      # start the GPU0 image worker in the background
    python short.py voice          # voice test + all lines (GPU1)
    python short.py build          # finish images (GPU1 joins), align, render
    python short.py all            # everything in order
"""
import difflib
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import time
import unicodedata
import urllib.request

RUN = os.environ.get("RUN_DIR", "/kaggle/working/run")
VENVS = os.environ.get("VENV_DIR", "/tmp/venvs")
MODEL = "Tongyi-MAI/Z-Image-Turbo"
W, H, FPS = 1080, 1920, 30
IMG_W, IMG_H = 1024, 1792      # sharper pictures (owner, 2026-12-19: was 640x1136 stretched to 1080x1920)
GAP = 0.22                    # silence after each line, seconds
CAP_Y = 260                   # top of the caption block (name tag + words) on the 1080x1920 frame: a band in the
                              # upper part, above the characters' heads and below the Shorts top icons
HEAD_MIN = 0.40               # the white face of a character must start below this share of the picture height
                              # (its cap or hijab then stays under the caption band)
IMG_TRIES = 3                 # pictures drawn per scene at most until the caption band is clear
CAP_MAX_W = 820               # keep clear of the Shorts side buttons
CAPTIONS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "captions")   # Remotion project
ASSETS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "assets")   # free sounds (CC0) and 3D emoji (MIT)
PUNCH = os.environ.get("PUNCH", "0") != "0"   # punch-in zoom, shake and a 3D emoji on the punchline
EMOJI_FOR = {"boom": "shock", "fail": "skull", "ding": "smirk", "dun": "flushed"}   # by the punchline's sound
# Pictures are RGB: convert them to video with the HD (BT.709) colour matrix and say so in the file, or YouTube
# reads the colours with the wrong matrix and they shift.
TO_709 = "scale=out_color_matrix=bt709:out_range=tv"
COLOR_TAGS = ["-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709", "-color_range", "tv"]
NODE_DIR = os.environ.get("NODE_DIR", "/kaggle/tmp/node")
SPEAKER_COLOURS = {"سلطان": "#2EC5FF", "نوف": "#FF5FB2", "الأم": "#B57BFF", "الأب": "#FF4D4D",
                   "الأخ الصغير": "#4ADE80"}   # the colour each one wears
TEST_LINES = (0, 4, 7)        # scenes used to compare voices
MAX_SIZE = 7_300_000          # final file size cap, bytes

# Look chosen by the owner on 2026-12-14: the colourful doodle cartoon (white round characters in bright real places).
STYLE_PREFIX = ("cute 2D cartoon illustration in the channel's own clean doodle style: soft white round body and face "
                "with thick clean black outlines, simple expressive face with dot or round eyes and a big mouth, flat "
                "soft colours, clean vector illustration, modern animated-series look")
STYLE = ("set in a colourful detailed real-world Saudi home place drawn in soft bright illustration, vivid "
         "colours, warm dramatic storytelling mood, vertical frame, the characters stand in the middle and lower part of the "
         "frame with their heads well below the upper third, the upper third is calm plain background wall with no "
         "faces and nothing important, faces away from the right edge and the bottom fifth, no text, no letters, no "
         "speech bubbles, no logos, no watermark, no real video game characters")

# Story Shorts (owner, 2026-12-19): the same doodle characters, dressed for their role and era, in the story's place.
STORY_STYLE_PREFIX = (STYLE_PREFIX + ", every character, kings, old men, grandmothers and every guest or person in the "
                      "background crowd too, is a plain white round "
                      "doodle with only two black dot eyes and a mouth: no human faces, no beards, no moustaches, no "
                      "hair, no skin, each wears the clothes and headwear of his role, place and era")
_HUMAN = re.compile(r"^\s*(an?\s+)?((old|young|elderly|little|small|tall|short|fat|thin|middle-aged)\s+)*"
                    r"(man|woman|boy|girl|person|lady|gentleman)\b\s*", re.I)
_FACE = re.compile(r"\s*\b(with|and|has|having)\s+(a\s+)?((long|short|thick|thin|white|grey|gray|black|brown|"
                   r"curly|neat|bushy|big|small|trimmed|pointed|braided)\s+)*(beard|moustache|mustache|hair|"
                   r"eyebrows|wrinkles|skin|face)\b|\s*\b(bearded|bald|wrinkled|grey-haired|gray-haired|"
                   r"white-haired|dark-skinned|light-skinned)\b", re.I)


def doodle(look):
    """A story character's look as the channel's white doodle: the writer's clothes and items, never a human face."""
    rest = _FACE.sub("", _HUMAN.sub("", str(look))).strip(" ,.;")
    rest = re.sub(r"^(a|an)\s+(plain\s+)?white\s+(round\s+)?doodle\s+character\s*", "", rest, flags=re.I).strip(" ,.;")
    rest = re.sub(r"\s*,(\s*,)+", ",", re.sub(r"^and\s+", "with ", rest, flags=re.I))
    if rest and not re.match(r"^(wearing|in|with|dressed|holding|carrying)\b", rest, re.I):
        rest = "dressed as " + rest
    return ("a plain white round doodle character with two black dot eyes and a mouth, no human face, no beard, "
            "no hair" + (", " + rest if rest else ""))
STORY_STYLE = ("set in the real place and era of the story drawn in soft bright storybook illustration with rich "
               "period details, vivid colours, dramatic storytelling mood, vertical frame, the characters stand in the "
               "middle and lower part of the frame with their heads well below the upper third, the upper third is "
               "calm plain background with no faces and nothing important, faces away from the right edge and the "
               "bottom fifth, no text, no letters, no numbers, no speech bubbles, no logos, no watermark")
NARRATOR = "الراوي"

PLAN = {
    "title": "سلطان ضد نوف في السيزون الجديد",
    "chars": {
        # the five family members drawn with a body shape of their own (owner, 2026-12-21: «طور الشخصيات 60%»)
        "S": "Sultan, a tall thin bean-shaped white cartoon teenage boy with sleepy half-closed eyes, a bright blue "
             "baseball cap worn backwards, a black gaming headset and a bright blue hoodie",
        "N": "Nouf, a short round-bodied white cartoon teenage girl with big sparkly eyes, a bright pink hijab and a "
             "pink dress with little white stars",
        "M": "the mother, a soft pear-shaped white cartoon woman with almond eyes and long eyelashes, a bright purple "
             "hijab and a long black abaya with a purple trim",
        "D": "the father, a tall wide rectangle-shaped white cartoon man with a big round belly, thick black eyebrows, "
             "small round glasses and a neat black moustache, a white thobe and a red-and-white checkered shemagh "
             "with a black agal",
        "B": "the little brother, a tiny egg-shaped white cartoon boy about 7 with huge round eyes, one tuft of black "
             "hair sticking up, a bright green t-shirt and red shorts",
    },
    "scenes": [
        {"speaker": "سلطان", "say": "نوف لا تقربين! أنا في آخر جولة رانكد!",
         "tts": "نوف لا تقربين! أنا في آخر جولة رانكد!",
         "img": "{S} sitting on the floor of his messy bedroom gripping a game controller, staring wide-eyed at a "
                "glowing TV screen, sweating, intense focused face", "motion": "push in"},
        {"speaker": "نوف", "say": "سلطان صار لك ست ساعات، أمي تقول تعال تعشى.",
         "tts": "سلطان صار لك ست ساعات، أمي تقول تعال تعشّى.",
         "img": "{N} standing in the bedroom doorway with arms crossed and a sarcastic smile, warm evening light",
         "motion": "pan left"},
        {"speaker": "سلطان", "say": "قولي لها دقيقتين بس… الفوز قدامي!",
         "tts": "قولي لها دقيقتين بس… الفوز قدامي!",
         "img": "{S} waving one hand without looking away from the glowing TV, mouth wide open shouting",
         "motion": "pull out"},
        {"speaker": "نوف", "say": "الدقيقتين حقتك أمس خلصت الصبح.",
         "tts": "الدقيقتين حقتك أمس خلصت الصبح.",
         "img": "{N} laughing and pointing at {S} on a living-room sofa, a big TV glowing with abstract colours",
         "motion": "push in"},
    ],
}


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def p(name):
    return os.path.join(RUN, name)


def img_path(i):
    return p(f"img_{i:02d}.png")


def wav_path(i):
    return p(f"say_{i:02d}.wav")


def load_plan():
    return json.load(open(p("plan.json"), encoding="utf-8"))


MONEY = re.compile(r"\b(money|cash|banknotes?|bills?|notes|currency|dollars?|wallet full)\b", re.I)


def scene_prompt(plan, scene):
    chars = plan.get("chars") or PLAN["chars"]
    visual = re.sub(r"\{([A-Z])\}", lambda m: chars.get(m.group(1), m.group(1)), scene["img"])
    visual = re.sub(r"\b(US |american )?dollars?\b|\$", "Saudi riyals", visual, flags=re.I)
    if MONEY.search(visual):   # the image model draws dollars unless the riyal is spelled out
        visual += (", the money is Saudi riyal banknotes (green 100-riyal and purple 500-riyal notes with Arabic "
                   "calligraphy), no US dollars, no dollar signs")
    if plan.get("outfit"):                                    # the day's clothes (calendar_sa.outfit)
        visual += f", {plan['outfit']}"
    extra = os.environ.get("EXTRA_PROMPT", "").strip()      # set by run_daily.py when it redraws broken scenes
    return f"{plan.get('style_prefix', STYLE_PREFIX)}, {visual}, {plan.get('style', STYLE)}" + (f", {extra}" if extra else "")


def seed_of(k, i):
    """Seed of draw k of scene i; SEED_SHIFT gives a redrawn scene new seeds (same seeds = same picture)."""
    return 2000 + 1000 * k + i + int(os.environ.get("SEED_SHIFT", "0") or 0)


def sh(cmd, env=None, log_to=None, check=True, cwd=None):
    if log_to:
        with open(log_to, "a") as f:
            r = subprocess.run(cmd, env=env, stdout=f, stderr=subprocess.STDOUT, cwd=cwd)
        if check and r.returncode != 0:
            tail = open(log_to, encoding="utf-8", errors="replace").read()[-4000:]
            raise RuntimeError(f"failed: {' '.join(cmd[:5])}\n{tail}")
        return r
    r = subprocess.run(cmd, env=env, capture_output=True, text=True, cwd=cwd)
    if check and r.returncode != 0:
        raise RuntimeError(f"failed: {' '.join(cmd[:6])}\n{r.stdout[-2000:]}\n{r.stderr[-3000:]}")
    return r


def ffmpeg():
    return shutil.which("ffmpeg") or "ffmpeg"


def media_duration(path):
    r = subprocess.run([ffmpeg(), "-hide_banner", "-i", path], capture_output=True, text=True)
    m = re.search(r"Duration: (\d+):(\d+):(\d+\.\d+)", r.stderr)
    if not m:
        raise RuntimeError(f"cannot read duration of {path}")
    h, mi, s = m.groups()
    return int(h) * 3600 + int(mi) * 60 + float(s)


def gpu_count():
    try:
        out = subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True).stdout
        return len([ln for ln in out.splitlines() if ln.startswith("GPU")])
    except FileNotFoundError:
        return 0


def alive(pid):
    try:
        os.kill(pid, 0)
        return True
    except (OSError, ValueError):
        return False


# ================================================================== images
def face_top(im):
    """Where the highest white character face starts, as a share of the picture height (1.0: none found).
    The characters are plain white with black outlines; walls and props are coloured, so a row is part of a
    face when more than a tenth of its middle is near-pure white."""
    import numpy as np
    a = np.asarray(im.convert("RGB")).astype(np.int16)
    h, w, _ = a.shape
    mid = a[:, int(w * 0.08):int(w * 0.92)]
    white = (mid.min(axis=2) >= 238) & ((mid.max(axis=2) - mid.min(axis=2)) <= 12)
    rows = np.nonzero(white.mean(axis=1) > 0.10)[0]
    return float(rows[0]) / h if len(rows) else 1.0


def worker(gpu):
    import torch
    from transformers import AutoModel
    from diffusers import ZImagePipeline
    from diffusers.quantizers import PipelineQuantizationConfig

    torch.set_grad_enabled(False)
    plan = load_plan()
    n = len(plan["scenes"])
    order = list(range(n)) if gpu == 0 else list(range(n))[::-1]
    todo = [i for i in order if not os.path.exists(img_path(i))]
    if not todo:
        return
    t0 = time.time()
    # straight onto the GPU: loading on the CPU first spikes ~8 GB of RAM per worker and can kill the kernel
    tenc = AutoModel.from_pretrained(MODEL, subfolder="text_encoder", torch_dtype=torch.float16,
                                     device_map="cuda", low_cpu_mem_usage=True)
    te = ZImagePipeline.from_pretrained(MODEL, transformer=None, vae=None, text_encoder=tenc)
    embs = {i: [t.to(torch.bfloat16) for t in
                te.encode_prompt(scene_prompt(plan, plan["scenes"][i]), device="cuda",
                                 do_classifier_free_guidance=False)[0]] for i in todo}
    del te, tenc
    torch.cuda.empty_cache()
    pq = PipelineQuantizationConfig(   # the DiT overflows in fp16 on T4: 4-bit weights, bf16 compute
        quant_backend="bitsandbytes_4bit",
        quant_kwargs={"load_in_4bit": True, "bnb_4bit_quant_type": "nf4",
                      "bnb_4bit_compute_dtype": torch.bfloat16},
        components_to_quantize=["transformer"])
    zp = ZImagePipeline.from_pretrained(MODEL, text_encoder=None, tokenizer=None,
                                        torch_dtype=torch.bfloat16, quantization_config=pq).to("cuda")
    log(f"gpu{gpu}: models ready in {time.time() - t0:.0f}s")
    for i in todo:
        lock = img_path(i) + ".lock"
        if os.path.exists(img_path(i)):
            continue
        try:
            fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            os.write(fd, str(os.getpid()).encode())
            os.close(fd)
        except FileExistsError:
            continue
        t = time.time()
        best, best_top = None, -1.0
        for k in range(IMG_TRIES):      # redraw while a head reaches the caption band; keep the lowest heads
            im = zp(prompt_embeds=embs[i], num_inference_steps=9, guidance_scale=0.0, width=IMG_W, height=IMG_H,
                    generator=torch.Generator("cpu").manual_seed(seed_of(k, i))).images[0]
            lo, hi = im.convert("L").getextrema()
            if hi - lo < 10:
                continue
            top = face_top(im)
            if top > best_top:
                best, best_top = im, top
            if top >= HEAD_MIN:
                break
        if best is None:
            raise RuntimeError(f"scene {i}: blank image")
        best.save(img_path(i) + ".tmp.png")
        os.replace(img_path(i) + ".tmp.png", img_path(i))
        os.remove(lock)
        note = "" if best_top >= HEAD_MIN else f" (a head still reaches the caption band: face at {best_top:.2f})"
        log(f"gpu{gpu}: scene {i} in {time.time() - t:.0f}s, {k + 1} draw(s), face at {best_top:.2f}{note}")


# ------------------------------------------------------------------ images through free image services (no GPU)
# Chosen on 2026-12-17 after Kaggle's and Colab's GPU queues stopped the channel for a day: ModelScope runs the
# same Z-Image-Turbo model (the same look), and Cloudflare Workers AI (FLUX.2 klein) takes over when ModelScope's
# daily credit is used up or it stops answering. Keys: MODELSCOPE_TOKEN, CF_API_TOKEN, CF_ACCOUNT_ID.
MS_API = "https://api-inference.modelscope.ai/v1"
CF_MODEL = "@cf/black-forest-labs/flux-2-klein-4b"
CF_PREFIX = ("flat vector doodle cartoon, the characters are simple round white blob creatures, not human, no skin, "
             "no nose, no hair, faces are only two small black dot eyes and a mouth, ")
API_WORKERS = 3               # scenes drawn at the same time


def use_api():
    return os.environ.get("IMAGE_ENGINE") == "api" or gpu_count() == 0


class ImageServiceDown(RuntimeError):
    """The service refused this run as a whole (no key, credit used up, key rejected): stop asking it."""


def _image(data):
    import io
    from PIL import Image
    return Image.open(io.BytesIO(data)).convert("RGB")


def ms_draw(prompt, seed):
    import requests
    tok = os.environ.get("MODELSCOPE_TOKEN", "").strip()
    if not tok:
        raise ImageServiceDown("no ModelScope key")
    h = {"Authorization": f"Bearer {tok}", "Content-Type": "application/json"}
    r = requests.post(f"{MS_API}/images/generations", headers={**h, "X-ModelScope-Async-Mode": "true"}, timeout=60,
                      json={"model": MODEL, "prompt": prompt, "size": f"{IMG_W}x{IMG_H}", "seed": seed})
    if r.status_code in (401, 402, 403, 429):
        raise ImageServiceDown(f"ModelScope {r.status_code}: {r.text[:200]}")
    r.raise_for_status()
    tid = r.json().get("task_id")
    if not tid:
        raise RuntimeError(f"ModelScope gave no task: {r.text[:200]}")
    t0 = time.time()
    while time.time() - t0 < 300:
        time.sleep(4)
        q = requests.get(f"{MS_API}/tasks/{tid}", headers={**h, "X-ModelScope-Task-Type": "image_generation"},
                         timeout=60)
        if q.status_code in (401, 402, 403, 429):
            raise ImageServiceDown(f"ModelScope {q.status_code}: {q.text[:200]}")
        q.raise_for_status()
        d = q.json()
        if d.get("task_status") == "SUCCEED" and d.get("output_images"):
            g = requests.get(d["output_images"][0], timeout=120)
            g.raise_for_status()
            return _image(g.content)
        if d.get("task_status") == "FAILED":
            raise RuntimeError(f"ModelScope task failed: {json.dumps(d, ensure_ascii=False)[:200]}")
    raise RuntimeError("ModelScope task took over 5 minutes")


def cf_draw(prompt, seed):
    import base64
    import requests
    tok, acc = os.environ.get("CF_API_TOKEN", "").strip(), os.environ.get("CF_ACCOUNT_ID", "").strip()
    if not tok or not acc:
        raise ImageServiceDown("no Cloudflare key")
    r = requests.post(f"https://api.cloudflare.com/client/v4/accounts/{acc}/ai/run/{CF_MODEL}",
                      headers={"Authorization": f"Bearer {tok}"}, timeout=180,
                      files={"prompt": (None, (CF_PREFIX + prompt)[:2048]), "width": (None, str(IMG_W)),
                             "height": (None, str(IMG_H)), "seed": (None, str(seed))})
    if r.status_code in (401, 403, 429) or (r.status_code >= 400 and "allocation" in r.text.lower()):
        raise ImageServiceDown(f"Cloudflare {r.status_code}: {r.text[:200]}")
    r.raise_for_status()
    img = (r.json().get("result") or {}).get("image")
    if not img:
        raise RuntimeError(f"Cloudflare gave no picture: {r.text[:200]}")
    return _image(base64.b64decode(img))


def api_images():
    import threading
    from concurrent.futures import ThreadPoolExecutor
    from PIL import ImageOps
    plan = load_plan()
    n = len(plan["scenes"])
    todo = [i for i in range(n) if not os.path.exists(img_path(i))]
    if not todo:
        return
    down, used, lock = {}, {}, threading.Lock()

    def draw(prompt, seed):
        for name, fn in (("modelscope", ms_draw), ("cloudflare", cf_draw)):
            if name in down:
                continue
            for attempt in (1, 2):
                try:
                    return name, fn(prompt, seed)
                except ImageServiceDown as e:
                    with lock:
                        if name not in down:
                            down[name] = str(e)
                            log(f"images: {name} stopped for this run: {e}")
                    break
                except Exception as e:  # noqa: BLE001  (busy or slow: one more try, then the other service)
                    log(f"images: {name} draw failed ({attempt}/2): {str(e)[:200]}")
                    time.sleep(8)
        raise RuntimeError("no_images: " + ("; ".join(f"{k}: {v}" for k, v in down.items())
                                            or "both image services failed"))

    def scene(i):
        prompt = scene_prompt(plan, plan["scenes"][i])
        t, best, best_top, src, k = time.time(), None, -1.0, None, 0
        for k in range(IMG_TRIES):      # redraw while a head reaches the caption band; keep the lowest heads
            name, im = draw(prompt, seed_of(k, i))
            if im.size != (IMG_W, IMG_H):
                im = ImageOps.fit(im, (IMG_W, IMG_H))
            lo, hi = im.convert("L").getextrema()
            if hi - lo < 10:
                continue
            top = face_top(im)
            if top > best_top:
                best, best_top, src = im, top, name
            if top >= HEAD_MIN:
                break
        if best is None:
            raise RuntimeError(f"scene {i}: blank image")
        best.save(img_path(i) + ".tmp.png")
        os.replace(img_path(i) + ".tmp.png", img_path(i))
        with lock:
            used[i] = src
        note = "" if best_top >= HEAD_MIN else f" (a head still reaches the caption band: face at {best_top:.2f})"
        log(f"images: scene {i} in {time.time() - t:.0f}s from {src}, {k + 1} draw(s), face at {best_top:.2f}{note}")

    with ThreadPoolExecutor(API_WORKERS) as ex:
        list(ex.map(scene, todo))
    old = json.load(open(p("images.json"), encoding="utf-8")) if os.path.exists(p("images.json")) else {}
    old.setdefault("scenes", {}).update({str(k): v for k, v in used.items()})
    old["stopped"] = {**old.get("stopped", {}), **down}
    json.dump(old, open(p("images.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    counts = {s: list(old["scenes"].values()).count(s) for s in set(old["scenes"].values())}
    log(f"images ready through the image services: {counts}")


def start_worker(gpu):
    pidf = p(f"worker{gpu}.pid")
    if os.path.exists(pidf) and alive(int(open(pidf).read() or 0)):
        return int(open(pidf).read())
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": str(gpu)}
    out = open(p(f"worker{gpu}.log"), "a")
    pr = subprocess.Popen([sys.executable, os.path.abspath(__file__), "worker", str(gpu)], env=env,
                          stdout=out, stderr=subprocess.STDOUT, start_new_session=True)
    open(pidf, "w").write(str(pr.pid))
    log(f"image worker started on GPU{gpu} (pid {pr.pid})")
    return pr.pid


def finish_images():
    plan = load_plan()
    n = len(plan["scenes"])
    missing = lambda: [i for i in range(n) if not os.path.exists(img_path(i))]  # noqa: E731
    if not missing():
        return
    if use_api():
        api_images()
        return
    pids = [start_worker(g) for g in range(min(2, gpu_count()))]
    while missing():
        if not any(alive(x) for x in pids):
            for i in missing():           # a worker died: free its claims and say why
                if os.path.exists(img_path(i) + ".lock"):
                    os.remove(img_path(i) + ".lock")
            tails = "".join(open(p(f"worker{g}.log"), errors="replace").read()[-2500:] for g in range(len(pids)))
            raise RuntimeError(f"image workers stopped with scenes {missing()} missing:\n{tails}")
        time.sleep(10)
    log("images ready")


# ================================================================== proofread
DICT_URL = "https://raw.githubusercontent.com/LibreOffice/dictionaries/master/ar/"
# Correct Saudi colloquial words that an MSA dictionary does not know (checked after clitics are removed).
DIALECT = set("""
مو مب وش ليش كذا عشان وين شلون زين مره مرة حيل يبي تبي ابي أبي نبي يبون تبون الحين توه بعدين شي شوي
واجد يشوف تشوف اشوف أشوف نشوف يشوفون تشوفه يسوي تسوي اسوي أسوي سوى سوّى سووا سوّوا يصير صار خل خلّ خلني
خليني خلك يخلي تخليك وحده وحدة ينصدم انصدم تنصدم وينصدم يوجع يوجعك يوجعه فلوس فلوسي فلوسك فلوسه جوال
كاش الكاش غدا عشا ترا ترى طيب اجل أجل ايه إيه ماني مافي هذي ذي اللي هالشهر هالحين هالشي زعلان يمديك يمدي احس
أحس تحس يحس علمني علّمني قدام ورا تدري ادري أدري يدري ودي وده عاد مرره كيذا يعني بس ياخي يارجال
شايل شايله شايلين قروب القروب سالفة السالفة سوالف هوشة هوشه تهاوش يتهاوشون مهاوشة طقطقة يطقطق زعل يزعل
مزعل كشخة كشخه يكشخ طفشان طفش يطفش رهيب رهيبة خلاص يلا يالله هالحين هالسالفة وشو ايش إيش منو مين
تبغى ابغى أبغى يبغى نبغى ابا أبا يبا تبا نبا عيال العيال ولد بنية خوي خويي اخوياي أخوياي ربعي الربع
فلوسه فلوسنا مخبا مخباه جيبه سيارتي دوام الدوام مشوار مشاوير بقالة البقالة سوبرماركت كوفي الكوفي مطعم
الفاتورة فاتورة يدفعها ادفع أدفع ندفع تدفع يدفع دفعت حسابي حسابك الحساب يحاسب نحاسب قطة القطة
""".split())
# Words outside the channel dialect (white Saudi matching the Najdi voice): Egyptian, Levantine, Hijazi-only forms
NON_SAUDI = {"ليه", "إيه", "ايه", "ازاي", "إزاي", "كده", "كدا", "دلوقتي", "عايز", "عاوز", "بتاع", "بدي", "هلأ",
             "شو", "منيح", "كتير", "هيك", "إمبارح", "النهارده"}
COMMON_ERRORS = {"ذالك": "ذلك", "هاذا": "هذا", "هاذه": "هذه", "لاكن": "لكن", "هاكذا": "هكذا", "شيئ": "شيء",
                 "مسؤل": "مسؤول", "انشاء الله": "إن شاء الله", "إنشاء الله": "إن شاء الله", "إلي": "إلى",
                 "الى": "إلى", "حتا": "حتى", "متا": "متى"}
WASL = re.compile(r"^[وفبل]?(?:ال)?إ(?:ست|نت|جت|خت|بت|فت|قت|لت|مت|نف|عت|رت|ضط|صط|طل)")
PREFIXES = ("وبال", "وال", "بال", "فال", "كال", "لل", "ال", "و", "ف", "ب", "ل", "ك")
SUFFIXES = ("كم", "هم", "ها", "نا", "ني", "ك", "ه", "ي")


# Words that read two ways without tashkeel (e.g. تِصرف = spend / تصرّف = act); the voice text must vowel them.
HOMOGRAPHS = set("""
تصرف يصرف نصرف اصرف ضعف علم عمل حرم غدا ملك قدر حمل جد بر شعر ذهب سكر عقد كتب قبل
""".split())


def strip_clitics(w):
    for pre in ("وبال", "وال", "بال", "فال", "كال", "لل", "ال", "و", "ف", "ب", "ل", "ك"):
        if w.startswith(pre) and len(w) - len(pre) >= 2 and w[len(pre):] in HOMOGRAPHS:
            return w[len(pre):]
    return w


def proofread(plan):
    """Spell-check every caption word; any unknown word stops the build before voicing."""
    from spylls.hunspell import Dictionary

    ddir = p("dict")
    os.makedirs(ddir, exist_ok=True)
    for ext in ("aff", "dic"):
        f = os.path.join(ddir, f"ar.{ext}")
        if not os.path.exists(f):
            urllib.request.urlretrieve(DICT_URL + f"ar.{ext}", f)
    d = Dictionary.from_files(os.path.join(ddir, "ar"))

    approved = set(plan.get("dialect_ok", []))   # words the brain confirmed as correct Saudi colloquial

    def known(w):
        if w in approved or d.lookup(w) or w in DIALECT:
            return True
        for pre in PREFIXES:
            if w.startswith(pre) and len(w) - len(pre) >= 2:
                stem = w[len(pre):]
                if stem in DIALECT or d.lookup(stem):
                    return True
                for suf in SUFFIXES:
                    if stem.endswith(suf) and stem[:-len(suf)] in DIALECT:
                        return True
        for suf in SUFFIXES:
            if w.endswith(suf) and w[:-len(suf)] in DIALECT:
                return True
        return False

    issues = []
    texts = [("title", plan.get("title", ""))] + [(f"scene {i + 1}", s["say"]) for i, s in enumerate(plan["scenes"])]
    for where, text in texts:
        for wrong, right in COMMON_ERRORS.items():
            if re.search(rf"(?<![\w]){wrong}(?![\w])", text):
                issues.append({"where": where, "word": wrong, "fix": right, "kind": "hard"})
        for raw in re.findall("[\u0621-\u063A\u0640-\u065F\u0670-\u06D3]+", text):
            w = _DIAC.sub("", raw)
            if w in NON_SAUDI:
                issues.append({"where": where, "word": w, "kind": "hard",
                               "fix": "خارج لهجة القناة (سعودية بيضاء تناسب الصوت النجدي): استخدم ليش، وش، كذا، الحين، أبي"})
            elif WASL.match(w) and not d.lookup(w) and d.lookup(w.replace("إ", "ا", 1)):
                # only when the dictionary rejects the hamza form and accepts the plain alef
                # (إنتاج / إنفاق are form-IV nouns and keep their hamza)
                issues.append({"where": where, "word": w, "fix": "همزة وصل: بدون همزة على الألف", "kind": "hard"})
            elif not known(w):
                issues.append({"where": where, "word": w, "fix": " / ".join(list(d.suggest(w))[:3]), "kind": "unknown"})
    for i, sc in enumerate(plan["scenes"]):   # words with two readings must carry tashkeel in the voice text
        spoken = sc.get("tts", sc["say"])
        for raw in re.findall("[\u0621-\u063A\u0640-\u065F\u0670-\u06D3]+", spoken):
            bare = _DIAC.sub("", raw)
            if strip_clitics(bare) in HOMOGRAPHS and raw == bare:
                issues.append({"where": f"scene {i + 1} (voice)", "word": bare, "kind": "hard",
                               "fix": "كلمة بأكثر من قراءة: ضع التشكيل في نص الصوت أو غيّر الكلمة"})
    seen, uniq = set(), []
    for x in issues:
        if (x["where"], x["word"]) not in seen:
            seen.add((x["where"], x["word"]))
            uniq.append(x)
    issues = uniq
    json.dump({"issues": issues}, open(p("proofread.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    if issues:
        err = RuntimeError("spelling check failed:\n" + "\n".join(f"{x['where']}: {x['word']} -> {x['fix']}" for x in issues))
        err.issues = issues
        raise err
    log(f"spelling check passed ({sum(len(t.split()) for _, t in texts)} words)")


# ================================================================== voice
CB_SCRIPT = r'''
import json, sys, torch, torchaudio as ta
from huggingface_hub import snapshot_download
from safetensors.torch import load_file
from chatterbox import mtl_tts
job = json.load(open(sys.argv[1], encoding="utf-8"))
torch.set_grad_enabled(False)
d = snapshot_download(repo_id="NAMAA-Space/NAMAA-Saudi-TTS", repo_type="model")
m = mtl_tts.ChatterboxMultilingualTTS.from_pretrained(device="cuda")
m.t3.load_state_dict(load_file(f"{d}/t3_mtl23ls_v2.safetensors", device="cuda"))
m.t3.to("cuda").eval()
for it in job["items"]:
    kw = {"language_id": "ar", "exaggeration": job.get("exaggeration", 0.55), "cfg_weight": job.get("cfg", 0.5)}
    if job.get("ref"):
        kw["audio_prompt_path"] = job["ref"]
    torch.manual_seed(job.get("seed", 7))
    wav = m.generate(it["text"], **kw)
    ta.save(it["out"], wav.cpu(), m.sr)
    print("ok", it["out"], flush=True)
'''

VOX_SCRIPT = r'''
import dataclasses, inspect, json, os, sys, torch, soundfile as sf
from huggingface_hub import snapshot_download
from voxcpm import VoxCPM
try:
    from voxcpm.model.voxcpm import LoRAConfig
except ImportError:
    from voxcpm.modules.layers.lora import LoRAConfig
job = json.load(open(sys.argv[1], encoding="utf-8"))
torch.set_grad_enabled(False)
d = snapshot_download("Wittify/Fasee7-Najdi-Small", allow_patterns=["*.json", "*.safetensors", "*.wav"])
info = json.load(open(os.path.join(d, "lora_config.json")))
cfg = info.get("lora_config", info)
if dataclasses.is_dataclass(LoRAConfig):
    names = {f.name for f in dataclasses.fields(LoRAConfig)}
else:
    names = set(getattr(LoRAConfig, "model_fields", {}) or inspect.signature(LoRAConfig).parameters)
lora = LoRAConfig(**{k: v for k, v in cfg.items() if k in names})
m = VoxCPM.from_pretrained("openbmb/VoxCPM2", load_denoiser=False, optimize=False,
                           lora_config=lora, lora_weights_path=d)
for it in job["items"]:
    kw = {"text": it["text"], "cfg_value": 2.0, "inference_timesteps": 10, "normalize": True}
    if job.get("ref") and job.get("ref_text"):
        kw.update(prompt_wav_path=job["ref"], prompt_text=job["ref_text"])
    elif job.get("ref"):
        kw["reference_wav_path"] = job["ref"]
    wav = m.generate(**kw)
    sf.write(it["out"], wav, m.tts_model.sample_rate)
    print("ok", it["out"], flush=True)
'''

WHISPER_SCRIPT = r'''
import json, subprocess, sys
import numpy as np
from faster_whisper import WhisperModel
job = json.load(open(sys.argv[1], encoding="utf-8"))
def load(path):  # decode with ffmpeg: the PyAV build on the image does not match faster-whisper
    raw = subprocess.run(["ffmpeg", "-nostdin", "-loglevel", "error", "-i", path, "-f", "s16le", "-ac", "1",
                          "-ar", "16000", "-"], capture_output=True, check=True).stdout
    return np.frombuffer(raw, np.int16).astype(np.float32) / 32768.0
m = None
for dev, ct in (("cuda", "float16"), ("cpu", "int8")):
    try:
        m = WhisperModel("large-v3-turbo", device=dev, compute_type=ct); break
    except Exception as e:
        print("whisper", dev, "failed:", e, flush=True)
out = {}
for path in job["files"]:
    segs, _ = m.transcribe(load(path), language="ar", word_timestamps=True, beam_size=5, vad_filter=False,
                           condition_on_previous_text=False)
    words, text = [], []
    for s in segs:
        text.append(s.text)
        for w in (s.words or []):
            words.append([w.word.strip(), round(w.start, 3), round(w.end, 3)])
    out[path] = {"text": " ".join(t.strip() for t in text), "words": words}
json.dump(out, open(job["out"], "w", encoding="utf-8"), ensure_ascii=False)
'''

CANDIDATES = [  # name, engine, uses reference clip
    ("namaa", "cb", False),
    ("namaa_ref", "cb", True),
    ("fasee7", "vox", True),
]


def venv_python(name):
    return f"{VENVS}/{name}/bin/python"


def ensure_venv(name):
    py = venv_python(name)
    ok = f"{VENVS}/{name}.ok"               # lives with the venv, so every run dir reuses it
    if os.path.exists(py) and os.path.exists(ok):
        return py
    if not shutil.which("uv"):
        sh([sys.executable, "-m", "pip", "install", "-q", "uv"])
    uv = shutil.which("uv") or os.path.join(os.path.dirname(sys.executable), "uv")
    lg = p(f"venv_{name}.log")
    sh([uv, "venv", f"{VENVS}/{name}", "--python", "3.11", "--seed", "--clear"], log_to=lg)
    pkgs = {"cb": ["chatterbox-tts @ git+https://github.com/resemble-ai/chatterbox.git",
                   "huggingface_hub", "safetensors", "soundfile"],
            "vox": ["voxcpm", "huggingface_hub", "soundfile"]}[name]
    sh([uv, "pip", "install", "--python", py] + pkgs, log_to=lg)
    open(ok, "w").write("ok")
    log(f"venv {name} ready")
    return py


def run_tts(engine, items, ref=None, ref_text=None):
    items = [it for it in items if not os.path.exists(it["out"])]
    if not items:
        return
    py = ensure_venv(engine)
    job = p(f"job_{engine}_{int(time.time() * 1000)}.json")
    json.dump({"items": items, "ref": ref, "ref_text": ref_text}, open(job, "w", encoding="utf-8"), ensure_ascii=False)
    script = p(f"tts_{engine}.py")
    open(script, "w", encoding="utf-8").write(CB_SCRIPT if engine == "cb" else VOX_SCRIPT)
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": os.environ.get("TTS_GPU", "1" if gpu_count() > 1 else "0")}
    sh([py, script, job], env=env, log_to=p(f"tts_{engine}.log"))


def cuda_lib_path():
    paths = []
    for mod in ("nvidia.cudnn", "nvidia.cublas"):
        try:
            m = __import__(mod, fromlist=["x"])
            paths.append(os.path.join(list(m.__path__)[0], "lib"))
        except ImportError:
            pass
    return ":".join(paths + [os.environ.get("LD_LIBRARY_PATH", "")])


def whisper(files, tag):
    out = p(f"whisper_{tag}.json")
    have = json.load(open(out, encoding="utf-8")) if os.path.exists(out) else {}
    need = [f for f in files if f not in have]
    if need:
        script = p("whisper_job.py")
        open(script, "w", encoding="utf-8").write(WHISPER_SCRIPT)
        job = p(f"whisper_job_{tag}.json")
        tmp = out + ".new"
        json.dump({"files": need, "out": tmp}, open(job, "w", encoding="utf-8"))
        env = {**os.environ, "LD_LIBRARY_PATH": cuda_lib_path(),
               "CUDA_VISIBLE_DEVICES": os.environ.get("TTS_GPU", "1" if gpu_count() > 1 else "0")}
        sh([sys.executable, script, job], env=env, log_to=p("whisper.log"))
        have.update(json.load(open(tmp, encoding="utf-8")))
        json.dump(have, open(out, "w", encoding="utf-8"), ensure_ascii=False)
    return {f: have[f] for f in files}


_DIAC = re.compile(r"[ً-ٰٟـ]")


def norm(s):
    s = unicodedata.normalize("NFKC", s)
    s = _DIAC.sub("", s)
    s = re.sub("[إأآٱ]", "ا", s).replace("ى", "ي").replace("ة", "ه").replace("ؤ", "و").replace("ئ", "ي")
    return re.sub(r"[^\w]", "", s)


def cer(ref, hyp):
    a, b = norm(ref), norm(hyp)
    if not a:
        return 1.0
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1] / len(a)


def trim(src, dst):
    """Cut leading/trailing silence, 48 kHz mono, small tail."""
    f = ("silenceremove=start_periods=1:start_threshold=-42dB:start_silence=0.05,areverse,"
         "silenceremove=start_periods=1:start_threshold=-42dB:start_silence=0.08,areverse,"
         "aresample=48000")
    sh([ffmpeg(), "-y", "-hide_banner", "-loglevel", "error", "-i", src, "-af", f, "-ac", "1", dst])


def reference_clip():
    """Najdi reference voice shipped with the Fasee7 model card (Apache-2.0)."""
    ref = p("ref_najdi.wav")
    if not os.path.exists(ref):
        raw = p("ref_raw.wav")
        urllib.request.urlretrieve("https://huggingface.co/Wittify/Fasee7-Najdi-Small/resolve/main/line_0001.wav", raw)
        sh([ffmpeg(), "-y", "-hide_banner", "-loglevel", "error", "-i", raw, "-t", "9.5", "-ac", "1",
            "-ar", "24000", ref])
    text = whisper([ref], "ref")[ref]["text"]
    return ref, text


GEMINI_TTS_MODELS = ["gemini-3.8-flash-tts", "gemini-3.8-flash-lite-tts"]
# One voice per character (Gemini prebuilt voices). VOICES_JSON overrides, e.g. '{"سلطان":"Fenrir"}'.
GEMINI_VOICES = {"سلطان": "Puck", "نوف": "Leda", "الأم": "Kore", "الأب": "Charon", "الأخ الصغير": "Fenrir"}
GEMINI_VOICES.update(json.loads(os.environ.get("VOICES_JSON") or "{}"))
_SAY = "اقرأ النص التالي حرفياً بلهجة سعودية عامية طبيعية، بدون فصحى وبدون أي إضافة، "
GEMINI_STYLES = {
    "سلطان": _SAY + "بصوت ولد سعودي مراهق عمره 16 سنة، قيمر متحمس وسريع الانفعال، نبرة طبيعية معبّرة حسب الموقف:",
    "نوف": _SAY + "بصوت بنت سعودية مراهقة عمرها 15 سنة، ذكية وواثقة، نبرة طبيعية معبّرة حسب الموقف:",
    "الأم": _SAY + "بصوت أم سعودية في الأربعينات، حازمة وحنونة، نبرة طبيعية معبّرة حسب الموقف:",
    "الأب": _SAY + "بصوت أب سعودي في الأربعينات، هادي وواثق، نبرة طبيعية معبّرة حسب الموقف:",
    "الأخ الصغير": _SAY + "بصوت ولد سعودي صغير عمره 7 سنوات، بريء ومتحمس:",
}


# Story voices: the narrator and every story character by kind (the cast's "voice" in the plan).
GEMINI_KINDS = {
    "narrator": ("Charon", _SAY + "بصوت راوي قصص سعودي دافئ ومشوّق مثل الحكواتي، يشد السامع ويتوقف لحظة قبل المفاجأة:"),
    "man": ("Puck", _SAY + "بصوت رجل سعودي في الثلاثينات، واضح ومعبّر حسب الموقف، نبرة قصصية:"),
    "old_man": ("Fenrir", _SAY + "بصوت شيخ كبير في السن، صوت أعمق وأبطأ فيه وقار، نبرة قصصية:"),
    "woman": ("Kore", _SAY + "بصوت امرأة سعودية في الثلاثينات، واضح ومعبّر حسب الموقف، نبرة قصصية:"),
    "old_woman": ("Kore", _SAY + "بصوت جدة كبيرة في السن، حنون وبطيء، نبرة قصصية:"),
    "girl": ("Leda", _SAY + "بصوت بنت صغيرة عمرها 10 سنوات، ذكية ومتحمسة:"),
    "boy": ("Fenrir", _SAY + "بصوت ولد صغير عمره 10 سنوات، بريء ومتحمس:"),
}

def _pcm_to_wav(data, mime, path):
    """Gemini returns either a WAV file or raw 16-bit PCM (audio/L16;rate=24000). A WAV is re-read with the
    wave module so only its data chunk is kept: extra chunks read as sound come out as a burst of static."""
    import io
    import wave
    if data[:4] == b"RIFF":
        with wave.open(io.BytesIO(data), "rb") as r:
            ch, sw, rate = r.getnchannels(), r.getsampwidth(), r.getframerate()
            frames = r.readframes(r.getnframes())
    else:
        m = re.search(r"rate=(\d+)", mime or "")
        ch, sw, rate, frames = 1, 2, int(m.group(1)) if m else 24000, data
    with wave.open(path, "wb") as w:
        w.setnchannels(ch)
        w.setsampwidth(sw)
        w.setframerate(rate)
        w.writeframes(frames)


def static_bursts(path):
    """Seconds where the audio is loud broadband noise (static), not speech. The static seen on 2026-12-14 was
    reply bytes played as sound: near full-scale white noise (about -5 dBFS). Sibilants such as س/ش/ص are noisy
    too but far quieter, so a frame counts only when it is both noise-like and louder than -12 dBFS."""
    import wave
    import numpy as np
    with wave.open(path, "rb") as r:
        sr, sw, ch = r.getframerate(), r.getsampwidth(), r.getnchannels()
        x = np.frombuffer(r.readframes(r.getnframes()), "<i2").astype(np.float32) / 32768
    if ch > 1:
        x = x.reshape(-1, ch).mean(axis=1)
    fl, hits = int(0.03 * sr), []
    win = np.hanning(fl)
    for i in range(0, len(x) - fl, fl):
        seg = x[i:i + fl]
        rms = 20 * np.log10(np.sqrt(np.mean(seg ** 2)) + 1e-9)
        spec = np.abs(np.fft.rfft(seg * win)) + 1e-9
        flat = np.exp(np.mean(np.log(spec))) / np.mean(spec)
        if rms > -12 and flat > 0.5:
            hits.append(round(i / sr, 2))
    return hits


def gemini_tts(items):
    """Saudi colloquial dialogue with Gemini TTS (free tier). items: [{"text", "out", "speaker"}]."""
    import base64
    import requests
    keys = [k.strip() for k in (os.environ.get("GEMINI_API_KEYS") or os.environ.get("GEMINI_API_KEY", "")).split(",")
            if k.strip()]
    if not keys:
        raise RuntimeError("GEMINI_API_KEY missing for the Gemini voice")
    key_at = [0]
    for it in items:
        if os.path.exists(it["out"]):
            continue
        last, best = "", None          # best = (bursts, path) of the cleanest take with static
        for model in GEMINI_TTS_MODELS:
            if it.get("kind") in GEMINI_KINDS:          # a story's narrator or character
                voice_name, style = GEMINI_KINDS[it["kind"]]
            else:
                who = it.get("speaker") if it.get("speaker") in GEMINI_VOICES else "سلطان"
                voice_name, style = GEMINI_VOICES[who], GEMINI_STYLES[who]
            body = {"contents": [{"role": "user", "parts": [{"text": it["text"],
                                                             "speech_metadata": {"style": style}}]}],
                    "generationConfig": {"responseModalities": ["AUDIO"],
                                         "speechConfig": {"voiceConfig": {"voice": voice_name}}}}
            for attempt in range(5):
                r = requests.post(f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent",
                                  headers={"x-goog-api-key": keys[key_at[0]], "Content-Type": "application/json"},
                                  json=body, timeout=180)
                if r.status_code == 200:
                    try:
                        part = r.json()["candidates"][0]["content"]["parts"][0]["inlineData"]
                    except (KeyError, IndexError, ValueError):
                        last = f"{model}: no audio in reply"
                        continue
                    _pcm_to_wav(base64.b64decode(part["data"]), part.get("mimeType", ""), it["out"] + ".part")
                    bursts = static_bursts(it["out"] + ".part")
                    if len(bursts) >= 2:        # static in the take: keep the cleanest one, ask again
                        last = f"{model}: static at {bursts[:5]}"
                        cand = f"{it['out']}.take{len(bursts):04d}"
                        if best is None or len(bursts) < best[0]:
                            if best:
                                os.remove(best[1])
                            os.replace(it["out"] + ".part", cand)
                            best = (len(bursts), cand)
                        else:
                            os.remove(it["out"] + ".part")
                        if attempt >= 2:        # three noisy takes from this model: try the next one
                            break
                        continue
                    os.replace(it["out"] + ".part", it["out"])
                    break
                last = f"{model}: HTTP {r.status_code} {r.text[:160]}"
                if r.status_code == 429 and key_at[0] + 1 < len(keys):
                    key_at[0] += 1                 # free limit is per Google project: use the backup key
                    log(f"gemini voice: limit reached, switched to backup Gemini key {key_at[0] + 1}")
                    continue
                if r.status_code in (429, 500, 503):
                    time.sleep(15 * (attempt + 1))
                    continue
                break
            if os.path.exists(it["out"]):
                break
            log(f"gemini voice: {last}")
        if not os.path.exists(it["out"]) and best:
            os.replace(best[1], it["out"])
            log(f"gemini voice: line kept with the fewest noisy frames ({best[0]})")
        elif best and os.path.exists(best[1]):
            os.remove(best[1])
        if not os.path.exists(it["out"]):
            raise RuntimeError(f"Gemini voice failed: {last}")


def voice():
    plan = load_plan()
    if os.environ.get("VOICE_CHOICE", "") == "saved":     # tests only: spend none of the daily Gemini voice quota
        clips = sorted(f for f in os.listdir(os.path.join(ASSETS, "test_voice")) if f.endswith(".wav"))
        if not clips:
            raise RuntimeError("no saved test voices in assets/test_voice")
        for i in range(len(plan["scenes"])):
            if not os.path.exists(wav_path(i)):
                trim(os.path.join(ASSETS, "test_voice", clips[i % len(clips)]), wav_path(i))
        log(f"voice ready for all lines (test: {len(clips)} saved lines from an earlier Short, no Gemini voice used)")
        return
    if os.environ.get("VOICE_CHOICE", "") == "gemini":    # chosen by the owner on 2026-12-14
        raw = [p(f"raw_{i:02d}.wav") for i in range(len(plan["scenes"]))]
        kinds = plan.get("voices") or {}
        gemini_tts([{"text": sc["say"], "out": raw[i], "speaker": sc.get("speaker"), "kind": kinds.get(sc.get("speaker"))}
                    for i, sc in enumerate(plan["scenes"])])
        for i in range(len(raw)):
            if not os.path.exists(wav_path(i)):
                trim(raw[i], wav_path(i))
        used = sorted({sc.get("speaker") or "سلطان" for sc in plan["scenes"]})
        log("voice ready for all lines (gemini: " + ", ".join(
            f"{w}={GEMINI_KINDS[kinds[w]][0] if kinds.get(w) in GEMINI_KINDS else GEMINI_VOICES.get(w, '?')}"
            for w in used) + ")")
        return
    lines = [s.get("tts", s["say"]) for s in plan["scenes"]]
    report_f = p("voice_report.json")
    report = json.load(open(report_f, encoding="utf-8")) if os.path.exists(report_f) else {}
    forced = os.environ.get("VOICE_CHOICE", "")
    if "chosen" not in report and forced in {c[0] for c in CANDIDATES}:
        report["chosen"] = forced                      # already picked by an earlier test run
        report["forced"] = True
        json.dump(report, open(report_f, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    if "chosen" not in report:
        ref, ref_text = reference_clip()
        report["reference"] = {"file": "Wittify/Fasee7-Najdi-Small line_0001.wav", "text": ref_text}
        scores = {}
        for name, engine, use_ref in CANDIDATES:
            items = [{"text": lines[i], "out": p(f"test_{name}_{i:02d}.wav")} for i in TEST_LINES]
            try:
                run_tts(engine, items, ref if use_ref else None, ref_text if use_ref else None)
                got = whisper([it["out"] for it in items], "test")
                per = [cer(lines[i], got[it["out"]]["text"]) for i, it in zip(TEST_LINES, items)]
                durs = [media_duration(it["out"]) for it in items]
                scores[name] = {"cer": round(sum(per) / len(per), 4), "per_line": [round(x, 3) for x in per],
                                "seconds": [round(d, 2) for d in durs],
                                "heard": [got[it["out"]]["text"] for it in items]}
            except Exception as e:  # noqa: BLE001
                scores[name] = {"error": str(e)[-1500:]}
            log(f"voice {name}: {json.dumps(scores[name], ensure_ascii=False)[:400]}")
        report["candidates"] = scores
        ok = {k: v for k, v in scores.items() if "cer" in v}
        if not ok:
            json.dump(report, open(report_f, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
            raise RuntimeError("no Saudi voice candidate worked, see voice_report.json")
        report["chosen"] = min(ok, key=lambda k: ok[k]["cer"])
        json.dump(report, open(report_f, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    name = report["chosen"]
    engine, use_ref = {c[0]: (c[1], c[2]) for c in CANDIDATES}[name]
    log(f"voice chosen: {name}")
    ref, ref_text = reference_clip() if use_ref else (None, None)
    raw = []
    for i, text in enumerate(lines):
        t = p(f"test_{name}_{i:02d}.wav")
        raw.append(t if os.path.exists(t) else p(f"raw_{i:02d}.wav"))
    run_tts(engine, [{"text": lines[i], "out": raw[i]} for i in range(len(lines))], ref, ref_text)
    for i in range(len(lines)):
        if not os.path.exists(wav_path(i)):
            trim(raw[i], wav_path(i))
    log("voice ready for all lines")


# ================================================================== align
PUNCT_END = "؟?!.،,:…"


def tokens(say):
    out = []
    for t in say.replace("…", " … ").split():
        if all(c in PUNCT_END + "—-" for c in t):
            if out and t.strip("—-"):
                out[-1]["brk"] = True
            continue
        clean = t.strip("،,:.…")
        brk = t[-1:] in PUNCT_END
        if clean:
            out.append({"w": clean, "brk": brk})
    return out


def map_times(toks, wwords, dur):
    """Give every script word a [start, end] using Whisper words as anchors."""
    n = len(toks)
    times = [None] * n
    a = [norm(t["w"]) for t in toks]
    b = [norm(w[0]) for w in wwords]
    sm = difflib.SequenceMatcher(None, a, b, autojunk=False)
    for blk in sm.get_matching_blocks():
        for k in range(blk.size):
            times[blk.a + k] = [wwords[blk.b + k][1], wwords[blk.b + k][2]]
    for op, i1, i2, j1, j2 in sm.get_opcodes():   # equal-length replaced spans map one to one
        if op == "replace" and i2 - i1 == j2 - j1:
            for k in range(i2 - i1):
                times[i1 + k] = [wwords[j1 + k][1], wwords[j1 + k][2]]
    speech0 = wwords[0][1] if wwords else 0.0
    speech1 = wwords[-1][2] if wwords else dur
    i = 0
    while i < n:                                   # fill gaps by character length
        if times[i] is not None:
            i += 1
            continue
        j = i
        while j < n and times[j] is None:
            j += 1
        t0 = times[i - 1][1] if i > 0 else speech0
        t1 = times[j][0] if j < n else max(speech1, t0 + 0.25 * (j - i))
        if t1 <= t0:
            t1 = t0 + 0.2 * (j - i)
        lens = [max(len(a[k]), 1) for k in range(i, j)]
        tot, acc = sum(lens), t0
        for k, ln in zip(range(i, j), lens):
            d = (t1 - t0) * ln / tot
            times[k] = [acc, acc + d]
            acc += d
        i = j
    for k in range(1, n):                          # keep monotonic
        if times[k][0] < times[k - 1][0]:
            times[k][0] = times[k - 1][0]
        times[k][1] = max(times[k][1], times[k][0] + 0.08)
    return times


def align():
    out = p("words.json")
    if os.path.exists(out):
        return json.load(open(out, encoding="utf-8"))
    plan = load_plan()
    files = [wav_path(i) for i in range(len(plan["scenes"]))]
    got = whisper(files, "final")
    res = []
    for i, s in enumerate(plan["scenes"]):
        toks = tokens(s["say"])
        dur = media_duration(files[i])
        times = map_times(toks, got[files[i]]["words"], dur)
        res.append({"dur": dur, "heard": got[files[i]]["text"], "cer": round(cer(s["say"], got[files[i]]["text"]), 3),
                    "words": [{"w": t["w"], "brk": t["brk"], "t0": round(a, 3), "t1": round(b, 3)}
                              for t, (a, b) in zip(toks, times)]})
    json.dump(res, open(out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    log("alignment ready, mean CER " + str(round(sum(r["cer"] for r in res) / len(res), 3)))
    return res


# ================================================================== captions
def groups(words):
    """2-3 words per caption, broken at punctuation."""
    out, cur = [], []
    for w in words:
        cur.append(w)
        chars = sum(len(x["w"]) for x in cur)
        if w["brk"] or len(cur) == 3 or chars >= 14:
            out.append(cur)
            cur = []
    if cur:
        out.append(cur)
    return out


def node_env():
    """The same Node (the latest Node 22 from nodejs.org, with its own npm) on every engine: the machine's own Node
    is not used, because a newer npm refused the captions' lock file on Colab (2026-12-16) while Kaggle had none."""
    def major(exe):
        try:
            return int(subprocess.run([exe, "-v"], capture_output=True, text=True, timeout=30).stdout.strip()
                       .lstrip("v").split(".")[0])
        except Exception:  # noqa: BLE001
            return 0
    env = dict(os.environ)
    bin_dir = os.path.join(NODE_DIR, "bin")
    if major(os.path.join(bin_dir, "node")) < 18:
        base = "https://nodejs.org/dist/latest-v22.x/"
        sums = urllib.request.urlopen(base + "SHASUMS256.txt", timeout=60).read().decode()
        line = next(x for x in sums.splitlines() if x.endswith("-linux-x64.tar.xz"))
        digest, name = line.split()
        tar = os.path.join(os.path.dirname(NODE_DIR), name)
        os.makedirs(os.path.dirname(NODE_DIR), exist_ok=True)
        urllib.request.urlretrieve(base + name, tar)
        import hashlib
        if hashlib.sha256(open(tar, "rb").read()).hexdigest() != digest:
            raise RuntimeError("Node download damaged")
        os.makedirs(NODE_DIR, exist_ok=True)
        sh(["tar", "-xJf", tar, "-C", NODE_DIR, "--strip-components=1"])
        os.remove(tar)
    env["PATH"] = bin_dir + os.pathsep + env.get("PATH", "")
    log(f"node {subprocess.run([os.path.join(bin_dir, 'node'), '-v'], capture_output=True, text=True).stdout.strip()}")
    return env


def caption_layer(aligned, offsets, total, plan):
    """Animated captions (Remotion): word-by-word pop with the speaker's colour and a name tag per line,
    rendered as a transparent ProRes 4444 layer the size of the frame."""
    env = node_env()
    work = p("captions")
    if not os.path.exists(os.path.join(work, "node_modules", "remotion")):
        shutil.copytree(CAPTIONS_DIR, work, dirs_exist_ok=True,
                        ignore=shutil.ignore_patterns("node_modules", "out", "public"))
        sh(["npm", "ci", "--no-audit", "--no-fund", "--loglevel=error"], env=env, log_to=p("npm.log"), cwd=work)
        sh(["npm", "run", "fonts", "--silent"], env=env, log_to=p("npm.log"), cwd=work)
        sh(["npx", "remotion", "browser", "ensure"], env=env, log_to=p("npm.log"), cwd=work)
    gs_all = []
    for sc, off, scene in zip(aligned, offsets, plan["scenes"]):
        who = scene.get("speaker") or "سلطان"
        colour = SPEAKER_COLOURS.get(who, "#FFD60A")
        if who == NARRATOR:                       # the narrator is a voice: no name tag over his lines
            who = ""
        gs = groups(sc["words"])
        line_end = off + min(gs[-1][-1]["t1"] + 0.35, sc["dur"] + GAP) if gs else off
        for gi, g in enumerate(gs):
            end = off + gs[gi + 1][0]["t0"] if gi + 1 < len(gs) else line_end
            gs_all.append({"start": round(off + g[0]["t0"], 3), "end": round(end, 3), "speaker": who,
                           "color": colour, "first": gi == 0, "lineStart": round(off + gs[0][0]["t0"], 3),
                           "lineEnd": round(line_end, 3),
                           "words": [{"w": w["w"], "t0": round(off + w["t0"], 3), "t1": round(off + w["t1"], 3)}
                                     for w in g]})
    props = p("caption_props.json")
    body = json.dumps({"total": round(total, 3), "fps": FPS, "capY": CAP_Y, "maxWidth": CAP_MAX_W, "groups": gs_all},
                      ensure_ascii=False)
    out = p("captions.mov")
    if os.path.exists(out) and os.path.exists(props) and open(props, encoding="utf-8").read() == body:
        log("captions: same words and timings as the last render, layer reused")
        return out
    open(props, "w", encoding="utf-8").write(body)
    sh(["npx", "remotion", "render", "src/index.ts", "Captions", out, f"--props={props}", "--codec=prores",
        "--prores-profile=4444", "--pixel-format=yuva444p10le", f"--concurrency={max(1, (os.cpu_count() or 2))}",
        "--log=error"], env=env, log_to=p("remotion.log"), cwd=work)
    log(f"captions: {len(gs_all)} animated groups rendered by Remotion")
    return out


# ================================================================== render
MOTIONS = [
    ("1.0+0.09*on/{N}", "iw/2-(iw/zoom/2)", "ih/2-(ih/zoom/2)"),            # push in
    ("1.09-0.09*on/{N}", "iw/2-(iw/zoom/2)", "ih/2-(ih/zoom/2)"),           # pull out
    ("1.10", "(iw-iw/zoom)*on/{N}", "ih/2-(ih/zoom/2)"),                     # pan right
    ("1.10", "(iw-iw/zoom)*(1-on/{N})", "ih/2-(ih/zoom/2)"),                 # pan left
    ("1.10", "iw/2-(iw/zoom/2)", "(ih-ih/zoom)*(1-on/{N})"),                 # tilt up
]


MOTION_NAMES = {"push": 0, "pull": 1, "pan right": 2, "pan left": 3, "tilt": 4}


def punch_motion(P):
    """Slow push in, then at frame P a fast zoom (1.04 -> 1.24 in 5 frames) with a short dying shake."""
    z = f"if(lt(on,{P}),1.0+0.04*on/{P},1.04+0.20*min(1,(on-{P})/5))"
    x = f"iw/2-(iw/zoom/2)+if(gte(on,{P}),16*sin((on-{P})*2.2)*exp(-(on-{P})/5),0)"
    y = f"ih/2-(ih/zoom/2)+if(gte(on,{P}),12*cos((on-{P})*2.7)*exp(-(on-{P})/5),0)"
    return z, x, y


def scene_clip(i, dur_frames, motion=None, punch=None):
    """One scene: its picture with a camera move and its voice. punch = frame of the punchline word (last scene)."""
    clip = p(f"clip_{i:02d}.mkv")
    if os.path.exists(clip):
        return clip
    if punch is not None:
        z, x, y = punch_motion(max(1, min(int(punch), dur_frames - 2)))
    else:
        k = next((v for n, v in MOTION_NAMES.items() if motion and n in motion.lower()), i % len(MOTIONS))
        z, x, y = (e.format(N=dur_frames) for e in MOTIONS[k])
    graph = (f"[0:v]scale={2 * W}:{2 * H}:flags=lanczos,"
             f"zoompan=z='{z}':x='{x}':y='{y}':d={dur_frames}:s={W}x{H}:fps={FPS},"
             f"{TO_709},format=yuv420p,eq=contrast=1.04:saturation=1.06[v];"
             f"[1:a]aresample=48000,apad[a]")
    tmp = p(f"clip_{i:02d}.part.mkv")
    sh([ffmpeg(), "-y", "-hide_banner", "-loglevel", "error", "-i", img_path(i), "-i", wav_path(i),
        "-filter_complex", graph, "-map", "[v]", "-map", "[a]", "-frames:v", str(dur_frames),
        "-t", f"{dur_frames / FPS:.4f}", "-c:v", "libx264", "-preset", "veryfast", "-crf", "16"] + COLOR_TAGS + [
        "-c:a", "pcm_s16le", "-ar", "48000", "-ac", "1", tmp])
    os.replace(tmp, clip)
    return clip



# ================================================================== music bed (generated here: no licence issues)
SR_M = 48000
BPM = 92
CHORDS = [(57, 60, 64), (53, 57, 60), (48, 52, 55), (55, 59, 62)]   # Am  F  C  G  (midi notes)


def _hz(m):
    return 440.0 * 2 ** ((m - 69) / 12)


def _sample(name):
    """A free recorded sound from assets/sfx (CC0, 48 kHz mono), or None when the file is not there."""
    import wave
    import numpy as np
    path = os.path.join(ASSETS, "sfx", f"{name}.wav")
    if not os.path.exists(path):
        return None
    with wave.open(path, "rb") as w:
        if w.getframerate() != SR_M or w.getnchannels() != 1 or w.getsampwidth() != 2:
            return None
        return np.frombuffer(w.readframes(w.getnframes()), "<i2").astype(np.float32) / 32768


def sfx_wave(kind, rng):
    """Comedy sounds: boom (shock) and ding (idea) are free recorded sounds when assets/sfx has them; fail is a
    record scratch then a sad trombone; dun (dramatic hit) and any missing file are made here.
    Returns float32 samples at SR_M, peak about 1."""
    import numpy as np
    real = _sample(kind) if kind in ("boom", "ding") else None
    if real is not None and len(real):
        return real / max(1e-6, float(np.abs(real).max()))
    if kind == "boom":
        L = int(0.9 * SR_M)
        tt = np.arange(L) / SR_M
        f = 38 + 110 * np.exp(-tt * 9)
        body = np.sin(2 * np.pi * np.cumsum(f) / SR_M) * np.exp(-tt * 4.5)
        hit = rng.standard_normal(L) * np.exp(-tt * 40)
        x = body + 0.35 * np.convolve(hit, np.ones(8) / 8, mode="same")
    elif kind == "fail":
        notes, seg = [(63, 0.26), (62, 0.26), (61, 0.26), (60, 0.7)], []
        for m, d in notes:
            L = int(d * SR_M)
            tt = np.arange(L) / SR_M
            f = _hz(m - 12) * (1 + (0.02 * np.sin(2 * np.pi * 6 * tt) if d > 0.5 else 0))
            ph = 2 * np.pi * np.cumsum(np.full(L, 1.0) * f) / SR_M
            tone = sum(np.sin(k * ph) / k for k in range(1, 7))
            env = np.minimum(1, tt / 0.03) * np.minimum(1, (d - tt) / 0.06)
            seg.append(tone * env)
        x = np.concatenate(seg)
        scratch = _sample("scratch")
        if scratch is not None and len(scratch):
            x = x / max(1e-6, float(np.abs(x).max()))
            x = np.concatenate([scratch / max(1e-6, float(np.abs(scratch).max())), np.zeros(int(0.06 * SR_M)), x])
    elif kind == "ding":
        L = int(0.8 * SR_M)
        tt = np.arange(L) / SR_M
        x = (np.sin(2 * np.pi * 1318.5 * tt) + 0.5 * np.sin(2 * np.pi * 2637 * tt)
             + 0.25 * np.sin(2 * np.pi * 3951 * tt)) * np.exp(-tt * 6)
    elif kind == "dun":
        seg = []
        for m, d in [(45, 0.32), (44, 0.9)]:
            L = int(d * SR_M)
            tt = np.arange(L) / SR_M
            f = _hz(m)
            tone = sum(np.sin(2 * np.pi * f * k * tt) / k for k in (1, 2, 3, 4)) + 0.6 * np.sin(np.pi * f * tt)
            seg.append(tone * np.exp(-tt * (5 if d < 0.5 else 2.2)) * np.minimum(1, tt / 0.01))
        x = np.concatenate(seg)
    else:
        return None
    x = np.asarray(x, np.float32)
    return x / max(1e-6, float(np.abs(x).max()))


def music_bed(total, cuts, path, sfx=None):
    """Soft lo-fi bed (pad + plucks + light drums), a whoosh on every scene cut and the comedy sounds of the
    scenes (sfx: [(second, kind)], placed right after a line ends), as one WAV."""
    import numpy as np
    n = int((total + 1.0) * SR_M)
    t = np.arange(n) / SR_M
    out = np.zeros(n, np.float32)
    beat = 60.0 / BPM
    bar = 4 * beat
    rng = np.random.default_rng(7)
    # pad: one chord per bar, slow cross-fades, soft triangle-ish tone
    for k in range(int(total / bar) + 2):
        a, b = int(k * bar * SR_M), min(n, int(((k + 1) * bar + 0.6) * SR_M))
        if a >= n:
            break
        tt = t[a:b] - k * bar
        env = np.minimum(1, tt / 0.8) * np.minimum(1, np.maximum(0, (bar + 0.6 - tt) / 0.8))
        chord = CHORDS[k % 4]
        sig = np.zeros(b - a, np.float32)
        for m in chord + (chord[0] - 12,):
            f = _hz(m)
            for det in (-0.12, 0.12):
                ph = 2 * np.pi * f * (1 + det / 100) * tt
                sig += (np.sin(ph) + 0.18 * np.sin(2 * ph) + 0.06 * np.sin(3 * ph)).astype(np.float32)
        out[a:b] += 0.05 * env * sig
    # plucks: eighth-note arpeggio, one octave up, quiet
    step = beat / 2
    for j in range(int(total / step) + 1):
        a = int(j * step * SR_M)
        L = min(n - a, int(0.5 * SR_M))
        if L <= 0:
            break
        chord = CHORDS[int(j * step / bar) % 4]
        m = (chord + (chord[0] + 12,))[[0, 1, 2, 3, 2, 1, 0, 2][j % 8]] + 12
        tt = np.arange(L) / SR_M
        out[a:a + L] += (0.07 * np.exp(-tt * 9) * np.sin(2 * np.pi * _hz(m) * tt)).astype(np.float32)
    # drums: soft kick on 1 and 3, shaker on off-beats
    for j in range(int(total / beat) + 1):
        a = int(j * beat * SR_M)
        if a >= n:
            break
        if j % 2 == 0:
            L = min(n - a, int(0.25 * SR_M))
            tt = np.arange(L) / SR_M
            f = 50 + 70 * np.exp(-tt * 30)
            out[a:a + L] += (0.32 * np.exp(-tt * 14) * np.sin(2 * np.pi * np.cumsum(f) / SR_M)).astype(np.float32)
        a2 = int((j + 0.5) * beat * SR_M)
        L = min(n - a2, int(0.06 * SR_M))
        if L > 0:
            noise = rng.standard_normal(L).astype(np.float32)
            noise = np.diff(noise, prepend=0)          # brighter
            out[a2:a2 + L] += 0.025 * np.exp(-np.arange(L) / SR_M * 60) * noise
    # whoosh: filtered noise swelling into each cut
    for c in cuts:
        a, L = int(max(0, c - 0.35) * SR_M), int(0.5 * SR_M)
        L = min(L, n - a)
        if L <= 0:
            continue
        x = rng.standard_normal(L).astype(np.float32)
        k = 24
        x = np.convolve(x, np.ones(k, np.float32) / k, mode="same")   # darker noise
        tt = np.arange(L) / L
        env = np.where(tt < 0.7, (tt / 0.7) ** 2, ((1 - tt) / 0.3) ** 1.5)
        out[a:a + L] += 0.35 * env.astype(np.float32) * x
    for at, kind in (sfx or []):
        x = sfx_wave(kind, rng)
        if x is None:
            continue
        a = int(max(0.0, at) * SR_M)
        L = min(len(x), n - a)
        if L > 0:
            out[a:a + L] += 0.9 * x[:L]
    fade = int(1.2 * SR_M)
    end = int(total * SR_M)
    out[max(0, end - fade):end] *= np.linspace(1, 0, end - max(0, end - fade), dtype=np.float32)
    out[end:] = 0
    out /= max(1e-6, float(np.abs(out).max())) / 0.89
    pcm = (out * 32767).astype("<i2")
    import wave
    with wave.open(path, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(SR_M)
        w.writeframes(pcm.tobytes())
    return path


def render():
    plan = load_plan()
    aligned = align()
    frames = [int(round((sc["dur"] + GAP) * FPS)) for sc in aligned]
    offsets, acc = [], 0
    for fr in frames:
        offsets.append(acc / FPS)
        acc += fr
    total = acc / FPS
    last = len(frames) - 1
    words = aligned[last].get("words") or []
    punch_t = max(0.0, words[-1]["t0"] - 0.05) if (PUNCH and words) else None   # the punchline's last word
    clips = [scene_clip(i, fr, plan["scenes"][i].get("motion"),
                        int(punch_t * FPS) if (i == last and punch_t is not None) else None)
             for i, fr in enumerate(frames)]
    lst = p("clips.txt")
    open(lst, "w").writelines(f"file '{c}'\n" for c in clips)
    joined = p("joined.mkv")
    sh([ffmpeg(), "-y", "-hide_banner", "-loglevel", "error", "-f", "concat", "-safe", "0", "-i", lst,
        "-c", "copy", joined])
    layer = caption_layer(aligned, offsets, total, plan)
    final = p("short.mp4")

    use_music = os.environ.get("MUSIC", "1") != "0"
    if use_music:
        sfx = [(offsets[i] + sc["dur"] - 0.05, plan["scenes"][i].get("sfx"))
               for i, sc in enumerate(aligned) if plan["scenes"][i].get("sfx") not in (None, "", "none")]
        bed = music_bed(total, offsets[1:], p("music.wav"), sfx)
        audio = (f"[2:a]volume={float(os.environ.get('MUSIC_VOL', '0.2')):.3f}[m];[0:a]asplit[v1][v2];"
                 f"[m][v2]sidechaincompress=threshold=0.03:ratio=6:attack=15:release=350[md];"
                 f"[v1][md]amix=inputs=2:duration=first:normalize=0,")
    else:
        bed, audio = None, "[0:a]"

    emoji, emoji_graph = None, ""
    if punch_t is not None:
        face = EMOJI_FOR.get(plan["scenes"][last].get("sfx"), "laugh")
        path = os.path.join(ASSETS, "emoji", f"{face}.png")
        if os.path.exists(path):
            t0 = offsets[last] + punch_t
            t1 = min(total, t0 + 1.8)
            emoji = path
            n_in = 3 if bed else 2
            # a 3D emoji pops in at the punchline on the left, under the captions, with a small bounce
            emoji_graph = (f"[{n_in}:v]scale=250:-1,format=rgba,fade=in:st={t0:.3f}:d=0.12:alpha=1[e];"
                           f"[v0][e]overlay=x=70:y='760-70*exp(-9*(t-{t0:.3f}))*abs(cos(11*(t-{t0:.3f})))'"
                           f":enable='between(t,{t0:.3f},{t1:.3f})':eval=frame[vv];")
            log(f"punchline at {t0:.2f}s: punch-in zoom, shake and emoji «{face}»")

    def encode(vcodec_args, passlog=None, pass_no=None):
        cap = f"[1:v]fps={FPS},format=rgba,{TO_709},format=yuva420p[c];"
        if emoji:
            vid = cap + "[0:v][c]overlay=0:0:eof_action=pass[v0];" + emoji_graph + "[vv]format=yuv420p[v];"
        else:
            vid = cap + "[0:v][c]overlay=0:0:eof_action=pass,format=yuv420p[v];"
        args = [ffmpeg(), "-y", "-hide_banner", "-loglevel", "error", "-i", joined,
                "-i", layer] + (["-i", bed] if bed else []) + (
                ["-loop", "1", "-framerate", str(FPS), "-t", f"{total:.3f}", "-i", emoji] if emoji else []) + [
                "-filter_complex", vid + f"{audio}loudnorm=I=-14:TP=-1.5:LRA=11,aresample=48000[a]",
                "-map", "[v]", "-map", "[a]", "-t", f"{total:.3f}", "-r", str(FPS)] + vcodec_args + COLOR_TAGS
        if pass_no == 1:
            args += ["-pass", "1", "-passlogfile", passlog, "-c:a", "aac", "-b:a", "128k", "-f", "mp4", os.devnull]
        else:
            if pass_no == 2:
                args += ["-pass", "2", "-passlogfile", passlog]
            args += ["-c:a", "aac", "-b:a", "128k", "-ac", "2", "-movflags", "+faststart", final + ".part.mp4"]
        sh(args)

    encode(["-c:v", "libx264", "-preset", "medium", "-crf", "20", "-pix_fmt", "yuv420p"])
    os.replace(final + ".part.mp4", final)
    if os.path.getsize(final) > MAX_SIZE:   # keep the single deliverable under the cap
        kbps = int((MAX_SIZE * 8 / total) / 1000) - 140
        pl = p("x264pass")
        vargs = ["-c:v", "libx264", "-preset", "medium", "-b:v", f"{kbps}k", "-pix_fmt", "yuv420p"]
        encode(vargs, pl, 1)
        encode(vargs, pl, 2)
        os.replace(final + ".part.mp4", final)
    log(f"DONE {final} {media_duration(final):.2f}s {os.path.getsize(final) / 1e6:.2f} MB")
    return final


# ================================================================== main
def prepare(plan_file=None):
    os.makedirs(RUN, exist_ok=True)
    if not os.path.exists(p("plan.json")):
        plan = json.load(open(plan_file, encoding="utf-8")) if plan_file else PLAN
        json.dump(plan, open(p("plan.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)


def main():
    cmd = sys.argv[1] if len(sys.argv) > 1 else "all"
    if cmd == "worker":
        worker(int(sys.argv[2]))
        return
    prepare(sys.argv[2] if len(sys.argv) > 2 else None)
    proofread(load_plan())
    t0 = time.time()
    if cmd in ("images-bg", "all") and gpu_count() > 0 and not use_api():
        start_worker(0)
        if os.environ.get("VOICE_CHOICE", "") == "gemini" and gpu_count() > 1:
            start_worker(1)                      # the voice needs no GPU: both cards draw from the start
    if cmd in ("voice", "all"):
        voice()
    if cmd in ("build", "all"):
        finish_images()
        render()
    log(f"{cmd} finished in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    signal.signal(signal.SIGPIPE, signal.SIG_DFL)
    main()
