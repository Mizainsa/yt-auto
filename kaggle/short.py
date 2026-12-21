#!/usr/bin/env python3
"""عشان كذا — builds one vertical Short on a Kaggle GPU session (T4 x2).

Stages (each one skips work whose output already exists, so a crashed run resumes):
  images  Z-Image-Turbo, adult cinematic graphic-novel style, one worker per GPU (claim files).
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
IMG_W, IMG_H = 640, 1136
GAP = 0.22                    # silence after each line, seconds
CAP_Y, CAP_H = 1080, 420      # caption band (canvas) position on the 1080x1920 frame
CAP_MAX_W = 800               # keep clear of the Shorts side buttons
FONT_URL = "https://github.com/google/fonts/raw/main/ofl/tajawal/Tajawal-ExtraBold.ttf"
TEST_LINES = (0, 4, 7)        # scenes used to compare voices
MAX_SIZE = 7_300_000          # final file size cap, bytes

STYLE_PREFIX = "cinematic graphic novel digital painting"
STYLE = ("semi-realistic adult characters with realistic proportions, mature serious tone, dramatic "
         "cinematic lighting, detailed realistic environment, teal and amber colour grade, painterly brush "
         "texture, vertical film still, calm uncluttered lower third, no text, no letters, no logos, no watermark")

PLAN = {
    "title": "طريقة دفعك تخليك تدفع الضعف… وأنت ما تحس",
    "chars": {
        "F": "a Saudi man in his early thirties with a short black beard, wearing a white thobe "
             "and a red-and-white checkered shemagh",
        "S": "a Saudi man in his early thirties with a neatly trimmed beard and round glasses, "
             "wearing a white thobe and a plain white ghutra",
    },
    "scenes": [
        {"say": "تدري أن طريقة دفعك ممكن تخليك تدفع الضعف… وأنت ما تحس؟",
         "tts": "تدري إن طريقة دفعك ممكن تخلّيك تدفع الضِّعف… وأنت ما تحس؟",
         "img": "extreme close-up of a man's hand in a white thobe sleeve holding a smartphone over a glowing "
                "contactless card machine in a dim luxury shop, dramatic rim light, shallow depth of field"},
        {"say": "فهد وسعد، نفس الشغل ونفس الراتب.",
         "img": "{F} and {S} sitting side by side at desks in a modern corporate office in Riyadh, laptops "
                "open, floor-to-ceiling windows with the Riyadh skyline at golden hour, both facing the viewer"},
        {"say": "فهد كل شي يدفعه بالجوال: قهوة، غدا، طلبات… بلمسة وحدة.",
         "tts": "فهد كل شي يدفعه بالجوال: قهوة، غَدا، طلبات… بلمسة وحدة.",
         "img": "{F} at the counter of a stylish specialty coffee shop in Riyadh, tapping his phone on a card "
                "machine, holding an iced coffee, shopping bags beside him, relaxed smile"},
        {"say": "وسعد يسحب مصروف الأسبوع كاش، ويدفع من جيبه.",
         "img": "{S} standing at an ATM on a Riyadh street at night, putting a few banknotes into a brown "
                "leather wallet, calm focused face, warm street lights"},
        {"say": "آخر الشهر، فهد يفتح حسابه وينصدم: وين راحت فلوسي؟",
         "img": "{F} sitting on the edge of his bed in a dark bedroom at night, his face lit by the cold blue "
                "light of his phone, shocked and worried, hand on his forehead"},
        {"say": "وسعد باقي معه، مع أنه ما حرم نفسه من شي.",
         "tts": "وسعد باقي معه، مع إنه ما حَرَم نفسه من شي.",
         "img": "{S} relaxing in a cozy Saudi majlis at home, pouring Arabic coffee from a brass dallah into a "
                "small cup, dates on a tray, warm lamp light, content smile"},
        {"say": "السالفة مو صدفة. في جامعة إم آي تي، سوّوا مزاد على تذاكر مباراة.",
         "img": "a university lecture hall, students raising numbered paddles in an auction, a pair of "
                "basketball game tickets shown on a podium, cinematic wide shot, warm dramatic light"},
        {"say": "اللي دفعوا بالبطاقة، عرضوا أكثر من ضعف اللي دفعوا كاش!",
         "tts": "اللي دفعوا بالبطاقة، عرضوا أكثر من ضِعف اللي دفعوا كاش!",
         "img": "split image, on the left a hesitant student holding a few cash banknotes in cold blue light, "
                "on the right a confident student raising a credit card high in golden light"},
        {"say": "لأن الكاش تشوفه يطلع من يدك… فيوجعك الدفع.",
         "img": "close-up of a man's hand reluctantly handing cash banknotes across a shop counter, fingers "
                "still holding on to the money, dramatic side light, emotional tension"},
        {"say": "أما البطاقة والجوال، ما يوجعك شي… فتدفع وأنت مرتاح.",
         "img": "a Saudi man in a white thobe smiling carelessly while tapping his phone to pay in a glowing "
                "luxury shopping mall in Riyadh, many shopping bags, bright lights"},
        {"say": "عشان كذا، إذا تبي توفّر… خلّ فلوسك قدام عينك.",
         "img": "{S} standing confidently by a large window overlooking the Riyadh skyline at sunset, holding "
                "his open wallet, calm wise expression, cinematic hero shot"},
        {"say": "وأنت… تدفع كاش ولا بالجوال؟ علّمني بالتعليقات.",
         "img": "{F} and {S} sitting at a table in a modern Riyadh cafe facing the viewer, the first one holding "
                "up his phone and the second one holding up cash, friendly debate, warm cinematic lighting"},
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
    visual = scene["img"].format(**plan["chars"])
    visual = re.sub(r"\b(US |american )?dollars?\b|\$", "Saudi riyals", visual, flags=re.I)
    if MONEY.search(visual):   # the image model draws dollars unless the riyal is spelled out
        visual += (", the money is Saudi riyal banknotes (green 100-riyal and purple 500-riyal notes with Arabic "
                   "calligraphy), no US dollars, no dollar signs")
    return f"{plan.get('style_prefix', STYLE_PREFIX)}, {visual}, {plan.get('style', STYLE)}"


def sh(cmd, env=None, log_to=None, check=True):
    if log_to:
        with open(log_to, "a") as f:
            r = subprocess.run(cmd, env=env, stdout=f, stderr=subprocess.STDOUT)
        if check and r.returncode != 0:
            tail = open(log_to, encoding="utf-8", errors="replace").read()[-4000:]
            raise RuntimeError(f"failed: {' '.join(cmd[:5])}\n{tail}")
        return r
    r = subprocess.run(cmd, env=env, capture_output=True, text=True)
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
        im = zp(prompt_embeds=embs[i], num_inference_steps=9, guidance_scale=0.0, width=IMG_W, height=IMG_H,
                generator=torch.Generator("cpu").manual_seed(2000 + i)).images[0]
        lo, hi = im.convert("L").getextrema()
        if hi - lo < 10:
            raise RuntimeError(f"scene {i}: blank image")
        im.save(img_path(i) + ".tmp.png")
        os.replace(img_path(i) + ".tmp.png", img_path(i))
        os.remove(lock)
        log(f"gpu{gpu}: scene {i} in {time.time() - t:.0f}s")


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
            elif WASL.match(w):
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


def voice():
    plan = load_plan()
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
def font_file():
    f = p("Tajawal-ExtraBold.ttf")
    if not os.path.exists(f):
        urllib.request.urlretrieve(FONT_URL, f)
    return f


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


def caption_png(words, active, scale, path, fpath):
    from PIL import Image, ImageDraw, ImageFilter, ImageFont, features

    if not features.check("raqm"):
        raise RuntimeError("Pillow without raqm: Arabic would render broken")
    size = 104
    kw = {"direction": "rtl", "language": "ar"}
    while True:
        font = ImageFont.truetype(fpath, int(size * scale))
        ws = [font.getlength(w, **kw) for w in words]
        space = font.getlength(" ", **kw) * 1.1
        total = sum(ws) + space * (len(words) - 1)
        if total <= CAP_MAX_W * scale or size <= 64:
            break
        size -= 6
    img = Image.new("RGBA", (W, CAP_H), (0, 0, 0, 0))
    shadow = Image.new("RGBA", (W, CAP_H), (0, 0, 0, 0))
    d, ds = ImageDraw.Draw(img), ImageDraw.Draw(shadow)
    stroke = max(4, int(10 * scale))
    y = CAP_H // 2 - int(size * scale * 0.62)
    x = W / 2 + total / 2
    for k, (w, wd) in enumerate(zip(words, ws)):   # first word on the right (RTL)
        x -= wd
        colour = (255, 214, 10, 255) if k == active else (255, 255, 255, 255)
        ds.text((x, y + 8), w, font=font, fill=(0, 0, 0, 170), stroke_width=stroke, stroke_fill=(0, 0, 0, 170), **kw)
        d.text((x, y), w, font=font, fill=colour, stroke_width=stroke, stroke_fill=(0, 0, 0, 255), **kw)
        x -= space
    shadow = shadow.filter(ImageFilter.GaussianBlur(7))
    shadow.alpha_composite(img)
    shadow.save(path)


def caption_track(aligned, offsets, total):
    """Writes caption PNG states and an ffconcat timeline matching the final video."""
    from PIL import Image

    fpath = font_file()
    cdir = p("caps")
    os.makedirs(cdir, exist_ok=True)
    blank = os.path.join(cdir, "blank.png")
    Image.new("RGBA", (W, CAP_H), (0, 0, 0, 0)).save(blank)
    states = []  # (start, end, file)
    n = 0
    for sc, off in zip(aligned, offsets):
        gs = groups(sc["words"])
        for gi, g in enumerate(gs):
            g_end = gs[gi + 1][0]["t0"] if gi + 1 < len(gs) else min(g[-1]["t1"] + 0.35, sc["dur"] + GAP)
            texts = [w["w"] for w in g]
            for k, w in enumerate(g):
                s = off + w["t0"]
                e = off + (g[k + 1]["t0"] if k + 1 < len(g) else g_end)
                if k == 0:            # pop-in: two growing frames
                    for sc_ in (0.82, 0.93):
                        n += 1
                        f = os.path.join(cdir, f"c{n:04d}.png")
                        caption_png(texts, k, sc_, f, fpath)
                        states.append((s, s + 1 / FPS, f))
                        s += 1 / FPS
                n += 1
                f = os.path.join(cdir, f"c{n:04d}.png")
                caption_png(texts, k, 1.0, f, fpath)
                states.append((s, max(e, s + 1 / FPS), f))
    lines, t = ["ffconcat version 1.0"], 0.0
    for s, e, f in states:
        if s > t + 1e-3:
            lines += [f"file '{blank}'", f"duration {s - t:.4f}"]
            t = s
        if e <= t:
            continue
        lines += [f"file '{f}'", f"duration {e - t:.4f}"]
        t = e
    if total > t:
        lines += [f"file '{blank}'", f"duration {total - t:.4f}"]
    lines.append(f"file '{blank}'")
    track = p("captions.ffconcat")
    open(track, "w").write("\n".join(lines) + "\n")
    log(f"captions: {len(states)} states")
    return track


# ================================================================== render
MOTIONS = [
    ("1.0+0.09*on/{N}", "iw/2-(iw/zoom/2)", "ih/2-(ih/zoom/2)"),            # push in
    ("1.09-0.09*on/{N}", "iw/2-(iw/zoom/2)", "ih/2-(ih/zoom/2)"),           # pull out
    ("1.10", "(iw-iw/zoom)*on/{N}", "ih/2-(ih/zoom/2)"),                     # pan right
    ("1.10", "(iw-iw/zoom)*(1-on/{N})", "ih/2-(ih/zoom/2)"),                 # pan left
    ("1.10", "iw/2-(iw/zoom/2)", "(ih-ih/zoom)*(1-on/{N})"),                 # tilt up
]


MOTION_NAMES = {"push": 0, "pull": 1, "pan right": 2, "pan left": 3, "tilt": 4}


def scene_clip(i, dur_frames, motion=None):
    clip = p(f"clip_{i:02d}.mkv")
    if os.path.exists(clip):
        return clip
    k = next((v for n, v in MOTION_NAMES.items() if motion and n in motion.lower()), i % len(MOTIONS))
    z, x, y = (e.format(N=dur_frames) for e in MOTIONS[k])
    graph = (f"[0:v]scale={2 * W}:{2 * H}:flags=lanczos,"
             f"zoompan=z='{z}':x='{x}':y='{y}':d={dur_frames}:s={W}x{H}:fps={FPS},"
             f"eq=contrast=1.04:saturation=1.06,format=yuv420p[v];"
             f"[1:a]aresample=48000,apad[a]")
    tmp = p(f"clip_{i:02d}.part.mkv")
    sh([ffmpeg(), "-y", "-hide_banner", "-loglevel", "error", "-i", img_path(i), "-i", wav_path(i),
        "-filter_complex", graph, "-map", "[v]", "-map", "[a]", "-frames:v", str(dur_frames),
        "-t", f"{dur_frames / FPS:.4f}", "-c:v", "libx264", "-preset", "veryfast", "-crf", "16",
        "-c:a", "pcm_s16le", "-ar", "48000", "-ac", "1", tmp])
    os.replace(tmp, clip)
    return clip



# ================================================================== music bed (generated here: no licence issues)
SR_M = 48000
BPM = 92
CHORDS = [(57, 60, 64), (53, 57, 60), (48, 52, 55), (55, 59, 62)]   # Am  F  C  G  (midi notes)


def _hz(m):
    return 440.0 * 2 ** ((m - 69) / 12)


def music_bed(total, cuts, path):
    """Soft lo-fi bed (pad + plucks + light drums) and a whoosh on every scene cut, as one WAV."""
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
        out[a:a + L] += 0.9 * env.astype(np.float32) * x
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
    clips = [scene_clip(i, fr, plan["scenes"][i].get("motion")) for i, fr in enumerate(frames)]
    lst = p("clips.txt")
    open(lst, "w").writelines(f"file '{c}'\n" for c in clips)
    joined = p("joined.mkv")
    sh([ffmpeg(), "-y", "-hide_banner", "-loglevel", "error", "-f", "concat", "-safe", "0", "-i", lst,
        "-c", "copy", joined])
    track = caption_track(aligned, offsets, total)
    final = p("short.mp4")

    use_music = os.environ.get("MUSIC", "1") != "0"
    if use_music:
        bed = music_bed(total, offsets[1:], p("music.wav"))
        audio = (f"[2:a]volume={float(os.environ.get('MUSIC_VOL', '0.2')):.3f}[m];[0:a]asplit[v1][v2];"
                 f"[m][v2]sidechaincompress=threshold=0.03:ratio=6:attack=15:release=350[md];"
                 f"[v1][md]amix=inputs=2:duration=first:normalize=0,")
    else:
        bed, audio = None, "[0:a]"

    def encode(vcodec_args, passlog=None, pass_no=None):
        args = [ffmpeg(), "-y", "-hide_banner", "-loglevel", "error", "-i", joined,
                "-f", "concat", "-safe", "0", "-i", track] + (["-i", bed] if bed else []) + [
                "-filter_complex", f"[1:v]fps={FPS},format=rgba[c];[0:v][c]overlay=0:{CAP_Y}:eof_action=pass,"
                                   f"format=yuv420p[v];{audio}loudnorm=I=-14:TP=-1.5:LRA=11,aresample=48000[a]",
                "-map", "[v]", "-map", "[a]", "-t", f"{total:.3f}", "-r", str(FPS)] + vcodec_args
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
    if cmd in ("images-bg", "all") and gpu_count() > 0:
        start_worker(0)
    if cmd in ("voice", "all"):
        voice()
    if cmd in ("build", "all"):
        finish_images()
        render()
    log(f"{cmd} finished in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    signal.signal(signal.SIGPIPE, signal.SIG_DFL)
    main()
