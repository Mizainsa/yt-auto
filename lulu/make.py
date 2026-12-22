"""One episode of Lulu's Little Mischief (@LuluLittleMischief), start to finish, on a GitHub runner:
1. Gemini writes the episode (English, one of the six series, never repeating earlier episodes),
2. Z-Image on ModelScope draws one 720x1248 still per scene,
3. Kaggle's free T4 x2 moves every still with Wan2.2-I2V (lulu/kernel_*.py), Real-ESRGAN brings it to 1080x1920,
4. Gemini TTS speaks every line (one fixed voice per character),
5. ffmpeg slows each clip to its lines, smooths it to 32 fps, adds the voices and big word captions.
Writes to LULU_OUT: short.mp4, meta.json, sheet.jpg, history.json, report.json. The workflow then puts the first
four on the lulu-out branch, where the channel's own uploader (Google Apps Script on the channel's account) finds it.
"""
import base64, datetime, hashlib, io, json, os, random, re, shutil, subprocess, sys, tempfile, time, wave

import numpy as np
from PIL import Image, ImageOps

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from cast import CAPTION_COLOURS, LOOKS, SERIES, STYLE, VOICE_FALLBACK, VOICES  # noqa: E402
from common import ImageServiceDown, draw_retry, gemini_json, log, say  # noqa: E402

OUT = os.environ.get("LULU_OUT", "lulu_out")
STATE = os.environ.get("LULU_STATE", "lulu_state")
WORK = os.path.join(OUT, "work")
KERNEL = "wondervault/lulu-motion"
BUDGET = 3.4 * 3600            # Kaggle time for the clips; the GitHub job ends at 345 minutes
IMG_W, IMG_H = 720, 1248       # the 480x832 shape of the motion model, drawn larger
FPS = 32
FONT_NAME = "Luckiest Guy"
SCENES = 6
SHORT_NAMES = {"LULU": "the little toddler girl", "MAX": "the boy", "MOM": "the mother", "DAD": "the father",
               "GRANDMA": "the grandmother", "BISCUIT": "the puppy"}
REPORT = {"started": datetime.datetime.utcnow().isoformat() + "Z"}


def sh(cmd, timeout=3600):
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    if r.returncode != 0:
        raise RuntimeError(f"{cmd[0]} failed: {r.stderr[-800:]}")
    return r.stdout


def save_report():
    json.dump(REPORT, open(os.path.join(OUT, "report.json"), "w"), indent=1, ensure_ascii=False)


# ------------------------------------------------------------------ the episode
WRITER = """You write ONE episode of the YouTube Shorts channel "Lulu's Little Mischief": 3D Pixar-style animated \
shorts about Lulu, a cute 3-year-old toddler girl whose innocent mischief drives her loving family crazy.
Audience: parents aged 25-45 in the US, UK, Canada and Australia, who laugh because they have lived it. The tone is \
warm, funny, relatable and wholesome: never mean, never gross, no danger to the child (no knives, fire, stoves, \
medicine, electricity, deep water, choking items, heights, cars), no brands, no real people, no scary moments.

The family (write them in the image and motion text ONLY as these tokens, exactly, with the braces):
{LULU} = Lulu, 3, the star. She talks like a toddler: 1-4 words a line ("Uh-oh!", "Lulu did it!", "Mine!", "Is \
cake!").
{MAX} = Max, 8, her big brother.
{MOM} = Mom.  {DAD} = Dad.  {GRANDMA} = Grandma.  {BISCUIT} = Biscuit, the family's puppy (he never talks).

This episode's series: "SERIES_NAME" — SERIES_ABOUT
This is episode EPISODE_NO of the series.
Earlier episodes of the channel (do NOT repeat their situation or joke): EARLIER

How a Short is built:
- Exactly 6 scenes. Each scene becomes ONE 5-second animated shot made from a single still picture, so each scene \
shows ONE simple, clear moment with small, natural movement that fits in 5 seconds (pouring, giggling, a slow head \
turn, hiding something behind the back, a gasp, a hug, a tiny dance). No cuts inside a scene, no complex action, \
no crowds; at most 3 characters in a picture, with the faces clearly visible.
- Scene 1 is the hook: open on the funniest or most surprising moment (the mess is already there, or a grown-up \
discovers something), so a viewer must keep watching to know how it happened. Scenes 2-5 tell how it happened and \
escalate. Scene 6 is the punchline: a sweet or funny twist that makes people replay and comment.
- Dialogue: short, natural, spoken American English. Each scene has 1 or 2 lines and at most 14 words in total, \
so it is spoken in about 5 seconds. Speakers: lulu, max, mom, dad, grandma, narrator. The narrator may speak at \
most twice in the episode; the family does most of the talking. Lines must be easy for a voice actor: no stage \
directions inside the text, no emojis, no sound words except simple ones like "Uh-oh!" or "Whoa!".
- "image": the still picture: the place (keep ONE home location style for the whole episode and repeat its key \
details in every scene so it looks the same), who is where, their expressions, the action frozen mid-moment, the \
camera (eye level, medium or medium-close shot), warm light. Use the tokens for the people. No text, signs or \
screens with writing in the picture.
- "motion": what moves during the 5 seconds and how the camera moves (slow push-in, gentle pan or still), using \
the tokens. Keep it small and natural.
- "title": a catchy YouTube title, at most 60 characters, curiosity and humor, one emoji at the end, no hashtags.
- "description": two short sentences about the moment plus one question that invites parents to comment.
- "tags": 8-12 search tags (lowercase).

Return ONLY this JSON:
{"title": "...", "description": "...", "tags": ["..."], "idea": "<one sentence: the situation and the twist>",
 "scenes": [{"image": "...", "motion": "...", "lines": [{"who": "mom", "text": "..."}]}]}"""


def validate_episode(ep):
    if not isinstance(ep, dict) or not ep.get("title") or len(ep["title"]) > 75:
        raise ValueError("title missing or too long")
    sc = ep.get("scenes")
    if not isinstance(sc, list) or len(sc) != SCENES:
        raise ValueError(f"need exactly {SCENES} scenes")
    for k, s in enumerate(sc):
        if not s.get("image") or not s.get("motion"):
            raise ValueError(f"scene {k + 1}: image or motion missing")
        if not re.search(r"\{(LULU|MAX|MOM|DAD|GRANDMA|BISCUIT)\}", s["image"]):
            raise ValueError(f"scene {k + 1}: no character token in the image")
        lines = s.get("lines") or []
        if not 1 <= len(lines) <= 2:
            raise ValueError(f"scene {k + 1}: needs 1 or 2 lines")
        words = 0
        for ln in lines:
            if ln.get("who") not in VOICES or not str(ln.get("text", "")).strip():
                raise ValueError(f"scene {k + 1}: bad line {ln}")
            words += len(str(ln["text"]).split())
        if words > 18:
            raise ValueError(f"scene {k + 1}: {words} words is too long for 5 seconds")


def pick_series(history):
    forced = os.environ.get("LULU_SERIES", "").strip()
    if forced:
        for s in SERIES:
            if forced in (s["key"], s["name"]):
                return s
    counts = {s["key"]: sum(1 for h in history if h.get("series") == s["key"]) for s in SERIES}
    last = history[-1]["series"] if history else None
    order = [s for s in SERIES if s["key"] != last] or SERIES
    return min(order, key=lambda s: (counts[s["key"]], SERIES.index(s)))


def expand(text, short=False):
    names = SHORT_NAMES if short else LOOKS
    return re.sub(r"\{(LULU|MAX|MOM|DAD|GRANDMA|BISCUIT)\}", lambda m: names[m.group(1)], text)


# ------------------------------------------------------------------ Kaggle
def kaggle(*args, timeout=600):
    r = subprocess.run(["kaggle", *args], capture_output=True, text=True, timeout=timeout)
    return r.returncode, (r.stdout + r.stderr).strip()


def push_motion(jobs):
    body = open(os.path.join(HERE, "kernel_main.py"), encoding="utf-8").read()
    worker = open(os.path.join(HERE, "kernel_worker.py"), encoding="utf-8").read()
    with tempfile.TemporaryDirectory() as d:
        open(os.path.join(d, "motion.py"), "w", encoding="utf-8").write(
            f"JOBS = {json.dumps(jobs)}\nBUDGET = {BUDGET}\nWORKER = {json.dumps(worker)}\n" + body)
        json.dump({"id": KERNEL, "title": "lulu-motion", "code_file": "motion.py", "language": "python",
                   "kernel_type": "script", "is_private": True, "enable_gpu": True, "enable_internet": True,
                   "machine_shape": "NvidiaTeslaT4", "dataset_sources": [], "competition_sources": [],
                   "kernel_sources": [], "model_sources": []}, open(os.path.join(d, "kernel-metadata.json"), "w"))
        code, out = kaggle("kernels", "push", "-p", d, "--accelerator", "NvidiaTeslaT4")
    log(f"kaggle push: {code} {out[-300:]}")
    if code != 0 or "error" in out.lower():
        raise RuntimeError(f"Kaggle push failed: {out[-300:]}")


def wait_motion(started):
    status = ""
    while time.time() - started < BUDGET + 2700:
        time.sleep(60)
        _, status = kaggle("kernels", "status", KERNEL, timeout=120)
        s = status.lower()
        if "complete" in s or "error" in s or "cancel" in s:
            break
    log(f"kaggle after {time.time() - started:.0f}s: {status[-200:]}")
    raw = os.path.join(WORK, "raw")
    os.makedirs(raw, exist_ok=True)
    code, out = kaggle("kernels", "output", KERNEL, "-p", raw, timeout=1200)
    if code != 0:
        log(f"kaggle output: {out[-300:]}")
    done = os.path.join(raw, "done.json")
    REPORT["kaggle"] = json.load(open(done)) if os.path.exists(done) else {"status": status[-300:]}
    REPORT["kaggle"]["status"] = status[-200:]
    save_report()
    return raw


# ------------------------------------------------------------------ sound and pictures
def wav_read(path):
    with wave.open(path, "rb") as r:
        sr, ch = r.getframerate(), r.getnchannels()
        x = np.frombuffer(r.readframes(r.getnframes()), "<i2").astype(np.float32) / 32768
    if ch > 1:
        x = x.reshape(-1, ch).mean(axis=1)
    if sr != 24000:
        x = np.interp(np.arange(0, len(x) * 24000 / sr) * sr / 24000, np.arange(len(x)), x).astype(np.float32)
    # trim silence at both ends
    idx = np.where(np.abs(x) > 0.01)[0]
    if len(idx):
        x = x[max(0, idx[0] - 600):idx[-1] + 2400]
    return x


def wav_write(path, x):
    y = (np.clip(x, -1, 1) * 32767).astype("<i2")
    with wave.open(path, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(24000)
        w.writeframes(y.tobytes())


def ass_time(t):
    t = max(0.0, t)
    return f"{int(t // 3600)}:{int(t % 3600 // 60):02d}:{t % 60:05.2f}"


def ass_text(s):
    return s.replace("\\", "").replace("{", "(").replace("}", ")").upper()


def scene_video(i, src_kind, src, dur, dst):
    """One scene of exactly `dur` seconds at 1080x1920, 32 fps, no sound."""
    if src_kind == "clip":
        n = float(sh(["ffprobe", "-v", "error", "-select_streams", "v:0", "-count_packets", "-show_entries",
                      "stream=nb_read_packets", "-of", "csv=p=0", src]).strip() or 81)
        length = n / 16.0
        f = min(max(dur / length, 1.0), 1.45)
        pad = max(0.0, dur - length * f) + 0.2
        vf = (f"setpts={f:.4f}*PTS,scale=1080:1920:force_original_aspect_ratio=increase:flags=lanczos,"
              f"crop=1080:1920,minterpolate=fps={FPS}:mi_mode=mci:mc_mode=aobmc:me_mode=bidir:vsbmc=1,"
              f"tpad=stop_mode=clone:stop_duration={pad:.2f},trim=duration={dur:.3f},setpts=PTS-STARTPTS,"
              "format=yuv420p")
        sh(["ffmpeg", "-y", "-v", "error", "-i", src, "-vf", vf, "-an", "-r", str(FPS), "-c:v", "libx264",
            "-preset", "medium", "-crf", "16", dst], timeout=2400)
    else:      # no clip came back: a slow push-in on the still
        frames = int(round(dur * FPS))
        vf = (f"scale=2160:3840:force_original_aspect_ratio=increase:flags=lanczos,crop=2160:3840,zoompan=z='min(1+0.0009*on,1.12)':"
              f"x='iw/2-(iw/zoom/2)':y='ih/2-(ih/zoom/2)':d={frames}:s=1080x1920:fps={FPS},format=yuv420p")
        sh(["ffmpeg", "-y", "-v", "error", "-loop", "1", "-i", src, "-vf", vf, "-frames:v", str(frames),
            "-c:v", "libx264", "-preset", "medium", "-crf", "16", dst], timeout=1200)


def main():
    os.makedirs(WORK, exist_ok=True)
    hist_path = os.path.join(STATE, "history.json")
    history = json.load(open(hist_path)) if os.path.exists(hist_path) else []
    series = pick_series(history)
    number = sum(1 for h in history if h.get("series") == series["key"]) + 1
    earlier = "; ".join(f"{h['title']} ({h.get('idea', '')})" for h in history[-40:]) or "none yet"
    prompt = (WRITER.replace("SERIES_NAME", series["name"]).replace("SERIES_ABOUT", series["about"])
              .replace("EPISODE_NO", str(number)).replace("EARLIER", earlier))
    ep = gemini_json(prompt, 0.95, validate_episode, tag="episode")
    json.dump(ep, open(os.path.join(WORK, "episode.json"), "w"), indent=1, ensure_ascii=False)
    REPORT.update({"series": series["key"], "episode": number, "title": ep["title"], "idea": ep.get("idea", "")})
    save_report()
    log(f"episode: {series['name']} {number}: {ep['title']} — {ep.get('idea', '')}")

    # stills
    base = random.randint(1, 10**6)
    stills, jobs = [], []
    for i, s in enumerate(ep["scenes"]):
        p = STYLE + expand(s["image"]) + ". No text, no letters, no watermark."
        try:
            img = draw_retry(p, base + i, f"{IMG_W}x{IMG_H}")
        except ImageServiceDown as e:
            raise SystemExit(f"the picture service refused the run: {e}")
        if img.size != (IMG_W, IMG_H):
            img = ImageOps.fit(img, (IMG_W, IMG_H), Image.LANCZOS)
        path = os.path.join(WORK, f"still_{i:02d}.png")
        img.save(path)
        stills.append(path)
        b = io.BytesIO()          # the motion model's own input size keeps the Kaggle script small
        img.resize((480, 832), Image.LANCZOS).save(b, "JPEG", quality=93)
        motion = (expand(s["motion"], short=True) + ". Pixar-style 3D animation, smooth natural motion, the same "
                  "characters with the same faces and clothes, the same room, no text")
        jobs.append({"i": i, "prompt": motion, "img": base64.b64encode(b.getvalue()).decode()})
        log(f"still {i}")
    sheet = Image.new("RGB", (3 * 240, 2 * 416), "white")
    for i, p in enumerate(stills):
        sheet.paste(Image.open(p).resize((240, 416)), ((i % 3) * 240, (i // 3) * 416))
    sheet.save(os.path.join(OUT, "sheet.jpg"), quality=88)

    started = time.time()
    push_motion(jobs)

    # voices while the clips are made
    voice_used = {}
    for i, s in enumerate(ep["scenes"]):
        for k, ln in enumerate(s["lines"]):
            v, style = VOICES[ln["who"]]
            out = os.path.join(WORK, f"line_{i:02d}_{k}.wav")
            voice_used[ln["who"]] = say(ln["text"].strip(), v, style, out, VOICE_FALLBACK.get(v))
    REPORT["voices"] = voice_used
    font_dir = os.path.join(WORK, "fonts")         # Luckiest Guy (Apache-2.0, Google Fonts), kept in lulu/
    os.makedirs(font_dir, exist_ok=True)
    shutil.copy(os.path.join(HERE, "LuckiestGuy-Regular.ttf"), font_dir)
    save_report()

    raw = wait_motion(started)

    # timing: each scene lasts as long as its lines (at least the clip's 5 seconds)
    audio, events, scene_files, t0 = [], [], [], 0.0
    used = {}
    for i, s in enumerate(ep["scenes"]):
        parts, cur, spans = [np.zeros(int(0.25 * 24000), np.float32)], 0.25, []
        for k, ln in enumerate(s["lines"]):
            x = wav_read(os.path.join(WORK, f"line_{i:02d}_{k}.wav"))
            spans.append((cur, cur + len(x) / 24000, ln))
            parts.append(x)
            cur += len(x) / 24000
            if k + 1 < len(s["lines"]):
                parts.append(np.zeros(int(0.22 * 24000), np.float32))
                cur += 0.22
        dur = max(cur + 0.45, 5.0)
        a = np.concatenate(parts)
        a = np.concatenate([a, np.zeros(int(dur * 24000) - len(a), np.float32)])
        audio.append(a)
        for st, en, ln in spans:
            words = str(ln["text"]).split()
            chunks = [words[j:j + 4] for j in range(0, len(words), 4)]
            per = (en - st) / max(1, len(words))
            c0 = st
            for ch in chunks:
                c1 = c0 + per * len(ch)
                events.append((t0 + c0, t0 + c1 + (0.25 if ch is chunks[-1] else 0.0), ln["who"], " ".join(ch)))
                c0 = c1
        src = next((os.path.join(raw, f"{p}_{i:02d}.mp4") for p in ("up", "clip")
                    if os.path.exists(os.path.join(raw, f"{p}_{i:02d}.mp4"))), None)
        dst = os.path.join(WORK, f"scene_{i:02d}.mp4")
        scene_video(i, "clip" if src else "still", src or stills[i], dur, dst)
        used[i] = "motion" if src else "still"
        scene_files.append(dst)
        t0 += dur
        log(f"scene {i}: {dur:.2f}s ({used[i]})")
    REPORT["scenes"] = used
    events.sort()
    for j in range(len(events) - 1):          # one caption on screen at a time
        if events[j][1] > events[j + 1][0] - 0.02:
            events[j] = (events[j][0], events[j + 1][0] - 0.02, events[j][2], events[j][3])
    if sum(1 for v in used.values() if v == "motion") < 4:
        REPORT["error"] = "fewer than 4 moving scenes came back from Kaggle"
        save_report()
        raise SystemExit(REPORT["error"])

    wav_write(os.path.join(WORK, "voice.wav"), np.concatenate(audio))
    with open(os.path.join(WORK, "list.txt"), "w") as f:
        for p in scene_files:
            f.write(f"file '{os.path.abspath(p)}'\n")
    sh(["ffmpeg", "-y", "-v", "error", "-f", "concat", "-safe", "0", "-i", os.path.join(WORK, "list.txt"),
        "-c", "copy", os.path.join(WORK, "video.mp4")])
    ass = ["[Script Info]", "ScriptType: v4.00+", "PlayResX: 1080", "PlayResY: 1920", "WrapStyle: 0", "",
           "[V4+ Styles]",
           "Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, "
           "Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, "
           "MarginL, MarginR, MarginV, Encoding",
           f"Style: Cap,{FONT_NAME},100,&H00FFFFFF,&H00FFFFFF,&H00000000,&H64000000,0,0,0,0,100,100,2,0,1,7,4,2,"
           "70,70,640,1", "", "[Events]",
           "Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text"]
    for st, en, who, text in events:
        col = CAPTION_COLOURS.get(who, "&H00FFFFFF")
        ass.append(f"Dialogue: 0,{ass_time(st)},{ass_time(en)},Cap,,0,0,0,,"
                   f"{{\\c{col}\\fscx78\\fscy78\\t(0,90,\\fscx100\\fscy100)}}{ass_text(text)}")
    open(os.path.join(WORK, "captions.ass"), "w", encoding="utf-8").write("\n".join(ass) + "\n")
    final = os.path.join(OUT, "short.mp4")
    sh(["ffmpeg", "-y", "-v", "error", "-i", os.path.join(WORK, "video.mp4"), "-i", os.path.join(WORK, "voice.wav"),
        "-vf", f"ass={os.path.join(WORK, 'captions.ass')}:fontsdir={font_dir}",
        "-af", "loudnorm=I=-14:TP=-1.5:LRA=11,aresample=48000", "-c:v", "libx264", "-preset", "medium",
        "-crf", "20", "-maxrate", "8M", "-bufsize", "16M", "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "192k", "-shortest", "-movflags", "+faststart",
        final], timeout=2400)
    length = float(sh(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", final]))
    digest = hashlib.sha256(open(final, "rb").read()).hexdigest()
    tags = [str(t).strip().lstrip("#") for t in ep.get("tags", []) if str(t).strip()][:15]
    desc = (ep.get("description", "").strip() + f"\n\n{series['name']} • Episode {number}\n\n"
            "#shorts #funny #toddler #animation #family #momlife #cartoon")
    meta = {"title": ep["title"].strip(), "description": desc, "tags": tags, "sha256": digest,
            "made_at": datetime.datetime.utcnow().isoformat() + "Z", "series": series["key"], "episode": number,
            "seconds": round(length, 1), "idea": ep.get("idea", "")}
    json.dump(meta, open(os.path.join(OUT, "meta.json"), "w"), indent=1, ensure_ascii=False)
    history.append({k: meta[k] for k in ("title", "series", "episode", "made_at", "idea", "sha256")})
    json.dump(history, open(os.path.join(OUT, "history.json"), "w"), indent=1, ensure_ascii=False)
    REPORT.update({"done": True, "seconds": meta["seconds"], "sha256": digest})
    save_report()
    log(f"done: {meta['title']} ({meta['seconds']}s)")


if __name__ == "__main__":
    try:
        main()
    except SystemExit:
        raise
    except Exception as e:  # noqa: BLE001
        import traceback
        REPORT["error"] = traceback.format_exc()[-2000:]
        save_report()
        raise
