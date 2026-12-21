"""talking.py - make still cartoon shots talk, and burn captions that follow the voice word by word.

Proven tools (all free):
- The speaker's mouth (2026-12-21, the channel's doodle characters): every shot is drawn with the speaker talking
  (open mouth); the image model (Qwen-Image-Edit, called by short.py) draws it once more with that mouth closed;
  mouth_area() finds the one small spot that changed (the mouth) after aligning the drawings (OpenCV ECC) and
  matching their colours, and only that spot is pasted over the shot, so nothing else in the picture moves. Face detectors and LivePortrait find no face in
  these cartoon characters (YuNet on the new portraits: 0 of 15), so they are gone from the engine.
- Arabic wav2vec2 CTC model jonatasgrosman/wav2vec2-large-xlsr-53-arabic + torchaudio.functional.forced_align:
  exact start and end of every word of the known script inside the voice.
- libass karaoke tag \\k through ffmpeg's ass filter: the whole sentence is on screen in white and each word
  takes the speaker's color the moment it is spoken (checked with Arabic: right-to-left order, joined letters).

Everything here degrades instead of failing: no mouth found -> the shot stays still; no alignment -> words are timed by
their length; the video is always produced.
"""
import itertools
import math
import os
import re
import subprocess

import cv2
import numpy as np

ALIGN_MODEL = os.environ.get("ALIGN_DIR") or "jonatasgrosman/wav2vec2-large-xlsr-53-arabic"
LIP_RATIOS = (0.0, 1.0)  # mouth shapes per shot: closed, open (drawn by the image model)

_ALIGNER = None


def log(*a):
    print("[talking]", *a, flush=True)


# ---------------------------------------------------------------- the speaker's mouth (two drawings, one spot)
def _aligned(base, other):
    """`other` resized to `base` and warped onto it (the image model may shift or scale the whole picture a little)."""
    h, w = base.shape[:2]
    other = cv2.resize(other, (w, h), interpolation=cv2.INTER_AREA)
    s = 0.25
    a = cv2.resize(cv2.cvtColor(base, cv2.COLOR_BGR2GRAY), None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    b = cv2.resize(cv2.cvtColor(other, cv2.COLOR_BGR2GRAY), None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    warp = np.eye(2, 3, dtype=np.float32)
    try:
        _, warp = cv2.findTransformECC(a.astype(np.float32), b.astype(np.float32), warp, cv2.MOTION_AFFINE,
                                       (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 80, 1e-5), None, 5)
    except cv2.error:
        return other
    warp[:, 2] /= s
    return cv2.warpAffine(other, warp, (w, h), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                          borderMode=cv2.BORDER_REPLICATE)


def _matched(base, other):
    """`other` with the colours of `base` (mean and spread per channel): the image model's drawing may come back a
    little brighter or warmer all over (test run 50712676886: two shots «changed 50%»)."""
    o = other.astype(np.float32)
    b = base.astype(np.float32)
    for c in range(3):
        so, sb = o[..., c].std() + 1e-3, b[..., c].std()
        o[..., c] = (o[..., c] - o[..., c].mean()) * (sb / so) + b[..., c].mean()
    return np.clip(o, 0, 255).astype(np.uint8)


def _changed(a, b):
    d = cv2.absdiff(cv2.GaussianBlur(a, (5, 5), 0), cv2.GaussianBlur(b, (5, 5), 0)).max(axis=2)
    return (d > 40).astype(np.uint8)


def mouth_area(base, shots):
    """(mask, note): mask is 0..1 (HxWx1 float) over the one small spot where the drawings in `shots` differ from
    each other and from `base` (the speaker's mouth), or None with the reason. Rejects a drawing the image model
    changed all over, and a change that is not one compact spot in the upper part of the picture."""
    h, w = base.shape[:2]
    shots = [_matched(base, _aligned(base, s)) for s in shots]
    pics = [base] + shots
    changed = np.zeros((h, w), np.uint8)
    for x, y in itertools.combinations(range(len(pics)), 2):
        c = _changed(pics[x], pics[y])
        if c.mean() > 0.25:
            return None, f"the image model changed {c.mean():.0%} of the picture"
        changed |= c
    changed = cv2.morphologyEx(changed, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    changed = cv2.morphologyEx(changed, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15)))
    n, lab, st, cen = cv2.connectedComponentsWithStats(changed)
    # The open mouth of the channel's characters is red or pink inside; an eye or eyebrow the model also touched is
    # black or white (probe run 50730663326: a star drawn on Nouf's eye was the biggest change).
    hsv = cv2.cvtColor(base, cv2.COLOR_BGR2HSV)
    red = (((hsv[..., 0] <= 12) | (hsv[..., 0] >= 165)) & (hsv[..., 1] >= 70) & (hsv[..., 2] >= 50))
    best, area = 0, 0
    for k in range(1, n):
        x, y, bw, bh, a = st[k]
        if a < (0.012 * w) ** 2 or bw > 0.22 * w or bh > 0.22 * w or cen[k][1] > 0.8 * h:
            continue
        if x <= 1 or y <= 1 or x + bw >= w - 1 or y + bh >= h - 1:
            continue
        if red[lab == k].mean() < 0.06:
            continue
        if a > area:
            best, area = k, a
    if not best:
        return None, "no mouth-sized change with a red mouth"
    m = (lab == best).astype(np.uint8)
    m = cv2.dilate(m, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (int(0.05 * w) | 1,) * 2))
    m = cv2.GaussianBlur(m.astype(np.float32), (0, 0), 0.008 * w)[..., None]
    x, y, bw, bh, _ = st[best]
    return m, f"mouth at x={x} y={y} {bw}x{bh}px"


def mouth_shots(base_path, closed, out_dir, tag):
    """The shot twice: [mouth closed, mouth open]. The scene is drawn with the speaker talking (open mouth); the
    image model's second drawing `closed` (BGR) gives only its mouth spot. None when no mouth spot is found."""
    base = cv2.imread(base_path)
    m, note = mouth_area(base, [closed])
    if m is None:
        log(f"{tag}: {note}, shot stays still")
        return None
    log(f"{tag}: {note}")
    os.makedirs(out_dir, exist_ok=True)
    c = _matched(base, _aligned(base, closed))
    shut = (c.astype(np.float32) * m + base.astype(np.float32) * (1 - m)).astype(np.uint8)
    paths = [os.path.join(out_dir, f"{tag}_lip0.png"), os.path.join(out_dir, f"{tag}_lip1.png")]
    cv2.imwrite(paths[0], shut)
    cv2.imwrite(paths[1], base)
    return paths


def mouth_open(audio_path, spans, total, fps):
    """Mouth openness per video frame (0..1, in LIP_RATIOS steps) following the voice syllable by syllable.
    spans: [(start_s, end_s), ...] = first word start and last word end of every spoken line in the final track.
    Opens with each syllable and closes between them (loudness against the local 300 ms peak), scaled by the
    line's own loudness, glides over 5 frames and holds every mouth shape at least 100 ms: no flicker."""
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", audio_path, "-ac", "1", "-ar", "16000", "-f", "f32le", "-"],
                         capture_output=True, check=True).stdout
    x = np.frombuffer(raw, np.float32)
    hop = 160  # 10 ms
    env = np.sqrt(np.convolve(x ** 2, np.ones(hop) / hop, mode="same")[::hop])
    env = np.convolve(env, np.ones(6) / 6, mode="same")  # ~60 ms smoothing
    n = int(round(total * fps))
    open_ = np.zeros(n, np.float32)
    for s, e_ in spans:
        a = int(s * 100)
        b = min(int(e_ * 100), len(env) - 1)
        if b - a < 10:
            continue
        e = env[a:b]
        loud = np.percentile(e, 90) + 1e-6
        local = np.array([e[max(k - 15, 0):k + 16].max() for k in range(len(e))]) + 1e-6
        o = (np.clip((e / local - 0.35) / 0.65, 0, 1) * np.clip(e / loud * 1.4, 0, 1)) ** 0.8
        for f in range(int(a / 100 * fps), min(int(b / 100 * fps) + 1, n)):
            k = int(round(f / fps * 100)) - a
            if 0 <= k < len(o):
                open_[f] = max(open_[f], o[k])
    sm = np.convolve(open_, np.array([1, 2, 3, 2, 1], np.float32) / 9, mode="same")
    steps = len(LIP_RATIOS) - 1
    lv = np.round(sm * steps).astype(int)
    hold = max(1, int(round(0.1 * fps)))
    held, k = lv.copy(), 0
    while k < n:
        held[k:k + hold] = lv[k]
        k += hold
    return held.astype(np.float32) / steps


def level_image(levels, openness, frame):
    """Which of a shot's level images to draw at this frame (levels = mouth_shots() output, loaded with cv2.imread).
    Use the levels for EVERY frame of that shot, silent frames included (they get level 0 = closed): switching back
    to the original still makes the mouth jump."""
    o = float(openness[frame]) if 0 <= frame < len(openness) else 0.0
    return levels[int(round(o * (len(levels) - 1)))]


# ---------------------------------------------------------------- word times (forced alignment)
def approx_words(text, a, b):
    ws = text.split()
    weights = [max(len(re.sub(r"[^\w]", "", w)), 1) + 1.5 for w in ws]
    tot, t, out = sum(weights), a, []
    for w, k in zip(ws, weights):
        d = (b - a) * k / tot
        out.append((t, t + d, w))
        t += d
    return out


def _aligner():
    global _ALIGNER
    if _ALIGNER is None:
        from transformers import Wav2Vec2ForCTC, Wav2Vec2Processor, logging as tf_logging
        tf_logging.set_verbosity_error()
        _ALIGNER = (Wav2Vec2Processor.from_pretrained(ALIGN_MODEL), Wav2Vec2ForCTC.from_pretrained(ALIGN_MODEL).eval())
    return _ALIGNER


def align_words(text, wav_path, a=0.0, b=None, pad=0.2):
    """[(start_s, end_s, word), ...] for the exact spoken text inside [a, b] seconds of wav_path.
    Any failure falls back to approx_words, so captions never block a video."""
    try:
        import soundfile as sf
        import torch
        import torchaudio.functional as F
        proc, model = _aligner()
        audio, sr = sf.read(wav_path, dtype="float32")
        if audio.ndim > 1:
            audio = audio.mean(1)
        b = len(audio) / sr if b is None else b
        s0, s1 = max(0.0, a - pad), min(len(audio) / sr, b + pad)
        x = torch.from_numpy(audio[int(s0 * sr):int(s1 * sr)].copy())
        if sr != 16000:
            x = F.resample(x, sr, 16000)
        with torch.inference_mode():
            em = torch.log_softmax(model(x[None]).logits, -1)
        vocab = proc.tokenizer.get_vocab()
        words = text.split()
        keep = ["".join(c for c in w if c in vocab and c != "|") for w in words]
        idx = [i for i, w in enumerate(keep) if w]
        if not idx:
            raise ValueError("no alignable letters")
        toks = []
        for n, i in enumerate(idx):
            toks += [vocab[c] for c in keep[i]]
            if n < len(idx) - 1:
                toks.append(vocab["|"])
        if em.shape[1] < len(toks):
            raise ValueError("audio too short for text")
        ali, scores = F.forced_align(em, torch.tensor([toks], dtype=torch.int32), blank=vocab["<pad>"])
        spans = F.merge_tokens(ali[0], scores[0].exp())
        sec = x.shape[0] / 16000 / em.shape[1]
        times, k = {}, 0
        for n, i in enumerate(idx):
            m = len(keep[i])
            ws = spans[k:k + m]
            times[i] = (s0 + ws[0].start * sec, s0 + ws[-1].end * sec)
            k += m + (1 if n < len(idx) - 1 else 0)
        out, last = [], (a, a)
        for i, w in enumerate(words):
            t = times.get(i)
            if t is None:  # a "word" with no letters (emoji, punctuation) sticks to the previous one
                t = (last[1], last[1] + 0.05)
            out.append((round(t[0], 3), round(max(t[1], t[0] + 0.06), 3), w))
            last = t
        return out
    except Exception as e:  # noqa: BLE001 - timing is cosmetic; never fail the video
        log("align fallback:", str(e)[:120])
        b = b if b is not None else a + 0.3 * max(len(text.split()), 1)
        return approx_words(text, a, b)


# ---------------------------------------------------------------- karaoke captions
def _t(s):
    s = max(s, 0)
    return f"{int(s // 3600)}:{int(s % 3600 // 60):02d}:{s % 60:05.2f}"


def _bgr(hex_rgb):
    h = hex_rgb.lstrip("#")
    return f"&H00{h[4:6]}{h[2:4]}{h[0:2]}&"


def _clean(w):
    return w.replace("\\", "").replace("{", "").replace("}", "").strip()


SENTENCE_END = ("!", "?", "؟", ".", "،", ",", "…", ":", "؛")


def _screens(words, max_words):
    """Split one spoken line into the fewest screens of at most max_words. Cuts go after punctuation marks whenever
    they can (so «باقي خمس | ثواني» is never cut apart): first the fewest cuts inside a phrase, then the most even
    screens, avoiding a lonely unpunctuated word."""
    n = len(words)
    k = math.ceil(n / max_words)
    if k <= 1:
        return [words]
    best = None
    for cuts in itertools.combinations(range(1, n), k - 1):
        bounds = (0,) + cuts + (n,)
        sizes = [bounds[j + 1] - bounds[j] for j in range(k)]
        if max(sizes) > max_words:
            continue
        inside = sum(1 for c in cuts if not words[c - 1][2].endswith(SENTENCE_END))
        lonely = sum(1 for j, size in enumerate(sizes) if size == 1 and not words[bounds[j]][2].endswith(SENTENCE_END))
        cost = (inside, sum((size - n / k) ** 2 for size in sizes) + 8 * lonely)
        if best is None or cost < best[0]:
            best = (cost, bounds)
    b = best[1]
    return [words[b[j]:b[j + 1]] for j in range(k)]


def karaoke_ass(lines, path, width=1080, height=1920, font="Lalezar", max_words=7):
    """Write an .ass file: each spoken line shows as a whole sentence in white (long lines split into balanced
    screens of at most max_words), and every word turns the line's color at the exact moment it is spoken.
    lines: [{"words": [(start_s, end_s, word), ...] in final-video seconds, "color": "#FFD500"}, ...]."""
    size = round(height * 0.057)
    y = round(height * 0.755)
    head = f"""[Script Info]
ScriptType: v4.00+
PlayResX: {width}
PlayResY: {height}
WrapStyle: 0
ScaledBorderAndShadow: yes

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: K,{font},{size},&H0000D5FF,&H00FFFFFF,&H00451A0D,&H64000000,0,0,0,0,100,100,0,0,1,9,4,5,60,60,0,-1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""
    ev = []
    for li, line in enumerate(lines):
        words = [(a, b, _clean(w)) for a, b, w in line["words"] if _clean(w)]
        if not words:
            continue
        nxt_line = next((ln["words"][0][0] for ln in lines[li + 1:] if ln["words"]), None)
        groups = _screens(words, max_words)
        starts = [max(grp[0][0] - 0.12, 0.0) for grp in groups]
        for gi in range(1, len(groups)):  # the next screen starts exactly where this one ends: never two at once
            starts[gi] = max(starts[gi], groups[gi - 1][-1][1] + 0.02)
        for gi, grp in enumerate(groups):
            start = starts[gi]
            if gi + 1 < len(groups):
                end = starts[gi + 1]
            else:
                end = grp[-1][1] + 0.35
                if nxt_line is not None:
                    end = min(end, max(nxt_line - 0.15, grp[-1][1] + 0.05))
            parts = [f"{{\\k{max(0, round((grp[0][0] - start) * 100))}}}"]
            for k, (a, b, w) in enumerate(grp):
                stop = grp[k + 1][0] if k + 1 < len(grp) else b
                parts.append(f"{{\\k{max(1, round((stop - a) * 100))}}}{w}" + (" " if k + 1 < len(grp) else ""))
            tags = (f"{{\\an5\\pos({width // 2},{y})\\1c{_bgr(line.get('color', '#FFD500'))}\\fad(80,80)"
                    f"\\fscx85\\fscy85\\t(0,120,\\fscx100\\fscy100)}}")
            ev.append(f"Dialogue: 0,{_t(start)},{_t(end)},K,,0,0,0,,{tags}{''.join(parts)}")
    with open(path, "w", encoding="utf-8") as f:
        f.write(head + "\n".join(ev) + "\n")
    return path


def burn_captions(video_in, ass_path, video_out, fonts_dir):
    """Burn the .ass captions into the video with ffmpeg (fonts_dir holds Lalezar-Regular.ttf); audio is copied."""
    esc = ass_path.replace("\\", "/").replace(":", "\\:")
    fd = fonts_dir.replace("\\", "/").replace(":", "\\:")
    subprocess.run(["ffmpeg", "-y", "-hide_banner", "-loglevel", "error", "-i", video_in,
                    "-vf", f"ass='{esc}':fontsdir='{fd}'", "-c:v", "libx264", "-preset", "veryfast", "-crf", "20",
                    "-pix_fmt", "yuv420p", "-c:a", "copy", "-movflags", "+faststart", video_out], check=True)
    return video_out
