"""Turns a script (beats + timings + audio) into an MP4.

Pipeline: Chromium renders each beat into layers (background + one transparent
layer per element) -> OpenCV animates the layers frame by frame (entrances,
gentle character motion, slow zoom, captions) -> frames are piped to ffmpeg.
"""
from __future__ import annotations

import json
import math
import subprocess
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .config import FONTS, FPS, ROOT
from .scenes import build_beat_html, build_thumbnail_html
from .util import log
from .visuals import avatar_options

# ---------------------------------------------------------------- avatars

def make_avatars(requests: dict[str, dict]) -> dict[str, str]:
    """requests: key -> {role, mood, seed}. Returns key -> SVG markup."""
    if not requests:
        return {}
    items = [{"id": k, "seed": v["seed"], "options": avatar_options(v["role"], v["mood"], v["seed"])}
             for k, v in requests.items()]
    res = subprocess.run(["node", str(ROOT / "tools" / "avatar.mjs")], input=json.dumps(items).encode(),
                         capture_output=True, check=True, cwd=str(ROOT))
    return json.loads(res.stdout.decode())


def collect_avatar_requests(beats: list[dict], video_seed: str) -> dict[str, dict]:
    reqs = {}
    for b in beats:
        for ch in b.get("characters", []):
            key = f"{ch['role']}__{ch['mood']}"
            ch["key"] = key
            reqs[key] = {"role": ch["role"], "mood": ch["mood"], "seed": f"{video_seed}-{ch['role']}"}
    return reqs

# ---------------------------------------------------------------- layers (Chromium)

_LAYER_JS = """
() => {
  fitAll();
  const els = Array.from(document.querySelectorAll('.el'));
  return els.map((e, i) => { const r = e.getBoundingClientRect();
    return {i, anim: e.dataset.anim || 'fade', char: e.classList.contains('char') || !!e.querySelector('.char'),
            x: r.left, y: r.top, w: r.width, h: r.height}; });
}
"""


def _launch(p):
    try:
        return p.chromium.launch(channel="chrome", args=["--allow-file-access-from-files"])
    except Exception:
        return p.chromium.launch(args=["--allow-file-access-from-files"])


def render_layers(beats: list[dict], pal: dict, size: tuple[int, int], workdir: Path, video_seed: int,
                  avatars: dict[str, str]) -> list[dict]:
    from playwright.sync_api import sync_playwright

    w, h = size
    workdir.mkdir(parents=True, exist_ok=True)
    out = []
    with sync_playwright() as p:
        browser = _launch(p)
        page = browser.new_page(viewport={"width": w, "height": h}, device_scale_factor=1)
        for bi, beat in enumerate(beats):
            html = build_beat_html(beat, pal, size, video_seed * 1000 + bi, avatars)
            hp = workdir / f"beat_{bi:03d}.html"
            hp.write_text(html, encoding="utf-8")
            page.goto(hp.as_uri())
            page.evaluate("document.fonts.ready")
            page.wait_for_timeout(60)
            meta = page.evaluate(_LAYER_JS)
            # background
            page.evaluate("document.querySelectorAll('.el').forEach(e=>e.style.visibility='hidden')")
            bgp = workdir / f"b{bi:03d}_bg.png"
            page.screenshot(path=str(bgp), full_page=False)
            page.evaluate("document.getElementById('bg').style.visibility='hidden'")
            layers = []
            for m in meta:
                page.evaluate(f"document.querySelectorAll('.el').forEach((e,i)=>e.style.visibility=(i=={m['i']})?'visible':'hidden')")
                lp = workdir / f"b{bi:03d}_l{m['i']}.png"
                page.screenshot(path=str(lp), omit_background=True, full_page=False)
                layers.append({**m, "path": str(lp)})
            page.evaluate("document.getElementById('bg').style.visibility='visible'")
            out.append({"bg": str(bgp), "layers": layers})
        browser.close()
    return out


def render_thumbnail(text: str, accent_word: str | None, emoji: str, avatar_svg: str, pal: dict, path: Path) -> Path:
    from playwright.sync_api import sync_playwright

    html = build_thumbnail_html(text, accent_word, emoji, avatar_svg, pal)
    hp = path.with_suffix(".html")
    hp.write_text(html, encoding="utf-8")
    with sync_playwright() as p:
        browser = _launch(p)
        page = browser.new_page(viewport={"width": 1280, "height": 720})
        page.goto(hp.as_uri())
        page.evaluate("document.fonts.ready")
        page.wait_for_timeout(80)
        page.screenshot(path=str(path), type="jpeg", quality=92)
        browser.close()
    return path

# ---------------------------------------------------------------- captions (Pillow + raqm)

def split_caption_chunks(text: str, max_words: int) -> list[str]:
    words = text.split()
    chunks, cur = [], []
    for wd in words:
        cur.append(wd)
        end_punct = wd[-1:] in "،.؟!:؛"
        if len(cur) >= max_words or (end_punct and len(cur) >= max(2, max_words // 2)):
            chunks.append(" ".join(cur))
            cur = []
    if cur:
        if chunks and len(cur) <= 1:
            chunks[-1] += " " + cur[0]
        else:
            chunks.append(" ".join(cur))
    return chunks


def render_caption(text: str, size: tuple[int, int], pal: dict) -> tuple[np.ndarray, int, int]:
    w, h = size
    vertical = h > w
    fsize = 74 if vertical else 54
    font = ImageFont.truetype(str(FONTS / "Tajawal-ExtraBold.ttf"), fsize, layout_engine=ImageFont.Layout.RAQM)
    maxw = int(w * (0.86 if vertical else 0.80))
    # wrap into at most 2 lines
    words = text.split()
    lines, cur = [], ""
    for wd in words:
        trial = (cur + " " + wd).strip()
        if font.getlength(trial, direction="rtl") <= maxw or not cur:
            cur = trial
        else:
            lines.append(cur)
            cur = wd
    if cur:
        lines.append(cur)
    lines = lines[:2]
    lh = int(fsize * 1.35)
    tw = int(max(font.getlength(l, direction="rtl") for l in lines))
    padx, pady = 34, 18
    bw, bh = tw + 2 * padx, lh * len(lines) + 2 * pady
    img = Image.new("RGBA", (bw, bh), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    d.rounded_rectangle([0, 0, bw - 1, bh - 1], radius=28, fill=(15, 18, 35, 200))
    text_color = (255, 214, 0, 255) if vertical else (255, 255, 255, 255)
    for i, l in enumerate(lines):
        lw = font.getlength(l, direction="rtl")
        x = (bw - lw) / 2
        y = pady + i * lh + (lh - fsize) / 2 - fsize * 0.12
        d.text((x, y), l, font=font, fill=text_color, direction="rtl", language="ar",
               stroke_width=2 if vertical else 0, stroke_fill=(0, 0, 0, 255))
    arr = cv2.cvtColor(np.array(img), cv2.COLOR_RGBA2BGRA)
    cx = (w - bw) // 2
    cy = 1330 if vertical else 1080 - bh - 34
    return arr, cx, cy

# ---------------------------------------------------------------- compositing helpers

def _load_layer(path: str) -> tuple[np.ndarray, int, int] | None:
    img = cv2.imread(path, cv2.IMREAD_UNCHANGED)
    if img is None or img.shape[2] != 4:
        return None
    a = img[:, :, 3]
    ys, xs = np.where(a > 0)
    if len(xs) == 0:
        return None
    x0, x1, y0, y1 = xs.min(), xs.max() + 1, ys.min(), ys.max() + 1
    return np.ascontiguousarray(img[y0:y1, x0:x1]), int(x0), int(y0)


def _blend(dst: np.ndarray, src: np.ndarray, x: int, y: int, alpha_mul: float = 1.0) -> None:
    H, W = dst.shape[:2]
    h, w = src.shape[:2]
    x0, y0 = max(x, 0), max(y, 0)
    x1, y1 = min(x + w, W), min(y + h, H)
    if x1 <= x0 or y1 <= y0:
        return
    s = src[y0 - y:y1 - y, x0 - x:x1 - x]
    a = s[:, :, 3:4].astype(np.uint16)
    if alpha_mul < 0.999:
        a = (a * int(alpha_mul * 256)) >> 8
    region = dst[y0:y1, x0:x1].astype(np.uint16)
    out = (s[:, :, :3].astype(np.uint16) * a + region * (255 - a)) // 255
    dst[y0:y1, x0:x1] = out.astype(np.uint8)


def _ease_out_back(t: float) -> float:
    c1, c3 = 1.70158, 2.70158
    t = min(max(t, 0.0), 1.0)
    return 1 + c3 * (t - 1) ** 3 + c1 * (t - 1) ** 2


def _ease_out_cubic(t: float) -> float:
    t = min(max(t, 0.0), 1.0)
    return 1 - (1 - t) ** 3


ENTER = 0.5      # seconds an entrance takes
STAGGER = 0.2    # delay between elements


def _element_state(anim: str, t: float):
    """Returns (scale, dx, dy, alpha) for an element t seconds after its start."""
    if t <= 0:
        return 1.0, 0.0, 0.0, 0.0
    p = t / ENTER
    if p >= 1:
        return 1.0, 0.0, 0.0, 1.0
    alpha = min(1.0, t / (ENTER * 0.6))
    if anim == "pop":
        return 0.55 + 0.45 * _ease_out_back(p), 0.0, 0.0, alpha
    if anim == "rise":
        return 1.0, 0.0, 70 * (1 - _ease_out_cubic(p)), alpha
    if anim == "slide-r":
        return 1.0, 160 * (1 - _ease_out_cubic(p)), 0.0, alpha
    if anim == "slide-l":
        return 1.0, -160 * (1 - _ease_out_cubic(p)), 0.0, alpha
    return 1.0, 0.0, 0.0, min(1.0, t / ENTER)

# ---------------------------------------------------------------- main compositor

def compose_video(layer_sets: list[dict], beats: list[dict], pal: dict, size: tuple[int, int],
                  audio_path: Path, out_path: Path, total_dur: float) -> Path:
    w, h = size
    vertical = h > w
    n_frames = int(math.ceil(total_dur * FPS))
    max_words = 4 if vertical else 7

    # Pre-load per beat assets
    prepared = []
    for bi, (ls, beat) in enumerate(zip(layer_sets, beats)):
        bg = cv2.imread(ls["bg"], cv2.IMREAD_COLOR)
        els = []
        for k, m in enumerate(ls["layers"]):
            got = _load_layer(m["path"])
            if got is None:
                continue
            img, x0, y0 = got
            els.append({"img": img, "x": x0, "y": y0, "anim": m["anim"], "char": m["char"], "delay": 0.1 + k * STAGGER,
                        "phase": (bi * 1.7 + k) % 6.28})
        # captions timed across the beat
        chunks = split_caption_chunks(beat["text"], max_words)
        total_chars = sum(len(c) for c in chunks) or 1
        caps, t0 = [], beat["start"]
        dur = beat["end"] - beat["start"]
        for c in chunks:
            d = dur * len(c) / total_chars
            arr, cx, cy = render_caption(c, size, pal)
            caps.append({"img": arr, "x": cx, "y": cy, "start": t0, "end": t0 + d})
            t0 += d
        prepared.append({"bg": bg, "els": els, "caps": caps, "start": beat["start"], "end": beat["end"],
                         "zoom_dir": 1 if bi % 2 == 0 else -1})

    cmd = ["ffmpeg", "-y", "-loglevel", "error",
           "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{w}x{h}", "-r", str(FPS), "-i", "-",
           "-i", str(audio_path),
           "-map", "0:v", "-map", "1:a",
           "-c:v", "libx264", "-preset", "veryfast", "-crf", "20", "-pix_fmt", "yuv420p",
           "-c:a", "aac", "-b:a", "192k", "-ar", "48000",
           "-movflags", "+faststart", "-shortest", str(out_path)]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)

    bi = 0
    prev_last = None
    static_cache: dict = {}
    trans_frames = int(0.18 * FPS)
    try:
        for fi in range(n_frames):
            t = fi / FPS
            while bi < len(prepared) - 1 and t >= prepared[bi + 1]["start"]:
                bi += 1
                static_cache = {}
            pb = prepared[bi]
            lt = t - pb["start"]
            # elements whose entrance is over and that do not move -> cached base
            done = tuple(i for i, e in enumerate(pb["els"]) if (lt - e["delay"]) >= ENTER and not e["char"])
            base = static_cache.get(done)
            if base is None:
                base = pb["bg"].copy()
                for i in done:
                    e = pb["els"][i]
                    _blend(base, e["img"], e["x"], e["y"])
                static_cache = {done: base}
            frame = base.copy()
            for i, e in enumerate(pb["els"]):
                if i in done:
                    continue
                st = lt - e["delay"]
                s, dx, dy, a = _element_state(e["anim"], st)
                if a <= 0:
                    continue
                img = e["img"]
                if e["char"]:
                    dy += 6 * math.sin(2 * math.pi * 0.45 * lt + e["phase"])
                if abs(s - 1.0) > 0.003:
                    nh, nw = max(1, int(img.shape[0] * s)), max(1, int(img.shape[1] * s))
                    img = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)
                    x = int(e["x"] + (e["img"].shape[1] - nw) / 2 + dx)
                    y = int(e["y"] + (e["img"].shape[0] - nh) / 2 + dy)
                else:
                    x, y = int(round(e["x"] + dx)), int(round(e["y"] + dy))
                _blend(frame, img, x, y, a)
            # slow zoom across the beat
            bd = max(0.5, pb["end"] - pb["start"])
            z = 1.0 + 0.035 * (lt / bd if pb["zoom_dir"] > 0 else 1 - lt / bd)
            if z > 1.001:
                M = cv2.getRotationMatrix2D((w / 2, h / 2), 0, z)
                frame = cv2.warpAffine(frame, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
            # quick crossfade from previous beat
            if prev_last is not None and lt < trans_frames / FPS and bi > 0:
                a = lt / (trans_frames / FPS)
                frame = cv2.addWeighted(frame, a, prev_last, 1 - a, 0)
            for c in pb["caps"]:
                if c["start"] <= t < c["end"]:
                    _blend(frame, c["img"], c["x"], c["y"])
                    break
            if bi < len(prepared) - 1 and t + 1 / FPS >= prepared[bi + 1]["start"]:
                prev_last = frame
            proc.stdin.write(frame.tobytes())
    finally:
        proc.stdin.close()
        rc = proc.wait()
    if rc != 0:
        raise RuntimeError(f"ffmpeg failed with code {rc}")
    log(f"rendered {out_path.name}: {n_frames} frames")
    return out_path
