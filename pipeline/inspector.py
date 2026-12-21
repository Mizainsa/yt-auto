"""Agent 7 of the engine: the character inspector.

Since 2026-12-21 the channel's characters are cartoon doodles (soft white bodies, thick black outlines) that no face
detector finds, so each character is looked for in the whole picture: the picture is cut into overlapping square
windows at three sizes, and every window is compared with the character portraits of this video (CLIP ViT-B/16
image features, open weights: github.com/openai/CLIP, MIT). A character's likeness in a picture is his best window
among the windows that look more like him than like anyone else in the video.

- A character named in the scene who is nowhere in the picture (likeness below SIM_FLOOR) fails the picture, and
  so does a character who seems drawn in three or more places (TWINS_FAIL).
- outliers(): over the whole video, a picture where a character is far below his own median likeness (OUTLIER_GAP)
  was drawn as someone else, and is redrawn (at most 4 scenes, by short.api_images).
SIM_FLOOR starts at 0.0 (log only) until real runs show where the doodle likeness of a wrong picture lies.

The model is downloaded by the workflow (CLIP_DIR); without it the inspector stays silent and passes everything.
"""
import os
import re
import threading

CLIP_DIR = os.environ.get("CLIP_DIR", "")
SIM_FLOOR = float(os.environ.get("INSPECT_SIM_FLOOR", "0.0"))   # likeness to the own portrait, below = not drawn
OUTLIER_GAP = float(os.environ.get("INSPECT_GAP", "0.06"))     # below the character's median in this video = other look
# Places a character seems drawn in, beyond the first, that fail a picture: test run 50734142266 had Sultan stacked
# two and three times (counted 2 and 3); a single Sultan counted 1 once (probe run 50730663326), so 1 only logs.
TWINS_FAIL = int(os.environ.get("INSPECT_TWINS_FAIL", "2"))
SIZES = (0.30, 0.45, 0.62)                                      # window side as a share of the picture width

_LOCK = threading.Lock()
_MODEL = []
_REFS = {}


def log(*a):
    print("[inspector]", *a, flush=True)


def _clip():
    if _MODEL:
        return _MODEL[0]
    with _LOCK:
        if _MODEL:
            return _MODEL[0]
        model = None
        if CLIP_DIR and os.path.isdir(CLIP_DIR):
            try:
                import torch
                from transformers import CLIPModel, CLIPProcessor
                torch.set_num_threads(2)
                model = (CLIPModel.from_pretrained(CLIP_DIR).eval(), CLIPProcessor.from_pretrained(CLIP_DIR))
                log("CLIP ready")
            except Exception as e:  # noqa: BLE001
                log(f"CLIP not available ({str(e)[:160]}): pictures pass unchecked")
                model = None
        else:
            log("no CLIP_DIR: pictures pass unchecked")
        _MODEL.append(model)
        return model


def _feats(pils):
    """Unit-length CLIP image features of a list of pictures (one row each)."""
    import torch
    m, pr = _clip()
    out = []
    with torch.no_grad():
        for k in range(0, len(pils), 32):
            f = m.get_image_features(**pr(images=pils[k:k + 32], return_tensors="pt"))
            f = getattr(f, "pooler_output", f)
            out.append(f / f.norm(dim=-1, keepdim=True))
    return torch.cat(out)


def _windows(im):
    """Overlapping square windows at SIZES, half a window apart: (PIL crops, boxes (x, y, side))."""
    w, h = im.size
    out, boxes = [], []
    for s in SIZES:
        side = int(s * w)
        step = max(side // 2, 1)
        for y in range(0, max(h - side, 0) + 1, step):
            for x in range(0, max(w - side, 0) + 1, step):
                out.append(im.crop((x, y, x + side, y + side)))
                boxes.append((x, y, side))
    return out, boxes


def _twins(boxes, sims, mine, best, near=0.03):
    """How many more places the character seems to be drawn: windows that look most like him, within `near` of his
    best likeness and not overlapping each other (logged for now, not failed: test run 50712676886 had Nouf and
    Sultan drawn twice; the critic sends such scenes back)."""
    spots = []
    for k in sorted(range(len(boxes)), key=lambda k: -float(sims[k])):
        if not bool(mine[k]) or float(sims[k]) < best - near:
            continue
        x, y, side = boxes[k]
        if any(x < bx + bs and bx < x + side and y < by + bs and by < y + side for bx, by, bs in spots):
            continue
        spots.append((x, y, side))
    return max(len(spots) - 1, 0)


def _ref_feat(path):
    """CLIP features of a character portrait (cached per file)."""
    if path not in _REFS:
        from PIL import Image
        try:
            _REFS[path] = _feats([Image.open(path).convert("RGB")])[0]
        except Exception as e:  # noqa: BLE001
            log(f"portrait {os.path.basename(path)} unreadable ({str(e)[:100]})")
            _REFS[path] = None
    return _REFS[path]


def check(im, plan, scene, refs_used=True, need=None):
    """(passed, score, notes, faces) for one picture.
    passed: False when a character named in the scene is nowhere in the picture (likeness below SIM_FLOOR, or
    below need[key] when the caller gives a minimum for that character); None when nothing could be checked.
    score: higher is better (the best of several draws is kept). faces: {key: {"sim": ..}}."""
    if _clip() is None:
        return None, 0.0, "unchecked", {}
    import torch
    import short
    in_scene = sorted(set(re.findall(r"\{([A-Z])\}", scene.get("img", ""))))
    keys = sorted(set((plan.get("speaker_keys") or short.FAMILY_KEYS).values()))
    refs = {k: short.ref_path(plan, k) for k in keys}
    refs = {k: _ref_feat(v) for k, v in refs.items() if v}
    refs = {k: v for k, v in refs.items() if v is not None}
    named = [k for k in in_scene if k in refs]
    if not named or not refs_used:
        return None, 0.0, "no portrait to compare", {}
    order = sorted(refs)
    crops, boxes = _windows(im.convert("RGB"))
    win = _feats(crops)                                        # windows x 512
    sims = win @ torch.stack([refs[k] for k in order]).T       # windows x characters
    top = sims.argmax(dim=1)
    faces, notes, passed, score = {}, [], True, 9.0
    for key in named:
        c = order.index(key)
        mine = sims[top == c, c]
        sim = float(mine.max()) if len(mine) else float(sims[:, c].max()) - 0.1   # never the best match anywhere
        floor = max(SIM_FLOOR, (need or {}).get(key, 0.0))
        if sim < floor:
            passed = False
        score = min(score, sim - floor)
        twins = _twins(boxes, sims[:, c], top == c, sim)
        if twins >= TWINS_FAIL:
            passed = False
            score = min(score, -0.5)
        faces[key] = {"sim": round(sim, 3), "twins": twins}
        notes.append(f"{key} likeness {sim:.2f}" + (f" drawn {twins + 1} times" if twins >= TWINS_FAIL else
                                                      f" twice? ({twins})" if twins else ""))
    return passed, score, ", ".join(notes), faces


def outliers(checks, gap=None, least=3):
    """Agent 7's second look, over the whole video: a character whose likeness in one picture is far below his own
    median in this video (other scenes) was drawn as someone else. Returns {scene: {key: minimum likeness}}."""
    import statistics
    gap = OUTLIER_GAP if gap is None else gap
    per = {}
    for i, c in checks.items():
        for key, d in (c.get("faces") or {}).items():
            if d.get("sim") is not None:
                per.setdefault(key, []).append((i, d["sim"]))
    out = {}
    for key, lst in per.items():
        if len(lst) < least:
            continue
        med = statistics.median(v for _, v in lst)
        for i, v in lst:
            if v < med - gap:
                out.setdefault(i, {})[key] = round(med - gap, 3)
    return out
