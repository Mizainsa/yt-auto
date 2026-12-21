"""Visual vocabulary shared by the script writer and the renderer."""
from __future__ import annotations

import hashlib
import random

from .config import EMOJI_DIR

EMOJI = sorted(p.stem for p in EMOJI_DIR.glob("*.svg"))

# Mood keys the writer may use -> Open Peeps face ids.
FACES = {
    "happy": "smileBig",
    "laugh": "smileLOL",
    "smile": "smile",
    "calm": "calm",
    "love": "lovingGrin1",
    "cheeky": "cheeky",
    "explaining": "explaining",
    "thinking": "serious",
    "suspicious": "suspicious",
    "surprised": "awe",
    "worried": "concerned",
    "scared": "concernedFear",
    "afraid": "fear",
    "sad": "solemn",
    "tired": "tired",
    "angry": "veryAngry",
    "furious": "rage",
    "annoyed": "contempt",
    "stressed": "hectic",
    "sleeping": "eyesClosed",
    "blank": "blank",
    "determined": "driven",
}

ROLES = ["father", "mother", "son", "daughter", "man", "woman", "grandpa", "grandma", "teen_boy", "teen_girl"]

TEMPLATES = ["hook", "character", "point", "compare", "fact", "quote", "outro"]

_SKINS = ["ffdbb4", "edb98a", "d08b5b", "ae5d29"]
_CLOTHES = ["e78276", "ffcf77", "fdea6b", "78e185", "9ddadb", "8fa7df", "e279c7"]

_ROLE_STYLE = {
    "father": {"head": ["short1", "short2", "short3", "short4", "short5", "flatTop", "pomp", "shaved2"], "beard": ["full", "full2", "full3", "goatee1", "chin"], "scale": 1.0},
    "man": {"head": ["short1", "short2", "short3", "short4", "flatTop", "pomp", "mediumStraight", "shaved1"], "beard": ["full", "goatee2", "moustache1", "chin", None], "scale": 1.0},
    "mother": {"head": ["hijab"], "beard": [None], "scale": 1.0},
    "woman": {"head": ["hijab", "hijab", "long", "bun", "mediumStraight"], "beard": [None], "scale": 1.0},
    "grandpa": {"head": ["grayShort", "noHair2", "turban"], "beard": ["full", "full4", "moustache6"], "scale": 1.0},
    "grandma": {"head": ["hijab", "grayBun"], "beard": [None], "scale": 1.0},
    "son": {"head": ["short2", "short3", "bangs", "flatTop", "short5"], "beard": [None], "scale": 0.72},
    "daughter": {"head": ["buns", "bun2", "long", "bangs2", "mediumBangs"], "beard": [None], "scale": 0.72},
    "teen_boy": {"head": ["short4", "pomp", "mohawk", "mediumStraight", "shaved3"], "beard": [None], "scale": 0.88},
    "teen_girl": {"head": ["hijab", "long", "bun", "mediumBangs2"], "beard": [None], "scale": 0.88},
}


def role_scale(role: str) -> float:
    return _ROLE_STYLE.get(role, _ROLE_STYLE["man"])["scale"]


def avatar_options(role: str, mood: str, seed: str) -> dict:
    """Deterministic Open Peeps options for a role/mood. Same seed -> same person."""
    style = _ROLE_STYLE.get(role, _ROLE_STYLE["man"])
    rnd = random.Random(int(hashlib.md5(f"{seed}:{role}".encode()).hexdigest()[:8], 16))
    beard = rnd.choice(style["beard"])
    opts = {
        "head": [rnd.choice(style["head"])],
        "face": [FACES.get(mood, "smile")],
        "skinColor": [rnd.choice(_SKINS)],
        "clothingColor": [rnd.choice(_CLOTHES)],
        "accessoriesProbability": 15 if role in ("father", "man", "grandpa", "grandma") else 0,
        "maskProbability": 0,
        "facialHairProbability": 100 if beard else 0,
    }
    if beard:
        opts["facialHair"] = [beard]
    if opts["accessoriesProbability"]:
        opts["accessories"] = ["glasses", "glasses2", "glasses4"]
    return opts


def clean_emoji(name: str | None, fallback: str = "brain") -> str:
    if not name:
        return fallback
    key = str(name).strip().lower().replace(" ", "_").replace("-", "_")
    if key in EMOJI:
        return key
    for e in EMOJI:
        if key in e or e in key:
            return e
    return fallback


def clean_mood(mood: str | None) -> str:
    m = (mood or "").strip().lower()
    return m if m in FACES else "smile"


def clean_role(role: str | None) -> str:
    r = (role or "").strip().lower()
    return r if r in ROLES else "man"
