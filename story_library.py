"""story_library.py - pick a never-repeated library entry for each episode and turn it into prompt text.

Reads library/{world,legend,arab,make}.jsonl.gz (built by build_library.py). Each episode gets one entry + one way of
telling it. The pair is saved as the episode's seed key "label|entry_id|angle"; give pick_seed() the seed keys of all
past episodes (newest first) and it never returns a used pair, and keeps the same entry away for `gap` episodes.
"""
import gzip
import json
import os
import random

LIB_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "library")

TALE_ANGLES = [
    "الحكاية الأصلية كما هي، الراوي يحكيها وأبطالها يتكلمون",
    "الحكاية من وجهة نظر شخصية ثانوية فيها",
    "الحكاية تصير اليوم في مدينة سعودية بنفس الأحداث",
    "ماذا لو تغيرت لحظة وحدة في الحكاية؟",
    "وش صار بعد نهاية الحكاية المعروفة",
    "الحكاية بالمقلوب: اللي كان غلطان يتعلم ويصير بطل",
    "ولد وبنت من اليوم يدخلون الحكاية بالغلط ويغيرون نهايتها",
    "واحد يحكيها للثاني ويغير تفاصيلها على مزاجه، والثاني يصحح له",
]
MAKE_ANGLES = [
    "رحلة الشي من أصله لين يوصل يدينا، خطوة خطوة",
    "ولد وبنت يصغرون ويمشون داخل المصنع مع الشي",
    "الشي نفسه يحكي قصته: كيف انصنع",
    "واحد يتحدى الثاني يرتب خطوات الصنع، وكل خطوة فيها مفاجأة",
    "زمان كيف كان الناس يسوونه، واليوم كيف ينصنع",
    "سؤال غريب عن الشي، وجوابه ينكشف في آخر الرحلة",
]
# pool name -> (label saved in the seed key, share of tale episodes)
TALE_POOLS = {"world": ("عالمية", 25), "legend": ("أسطورة", 20), "arab": ("عربية", 30)}
MAKE_LABEL = "كيف يصنع"

_CACHE = {}


def load_pool(name):
    """All entries of one library as dicts {i, t, s, x}; [] if the file is missing or broken."""
    if name not in _CACHE:
        rows = []
        try:
            with gzip.open(os.path.join(LIB_DIR, f"{name}.jsonl.gz"), "rt", encoding="utf-8") as f:
                for line in f:
                    try:
                        d = json.loads(line)
                    except ValueError:
                        continue
                    if d.get("i") and (d.get("t") or d.get("x")):
                        rows.append(d)
        except (OSError, EOFError):
            rows = []
        _CACHE[name] = rows
    return _CACHE[name]


def library_seed(label, pool, angles, seeds, rnd, gap=120):
    """One entry + one angle no earlier episode used; the same entry also waits `gap` episodes. None if no library."""
    items = load_pool(pool)
    if not items:
        return None
    used = set(seeds)
    told = {x.split("|")[1] for x in seeds if x.count("|") == 2 and x.split("|")[0] == label}
    recent = {x.split("|")[1] for x in seeds[:gap] if x.count("|") == 2}
    pick = None
    for _ in range(400):  # random tries first: the libraries hold thousands of entries
        it, a = rnd.choice(items), rnd.choice(angles)
        if f"{label}|{it['i']}|{a}" not in used and it["i"] not in recent:
            pick = (it, a)
            break
    if pick is None:
        combos = [(it, a) for it in items for a in angles if f"{label}|{it['i']}|{a}" not in used]
        pick = rnd.choice(combos) if combos else (rnd.choice(items), rnd.choice(angles))
    it, a = pick
    return {"key": f"{label}|{it['i']}|{a}", "note": prompt_note(label, pool, it, a, it["i"] in told), "title": it.get("t", "")}


def prompt_note(label, pool, it, angle, told_before):
    """The text given to the idea prompt and the script prompt: what to tell, from which source, and how."""
    again = "\nهذي انحكت قبل بطريقة ثانية في القناة، فخل الحلقة مختلفة تماماً عنها." if told_before else ""
    title, src, text = it.get("t", ""), it.get("s", ""), (it.get("x") or "")[:3500]
    if pool == "make":
        return (f"الحلقة عن كيف يُصنع: {title} (اكتب اسمه بالعربي).\nالزاوية: {angle}.\n"
                f"اذكر بس الخطوات المعروفة والمؤكدة لصنعه وبالترتيب الحقيقي، ولا تخترع خطوات، وبدون أرقام دقيقة إلا المشهورة.{again}")
    if src.startswith(("Legendary creature", "Mythical object")):
        what = "الكائن الأسطوري" if src.startswith("Legendary") else "الشي الأسطوري"
        origin = src.split("(", 1)[1].rstrip(")") if "(" in src else ""
        return (f"الحلقة حكاية خيالية كاملة عن {what}: «{title}»{' من ' + origin if origin else ''}.\nوصفه في الأساطير: {text}\n"
                f"طريقة السرد: {angle}.\nأبطال الحكاية يلقونه في مغامرة لها بداية وذروة ونهاية في نفس الحلقة، وشكله لطيف مو مخيف.{again}")
    if src == "مجمع الأمثال":
        return (f"الحلقة حكاية تمثّل المثل العربي: «{title}».\nمعناه وقصته: {text}\nطريقة السرد: {angle}.\n"
                f"الحكاية بأسلوب اليوم، وفي آخرها يُقال المثل.{again}")
    return (f"الحكاية ({label}{' - ' + src if src else ''}){': «' + title + '»' if title else ''}.\n"
            f"نصها الأصلي (ممكن يكون بلغة ثانية): {text}\nطريقة السرد: {angle}.\n"
            f"احكها بالسعودي مختصرة في 30 ثانية، والتزم بأحداثها إلا اللي تغيره طريقة السرد، وأبطالها يمثلون أدوارها. "
            f"أي شي فيها عنف أو ما يناسب العائلة بدّله بشي لطيف.{again}")


def pick_seed(kind, seeds, rnd):
    """kind "make" -> a how-it's-made entry; kind "story" -> a tale from one of the tale pools by share.
    Returns None when the caller should fall back to its own idea source (e.g. open fantasy mixes)."""
    if kind == "make":
        return library_seed(MAKE_LABEL, "make", MAKE_ANGLES, seeds, rnd)
    if kind == "story":
        pool = rnd.choices(list(TALE_POOLS), weights=[v[1] for v in TALE_POOLS.values()])[0]
        return library_seed(TALE_POOLS[pool][0], pool, TALE_ANGLES, seeds, rnd)
    return None


if __name__ == "__main__":  # self-test: 3,000 episodes, no repeated pair, no entry back within 120 episodes
    rnd, seeds = random.Random(1), []
    for n in range(3000):
        s = pick_seed(rnd.choice(["story", "make"]), seeds, rnd)
        seeds.insert(0, s["key"])
    ids = [k.split("|")[1] for k in seeds]
    print({p: len(load_pool(p)) for p in ("world", "legend", "arab", "make")})
    print("repeated pairs:", len(seeds) - len(set(seeds)),
          "| same entry within 120:", sum(1 for i, x in enumerate(ids) if x in ids[i + 1:i + 121]))
    print(pick_seed("story", [], random.Random(7))["note"][:300])
