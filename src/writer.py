"""Topic planning and script writing (Arabic, Gulf dialect) with strict JSON output."""
from __future__ import annotations

import json
import random
import re

from .config import LONG_SECTIONS, LONG_WORDS, SHORT_WORDS
from .llm import generate_json
from .visuals import EMOJI, FACES, ROLES, TEMPLATES, clean_emoji, clean_mood, clean_role

STYLE = """
الأسلوب:
- لهجة سعودية بيضاء مفهومة لكل العرب، دافئة وقريبة، جمل قصيرة وواضحة.
- معلومات صحيحة علمياً ومبسطة. لا تخترع أرقاماً أو نسباً أو أسماء دراسات أو باحثين. إذا ذكرت بحثاً فاكتب بصيغة عامة مثل "علماء النفس يلاحظون".
- لا تشخيص طبي ولا وعود علاجية. الهدف فهم السلوك وفائدة عملية.
- قصص من الحياة اليومية بأسماء خليجية (أبو فهد، أم سارة، ريم، خالد...).
- محتوى التربية موجّه للآباء والأمهات: الأب أو الأم هو بطل المشهد، والطفل داخل الموقف.
- كل جملة في "text" تُقرأ بصوت الراوي كما هي، فلا تضع فيها رموزاً أو إيموجي أو عناوين.
"""

VISUAL_RULES = f"""
لكل لقطة (beat) حقل "visual" يصف المشهد المرسوم:
- template واحد من: {", ".join(t for t in TEMPLATES)}
  * hook: افتتاحية بعنوان كبير وإيموجي.
  * character: شخصية أو شخصيتان مع فقاعة كلام قصيرة (bubble) تعبّر عن الموقف.
  * point: نقطة مرقّمة (number) مع عنوان قصير وإيموجي.
  * compare: مقارنة "wrong" (الخطأ) و"right" (الصح)، كل واحدة 2-6 كلمات.
  * fact: فكرة أساسية بعنوان كبير وسطر توضيح sub.
  * quote: جملة ذهبية قصيرة مع شخصية.
  * outro: الخاتمة ودعوة الاشتراك (آخر لقطة فقط).
- headline: عنوان المشهد 2-7 كلمات (ليس نسخة من النص).
- accent_word: كلمة واحدة من headline تُلوَّن (اختياري).
- sub: سطر توضيح قصير اختياري (حتى 8 كلمات).
- emoji: اسم واحد من هذه القائمة فقط: {", ".join(EMOJI)}
- characters: قائمة 0-2 شخصيات، كل شخصية {{"role": أحد [{", ".join(ROLES)}], "mood": أحد [{", ".join(FACES.keys())}]}}
- bubble: كلام الشخصية في الفقاعة (2-7 كلمات) للقالب character.
نوّع القوالب: لا تكرر نفس القالب أكثر من مرتين متتاليتين، واجعل نصف اللقطات تقريباً character أو compare لأنها الأقوى بصرياً.
"""


def _wc(s: str) -> int:
    return len(re.findall(r"\S+", s))


# ------------------------------------------------------------------ planning

def plan_day(trends: list[dict], history_topics: list[str], n_shorts: int = 3) -> dict:
    trend_lines = "\n".join(f"- {t['title']} ({t['views']:,} مشاهدة، {t['age_days']} يوم)" for t in trends[:30])
    hist = "\n".join(f"- {h}" for h in history_topics[-80:]) or "- لا يوجد بعد"
    prompt = f"""أنت مخطط محتوى لقناة يوتيوب عربية اسمها "عشان كذا" تشرح علم النفس والسلوك وتربية الأطفال للكبار بالرسوم.

هذه أكثر الفيديوهات العربية مشاهدة مؤخراً في المجال (للاسترشاد بما يجذب الجمهور، لا للنسخ):
{trend_lines}

مواضيع نشرناها سابقاً (ممنوع تكرارها أو تكرار فكرتها):
{hist}

المطلوب: خطة اليوم:
1) موضوع فيديو طويل (6-8 دقائق) قوي وفضولي، بزاوية أصلية غير موجودة في العناوين أعلاه.
2) {n_shorts} مواضيع Shorts مختلفة (كل واحد فكرة واحدة مدهشة تُشرح في أقل من دقيقة).
وزّع المواضيع بين علم النفس اليومي وتربية الأطفال.

أعد JSON فقط بهذا الشكل:
{{"long": {{"topic": "...", "angle": "...", "category": "psychology أو parenting"}},
  "shorts": [{{"topic": "...", "angle": "...", "category": "psychology أو parenting"}}]}}"""

    def ok(d):
        assert isinstance(d, dict) and d.get("long", {}).get("topic") and len(d.get("shorts", [])) >= n_shorts

    return generate_json(prompt, 0.95, ok)


# ------------------------------------------------------------------ writing

def write_long(item: dict) -> dict:
    lo, hi = LONG_WORDS
    prompt = f"""اكتب سكربت فيديو يوتيوب طويل لقناة "عشان كذا".
الموضوع: {item['topic']}
الزاوية: {item.get('angle', '')}
التصنيف: {item.get('category', 'psychology')}
{STYLE}
البنية:
- أول 3 لقطات: خطّاف قوي يطرح سؤالاً أو موقفاً مألوفاً ويعد المشاهد بإجابة.
- ثم 5 إلى 7 نقاط/أسباب، كل نقطة: شرح + مثال قصصي بشخصيات + فائدة عملية.
- خاتمة تلخص الفكرة بجملة ذهبية، ثم لقطة outro تدعو للاشتراك في "عشان كذا".
- طول النص المقروء كاملاً بين {lo} و{hi} كلمة.
- قسّم السكربت إلى {LONG_SECTIONS} أقسام (sections) متقاربة الطول، كل قسم 5-8 لقطات، وكل لقطة نصها جملة أو جملتان (8-30 كلمة).
{VISUAL_RULES}
البيانات الوصفية:
- title: عنوان يوتيوب فضولي جذاب حتى 70 حرفاً، يحتوي كلمة بحثية واضحة.
- description: وصف 3 فقرات قصيرة يلخص الفيديو ويحتوي كلمات البحث، ثم سطر: "اشترك في عشان كذا ليصلك كل جديد." ثم سطر: "المحتوى للتثقيف ولا يغني عن استشارة مختص." ثم 3-5 هاشتاقات.
- tags: 12-18 وسماً عربياً (وبعضها بالإنجليزية).
- thumb_text: نص الصورة المصغّرة 2-4 كلمات صادمة/فضولية.
- thumb_accent: كلمة من thumb_text تُلوّن.
- thumb_emoji: إيموجي من القائمة.
- thumb_role و thumb_mood: شخصية الصورة المصغّرة بتعبير قوي.

أعد JSON فقط:
{{"title":"...","description":"...","tags":["..."],"thumb_text":"...","thumb_accent":"...","thumb_emoji":"...","thumb_role":"...","thumb_mood":"...",
 "sections":[{{"beats":[{{"text":"...","visual":{{"template":"hook","headline":"...","accent_word":"...","sub":"","emoji":"brain","characters":[],"bubble":"","number":"","wrong":"","right":""}}}}]}}]}}"""

    def ok(d):
        assert d.get("title") and len(d.get("sections", [])) >= 3
        words = sum(_wc(b.get("text", "")) for s in d["sections"] for b in s.get("beats", []))
        assert words >= lo * 0.7, f"too short ({words} words)"

    return normalize(generate_json(prompt, 0.9, ok), long=True)


def write_short(item: dict) -> dict:
    lo, hi = SHORT_WORDS
    prompt = f"""اكتب سكربت YouTube Shorts عمودي لقناة "عشان كذا".
الموضوع: {item['topic']}
الزاوية: {item.get('angle', '')}
التصنيف: {item.get('category', 'psychology')}
{STYLE}
البنية:
- أول لقطة خطّاف صادم في جملة واحدة (أول 3 ثواني تحسم المشاهدة).
- ثم الشرح بمثال قصصي سريع، ثم فائدة عملية.
- آخر لقطة: سؤال للمشاهد أو "تابع عشان كذا عشان تعرف أكثر" (بدون قالب outro).
- 7 إلى 9 لقطات، وطول النص كاملاً بين {lo} و{hi} كلمة.
{VISUAL_RULES}
البيانات الوصفية:
- title: عنوان قصير فضولي حتى 60 حرفاً ثم " #shorts".
- description: سطران + 3 هاشتاقات منها #shorts.
- tags: 8-12 وسماً.

أعد JSON فقط:
{{"title":"...","description":"...","tags":["..."],"sections":[{{"beats":[{{"text":"...","visual":{{"template":"hook","headline":"...","accent_word":"","sub":"","emoji":"brain","characters":[],"bubble":"","number":"","wrong":"","right":""}}}}]}}]}}"""

    def ok(d):
        assert d.get("title") and d.get("sections")
        words = sum(_wc(b.get("text", "")) for s in d["sections"] for b in s.get("beats", []))
        assert words >= lo * 0.6, f"too short ({words} words)"

    d = normalize(generate_json(prompt, 0.9, ok), long=False)
    # a Short is voiced in one request: merge everything into a single section
    d["sections"] = [[b for sec in d["sections"] for b in sec]]
    return d


# ------------------------------------------------------------------ normalisation

def _clip_words(s: str, n: int) -> str:
    w = str(s or "").split()
    return " ".join(w[:n])


def normalize(d: dict, long: bool) -> dict:
    sections = []
    count = 0
    for sec in d.get("sections", []):
        beats = []
        for b in sec.get("beats", []):
            text = re.sub(r"\s+", " ", str(b.get("text", ""))).strip()
            if not text:
                continue
            v = b.get("visual", {}) or {}
            tpl = v.get("template", "character")
            if tpl not in TEMPLATES:
                tpl = "character"
            chars = []
            for c in (v.get("characters") or [])[:2]:
                if isinstance(c, dict):
                    chars.append({"role": clean_role(c.get("role")), "mood": clean_mood(c.get("mood"))})
            if tpl in ("character", "quote") and not chars:
                chars = [{"role": random.choice(["man", "woman", "father", "mother"]), "mood": "explaining"}]
            headline = _clip_words(v.get("headline", ""), 9)
            accent = str(v.get("accent_word", "") or "").strip()
            if accent and accent not in headline:
                accent = ""
            count += 1
            beats.append({
                "text": text,
                "template": tpl,
                "headline": headline,
                "accent_word": accent,
                "sub": _clip_words(v.get("sub", ""), 10),
                "emoji": clean_emoji(v.get("emoji")),
                "characters": chars,
                "bubble": _clip_words(v.get("bubble", ""), 9),
                "number": str(v.get("number", "") or "")[:3],
                "wrong": _clip_words(v.get("wrong", ""), 7),
                "right": _clip_words(v.get("right", ""), 7),
            })
        if beats:
            sections.append(beats)
    if not sections:
        raise ValueError("script has no beats")
    # outro only at the very end of long videos
    flat = [b for s in sections for b in s]
    for b in flat[:-1]:
        if b["template"] == "outro":
            b["template"] = "fact"
    if long and flat[-1]["template"] != "outro":
        flat[-1]["template"] = "outro"
    if not long and flat[-1]["template"] == "outro":
        flat[-1]["template"] = "fact"
    # number the point beats in order
    n = 0
    for b in flat:
        if b["template"] == "point":
            n += 1
            b["number"] = b["number"] if b["number"].strip().isdigit() else str(n)
    tags = [str(t).strip().lstrip("#") for t in d.get("tags", []) if str(t).strip()]
    title = re.sub(r"\s+", " ", str(d.get("title", ""))).strip()[:100]
    return {
        "title": title,
        "description": str(d.get("description", "")).strip()[:4800],
        "tags": tags[:20],
        "thumb_text": _clip_words(d.get("thumb_text", "") or title, 5),
        "thumb_accent": str(d.get("thumb_accent", "") or ""),
        "thumb_emoji": clean_emoji(d.get("thumb_emoji"), "exploding_head"),
        "thumb_role": clean_role(d.get("thumb_role") or "man"),
        "thumb_mood": clean_mood(d.get("thumb_mood") or "surprised"),
        "sections": sections,
    }


def words_in(script: dict) -> int:
    return sum(_wc(b["text"]) for s in script["sections"] for b in s)


def dumps(script: dict) -> str:
    return json.dumps(script, ensure_ascii=False, indent=1)
