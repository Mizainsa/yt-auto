"""Saudi calendar for the رانكد writers: today's Hijri date (Umm al-Qura, through hijridate), the family seasons
(Ramadan, Eid al-Fitr, Eid al-Adha), the national days, the school year 1448 and the weather season.

    python calendar_sa.py 2027-02-20      # what the writers would be told on that day

Only family life is used from the religious calendar (Ramadan nights, Eid clothes and visits): the channel makes
no religious content. School dates are the Ministry of Education calendar for 1448 (2026-2027) as published by
ajel.sa; outside that year no school line is given.
"""
from __future__ import annotations

import sys
from datetime import date, timedelta

try:
    from hijridate import Gregorian, Hijri
except ImportError:          # an engine without hijridate still gets the Gregorian occasions
    Gregorian = Hijri = None

AR_MONTHS = ["محرم", "صفر", "ربيع الأول", "ربيع الآخر", "جمادى الأولى", "جمادى الآخرة", "رجب", "شعبان",
             "رمضان", "شوال", "ذو القعدة", "ذو الحجة"]

# School year 1448 (students): ajel.sa school-calendar guide, checked 2026-12-17.
SCHOOL_1448 = [
    (date(2026, 8, 23), date(2026, 9, 22), "الدراسة (بداية العام الدراسي)"),
    (date(2026, 9, 23), date(2026, 9, 26), "إجازة اليوم الوطني"),
    (date(2026, 9, 27), date(2026, 11, 19), "الدراسة"),
    (date(2026, 11, 20), date(2026, 11, 28), "إجازة الخريف"),
    (date(2026, 11, 29), date(2027, 1, 2), "الدراسة"),
    (date(2027, 1, 3), date(2027, 1, 7), "اختبارات نهاية الفصل الأول"),
    (date(2027, 1, 8), date(2027, 1, 16), "إجازة منتصف العام"),
    (date(2027, 1, 17), date(2027, 2, 18), "الدراسة (الفصل الثاني)"),
    (date(2027, 2, 19), date(2027, 2, 22), "إجازة يوم التأسيس"),
    (date(2027, 2, 23), date(2027, 2, 25), "الدراسة في رمضان"),
    (date(2027, 2, 26), date(2027, 3, 13), "إجازة عيد الفطر"),
    (date(2027, 3, 14), date(2027, 5, 6), "الدراسة"),
    (date(2027, 5, 7), date(2027, 5, 22), "إجازة عيد الأضحى"),
    (date(2027, 5, 23), date(2027, 6, 24), "الدراسة (آخر العام والاختبارات)"),
    (date(2027, 6, 25), date(2027, 8, 21), "الإجازة الصيفية"),
]

# Fixed national days: (month, day, name, days of build-up before it)
NATIONAL = [(9, 23, "اليوم الوطني السعودي", 7), (2, 22, "يوم التأسيس", 7), (3, 11, "يوم العلم", 2)]

# Big dated events the whole country follows: (start, end, name, days of build-up, short name for "day N of")
# AFC Asian Cup 2027: Saudi Arabia hosts, 7 Jan - 5 Feb 2027, opening Saudi Arabia v Palestine at King Fahd stadium
# in Riyadh, final 5 Feb (AFC / okaz / aawsat, checked 2026-12-27).
EVENTS = [
    (date(2027, 1, 7), date(2027, 2, 5),
     "كأس آسيا 2027 في السعودية (الافتتاح السعودية ضد فلسطين في استاد الملك فهد بالرياض، والنهائي 5 فبراير)",
     10, "كأس آسيا"),
]

# What everyone is playing in this period (dated, so it drops out by itself): (from, until, line)
GAME_WAVES = [
    (date(2026, 11, 19), date(2027, 3, 31),
     "GTA 6 نزلت 19 نوفمبر على بلايستيشن 5 وإكس بوكس وصارت أكبر إطلاق ترفيهي في التاريخ: اللي يلعبها يتفاخر "
     "واللي ما عنده جهاز يتحسّر"),
    (date(2026, 12, 18), date(2027, 2, 28),
     "روبلوكس: أكثر الألعاب لعبًا في 2026 Brookhaven وSteal An Egg و99 Nights in the Forest وBlox Fruits، "
     "ولعبة الرعب Scary Shawarma Kiosk انتشرت عندنا، وWWE Fight or Ride نزلت 21 ديسمبر"),
]

# Outfits for the pictures (English, added to every scene prompt of that day)
OUTFIT = {
    "eid": "everyone wears new festive Eid clothes (the men a clean white thobe, the women a colourful new dress)",
    "national": "everyone wears green and white clothes with a plain green scarf, no writing or symbols on anything",
    "ramadan": "cosy Ramadan evening clothes, a glowing Ramadan lantern and warm string lights in the room",
    "winter": "warm winter clothes: hoodies, jackets and a winter shemagh",
}


def hijri(d: date):
    if Gregorian is None:
        return None
    return Gregorian(d.year, d.month, d.day).to_hijri()


def _hijri_day(y: int, m: int, day: int) -> date | None:
    try:
        return Hijri(y, m, day).to_gregorian()
    except Exception:  # noqa: BLE001  (outside the Umm al-Qura table)
        return None


def season(d: date) -> str:
    m = d.month
    if m in (12, 1, 2):
        return "الشتاء" + (" (المربعانية، أبرد أيام السنة)" if (m == 12 and d.day >= 7) or (m == 1 and d.day <= 15) else "")
    if m in (3, 4):
        return "الربيع (جو حلو وطلعات برية)"
    if m in (5, 6, 7, 8, 9):
        return "الصيف (حر شديد، المكيفات والسفر)"
    return "الخريف (الجو يبدأ يبرد)"


def occasions(d: date) -> list[dict]:
    """Occasions on or near day d: [{"key", "name", "days"}], days = days until it (0 = today, negative = it
    started that many days ago)."""
    out = []
    h = hijri(d)
    if h is not None:
        for y in (h.year, h.year + 1):
            for key, m, day, length, before, name in (("ramadan", 9, 1, 30, 10, "رمضان"),
                                                      ("eid", 10, 1, 3, 10, "عيد الفطر"),
                                                      ("eid", 12, 10, 4, 10, "عيد الأضحى")):
                start = _hijri_day(y, m, day)
                if start is None:
                    continue
                if key == "ramadan":            # 29 or 30 days: Ramadan ends the day before 1 Shawwal
                    end = _hijri_day(y, 10, 1)
                    length = (end - start).days if end else length
                days = (start - d).days
                if -length < days <= before:
                    out.append({"key": key, "name": name, "days": days})
    for m, day, name, before in NATIONAL:
        for y in (d.year, d.year + 1):
            days = (date(y, m, day) - d).days
            if -1 < days <= before:
                out.append({"key": "national", "name": name, "days": days})
    return sorted(out, key=lambda o: abs(o["days"]))


def school(d: date) -> str | None:
    for a, b, what in SCHOOL_1448:
        if a <= d <= b:
            return what
    return None


def describe(d: date | None = None) -> str:
    """The lines given to the writers (Arabic)."""
    d = d or date.today()
    h = hijri(d)
    lines = [f"اليوم {d.isoformat()}"
             + (f" الموافق {h.day} {AR_MONTHS[h.month - 1]} {h.year}هـ (تقويم أم القرى)" if h else "")
             + ("، ويوم إجازة نهاية الأسبوع" if d.weekday() in (4, 5) else "")]
    for o in occasions(d):
        if o["days"] > 0:
            lines.append(f"باقي {o['days']} يوم على {o['name']}")
        elif o["days"] == 0:
            lines.append(f"اليوم أول يوم في {o['name']}" if o["key"] != "national" else f"اليوم {o['name']}")
        else:
            lines.append(f"اليوم {1 - o['days']} من {o['name']}")
    for start, end, name, before, short in EVENTS:
        if 0 < (start - d).days <= before:
            lines.append(f"باقي {(start - d).days} يوم على {name}")
        elif d == start:
            lines.append(f"اليوم افتتاح {name}")
        elif start < d <= end:
            lines.append(f"اليوم {(d - start).days + 1} من {short} في السعودية (والنهائي {end.day} فبراير)")
    waves = [w for a, b, w in GAME_WAVES if a <= d <= b]
    if waves:
        lines.append("ترندات الألعاب الكبيرة هالفترة: " + " | ".join(waves))
    sc = school(d)
    if sc:
        lines.append(f"المدارس: {sc}")
    lines.append(f"الموسم: {season(d)}")
    return "؛ ".join(lines)


def big_day(d: date | None = None) -> str | None:
    """The occasion that makes today's video a seasonal one: Ramadan's first day, an Eid day, or a national day
    (or the day before it)."""
    d = d or date.today()
    for o in occasions(d):
        if o["key"] == "ramadan" and o["days"] == 0:
            return o["name"]
        if o["key"] == "eid" and o["days"] <= 0:
            return o["name"]
        if o["key"] == "national" and o["days"] in (0, 1) and o["name"] != "يوم العلم":
            return o["name"]
    for start, end, name, before, short in EVENTS:
        if d == start:
            return f"افتتاح {short} في السعودية"
    return None


def outfit(d: date | None = None) -> str | None:
    """What the characters wear in the pictures on day d, or None for everyday clothes."""
    d = d or date.today()
    occ = occasions(d)
    for key, near in (("eid", lambda o: o["days"] <= 0),
                      ("national", lambda o: o["days"] in (0, 1) and o["name"] != "يوم العلم"),
                      ("ramadan", lambda o: o["days"] <= 0)):
        if any(o["key"] == key and near(o) for o in occ):
            return OUTFIT[key]
    if d.month in (12, 1, 2):
        return OUTFIT["winter"]
    return None


if __name__ == "__main__":
    day = date.fromisoformat(sys.argv[1]) if len(sys.argv) > 1 else date.today()
    print(describe(day))
    print("big day:", big_day(day))
    print("outfit:", outfit(day))
