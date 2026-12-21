"""Builds one HTML page per beat. Every animated element carries class "el"
so the renderer can capture it as its own transparent layer."""
from __future__ import annotations

import html
import random

from .config import CHANNEL_HANDLE, CHANNEL_NAME, EMOJI_DIR, FONTS
from .visuals import role_scale


def _esc(s: str | None) -> str:
    return html.escape(str(s or "").strip())


def _font_faces() -> str:
    faces = [
        ("Lalezar", "Lalezar-Regular.ttf", 400),
        ("Tajawal", "Tajawal-Medium.ttf", 500),
        ("Tajawal", "Tajawal-Bold.ttf", 700),
        ("Tajawal", "Tajawal-ExtraBold.ttf", 800),
    ]
    return "\n".join(
        f"@font-face{{font-family:'{n}';src:url('{(FONTS / f).as_uri()}');font-weight:{w};}}" for n, f, w in faces
    )


def _svg_uri(svg: str) -> str:
    import base64
    return "data:image/svg+xml;base64," + base64.b64encode((svg or "<svg xmlns='http://www.w3.org/2000/svg'/>").encode()).decode()


def _emoji_img(name: str, cls: str, size: int) -> str:
    uri = (EMOJI_DIR / f"{name}.svg").as_uri()
    return f'<img class="{cls}" src="{uri}" style="width:{size}px;height:{size}px">'


def _bg(pal: dict, seed: int, w: int, h: int) -> str:
    rnd = random.Random(seed)
    blobs = []
    for color in (pal["accent"], pal["accent2"], pal["accent3"]):
        r = rnd.randint(int(min(w, h) * 0.18), int(min(w, h) * 0.36))
        x = rnd.randint(-r // 2, w - r // 2)
        y = rnd.randint(-r // 2, h - r // 2)
        blobs.append(
            f'<div class="blob" style="width:{2*r}px;height:{2*r}px;left:{x-r}px;top:{y-r}px;background:{color}"></div>'
        )
    return "".join(blobs)


CSS = """
*{margin:0;padding:0;box-sizing:border-box}
html,body{width:VW;height:VH;overflow:hidden}
body{direction:rtl;font-family:'Tajawal',sans-serif;color:INK;background:transparent}
#bg{position:absolute;inset:0;background:linear-gradient(160deg,BG 0%,BG2 100%);overflow:hidden}
#bg .blob{position:absolute;border-radius:50%;opacity:.13;filter:blur(2px)}
#bg .dots{position:absolute;inset:0;background-image:radial-gradient(INK 1.4px,transparent 1.6px);background-size:44px 44px;opacity:.06}
#bg .mark{position:absolute;top:28px;left:36px;font-family:'Lalezar';font-size:38px;color:ACCENT;opacity:.85;direction:rtl}
.el{position:absolute}
.fit{display:flex;align-items:center;justify-content:center}
.fit .in{width:100%;text-align:center}
.headline{font-family:'Lalezar';line-height:1.25;text-align:center;color:INK;word-wrap:break-word}
.headline .hl{color:ACCENT}
.sub{font-weight:700;text-align:center;color:INK;opacity:.85;line-height:1.45}
.badge{border-radius:50%;background:ACCENT;color:#fff;font-family:'Lalezar';display:flex;align-items:center;justify-content:center;box-shadow:0 14px 0 rgba(0,0,0,.08)}
.card{background:CARD;border-radius:38px;box-shadow:0 18px 40px rgba(0,0,0,.10);padding:40px 46px;display:flex;flex-direction:column;align-items:center;justify-content:center;gap:18px}
.card .ttl{font-family:'Lalezar';text-align:center;line-height:1.3}
.card.bad{border:8px solid #E63946}
.card.good{border:8px solid #2A9D8F}
.bubble{background:CARD;border-radius:44px;padding:30px 44px;box-shadow:0 14px 34px rgba(0,0,0,.12);font-weight:800;text-align:center;line-height:1.4;color:INK}
.bubble:after{content:'';position:absolute;bottom:-34px;width:0;height:0;border:24px solid transparent;border-top:30px solid CARD}
.bubble.tail-r:after{right:70px}
.bubble.tail-l:after{left:70px}
.char svg{width:100%;height:100%;display:block}
.quote .qm{font-family:'Lalezar';font-size:260px;color:ACCENT;line-height:.6;opacity:.9}
.cta{background:ACCENT;color:#fff;border-radius:60px;font-family:'Lalezar';text-align:center;padding:22px 60px}
"""


def _css(pal: dict, w: int, h: int) -> str:
    c = CSS
    for k, v in {"VW": f"{w}px", "VH": f"{h}px", "INK": pal["ink"], "BG2": pal["bg2"], "BG": pal["bg"],
                 "ACCENT": pal["accent"], "CARD": pal["card"]}.items():
        c = c.replace(k, v)
    return c


def _hl(text: str, accent_word: str | None) -> str:
    """Escape headline and colour one key word."""
    t = _esc(text)
    if accent_word:
        a = _esc(accent_word)
        if a and a in t:
            t = t.replace(a, f'<span class="hl">{a}</span>', 1)
    return t


def build_beat_html(beat: dict, pal: dict, size: tuple[int, int], seed: int, avatars: dict) -> str:
    w, h = size
    vertical = h > w
    tpl = beat["template"]
    els: list[str] = []

    def add(inner: str, style: str, anim: str = "pop", cls: str = ""):
        els.append(f'<div class="el {cls}" data-anim="{anim}" style="{style}">{inner}</div>')

    headline = _hl(beat.get("headline", ""), beat.get("accent_word"))
    sub = _esc(beat.get("sub", ""))
    emoji = beat.get("emoji", "brain")

    # content area (leaves room for captions at the bottom)
    if vertical:
        top, bottom = 230, 1290
    else:
        top, bottom = 70, 860
    area_h = bottom - top

    if tpl == "hook":
        es = 330 if vertical else 300
        add(_emoji_img(emoji, "", es), f"left:{(w-es)//2}px;top:{top + (60 if vertical else 20)}px;width:{es}px;height:{es}px", "pop")
        hy = top + es + (110 if vertical else 50)
        add(f'<div class="headline fit" data-max="{130 if vertical else 118}" style="width:100%;height:100%"><div class="in">{headline}</div></div>',
            f"left:{int(w*0.07)}px;top:{hy}px;width:{int(w*0.86)}px;height:{int(area_h*0.34)}px", "rise")
        if sub:
            add(f'<div class="sub fit" data-max="{60 if vertical else 52}" style="width:100%;height:100%"><div class="in">{sub}</div></div>',
                f"left:{int(w*0.12)}px;top:{hy + int(area_h*0.36)}px;width:{int(w*0.76)}px;height:{int(area_h*0.14)}px", "fade")

    elif tpl in ("character", "quote"):
        chars = beat.get("characters", [])[:2] or [{"role": "man", "mood": "explaining"}]
        n = len(chars)
        base = 620 if vertical else 600
        for i, ch in enumerate(chars):
            key = ch["key"]
            sc = role_scale(ch["role"])
            sz = int(base * sc)
            if vertical:
                cx = w // 2 if n == 1 else (int(w * 0.70) if i == 0 else int(w * 0.30))
                y = bottom - sz - 10
            else:
                cx = (int(w * 0.74) if n == 1 else (int(w * 0.80) if i == 0 else int(w * 0.20)))
                y = bottom - sz + 40
            add(f'<div class="char" style="width:100%;height:100%"><img src="{_svg_uri(avatars.get(key, ""))}" style="width:100%;height:100%"></div>',
                f"left:{cx - sz//2}px;top:{y}px;width:{sz}px;height:{sz}px", "slide-r" if i == 0 else "slide-l")
        bubble = _esc(beat.get("bubble", ""))
        if tpl == "quote":
            qw = int(w * (0.84 if vertical else 0.52))
            qx = (w - qw) // 2 if vertical else int(w * 0.06)
            add(f'<div class="quote" style="width:100%;height:100%;display:flex;flex-direction:column;align-items:center;justify-content:center;gap:10px">'
                f'<div class="qm">&rdquo;</div><div class="headline fit" data-max="{96 if vertical else 84}" style="width:100%;height:70%"><div class="in">{headline}</div></div></div>',
                f"left:{qx}px;top:{top + 10}px;width:{qw}px;height:{int(area_h*(0.42 if vertical else 0.8))}px", "fade")
        else:
            two_wide = (n == 2 and not vertical)
            if headline and not (two_wide and bubble):
                if two_wide:
                    hx, hw_ = int(w * 0.27), int(w * 0.46)
                else:
                    hx, hw_ = (int(w * 0.06), int(w * 0.88)) if vertical else (int(w * 0.04), int(w * 0.50))
                add(f'<div class="headline fit" data-max="{104 if vertical else 92}" style="width:100%;height:100%"><div class="in">{headline}</div></div>',
                    f"left:{hx}px;top:{top}px;width:{hw_}px;height:{int(area_h*(0.20 if vertical else 0.30))}px", "fade")
            if bubble:
                if vertical:
                    bx, by, bw, bh = int(w * 0.10), top + int(area_h * 0.23), int(w * 0.80), int(area_h * 0.17)
                elif two_wide:
                    bx, by, bw, bh = int(w * 0.30), top + int(area_h * 0.04), int(w * 0.40), int(area_h * 0.30)
                else:
                    bx, by, bw, bh = int(w * 0.06), top + int(area_h * 0.38), int(w * 0.46), int(area_h * 0.34)
                tail = "tail-r"
                add(f'<div class="bubble {tail} fitbox" style="position:relative;width:100%;height:100%;display:flex;align-items:center;justify-content:center">'
                    f'<div class="fit" data-max="{70 if vertical else 62}" style="width:100%;height:100%;display:flex;align-items:center;justify-content:center"><div class="in">{bubble}</div></div></div>',
                    f"left:{bx}px;top:{by}px;width:{bw}px;height:{bh}px", "pop")

    elif tpl == "point":
        bs = 220 if vertical else 200
        num = _esc(beat.get("number", "1"))
        if vertical:
            add(f'<div class="badge" style="width:100%;height:100%;font-size:{int(bs*0.6)}px">{num}</div>',
                f"left:{(w-bs)//2}px;top:{top}px;width:{bs}px;height:{bs}px", "pop")
            add(f'<div class="headline fit" data-max="118" style="width:100%;height:100%"><div class="in">{headline}</div></div>',
                f"left:{int(w*0.07)}px;top:{top+bs+40}px;width:{int(w*0.86)}px;height:{int(area_h*0.30)}px", "rise")
            es = 340
            add(_emoji_img(emoji, "", es), f"left:{(w-es)//2}px;top:{top+bs+60+int(area_h*0.30)}px;width:{es}px;height:{es}px", "pop")
        else:
            add(f'<div class="badge" style="width:100%;height:100%;font-size:{int(bs*0.6)}px">{num}</div>',
                f"left:{w-bs-120}px;top:{top+90}px;width:{bs}px;height:{bs}px", "pop")
            add(f'<div class="headline fit" data-max="110" style="width:100%;height:100%;display:flex;align-items:center;justify-content:center"><div class="in">{headline}</div></div>',
                f"left:{int(w*0.36)}px;top:{top+40}px;width:{int(w*0.46)}px;height:{int(area_h*0.50)}px", "rise")
            es = 360
            add(_emoji_img(emoji, "", es), f"left:{int(w*0.08)}px;top:{top+90}px;width:{es}px;height:{es}px", "pop")
            if sub:
                add(f'<div class="sub fit" data-max="54" style="width:100%;height:100%"><div class="in">{sub}</div></div>',
                    f"left:{int(w*0.10)}px;top:{top+int(area_h*0.66)}px;width:{int(w*0.80)}px;height:{int(area_h*0.22)}px", "fade")

    elif tpl == "compare":
        wrong = _esc(beat.get("wrong", ""))
        right = _esc(beat.get("right", ""))
        if headline:
            add(f'<div class="headline fit" data-max="{100 if vertical else 90}" style="width:100%;height:100%"><div class="in">{headline}</div></div>',
                f"left:{int(w*0.06)}px;top:{top}px;width:{int(w*0.88)}px;height:{int(area_h*(0.16 if vertical else 0.20))}px", "fade")
        x_img = _emoji_img("cross_mark", "", 120)
        v_img = _emoji_img("check_mark_button", "", 120)
        if vertical:
            cw, ch_ = int(w * 0.84), int(area_h * 0.36)
            cx = (w - cw) // 2
            y1 = top + int(area_h * 0.19)
            y2 = y1 + ch_ + 36
        else:
            cw, ch_ = int(w * 0.40), int(area_h * 0.66)
            y1 = y2 = top + int(area_h * 0.27)
        card = ('<div class="card {k}" style="width:100%;height:100%">{img}'
                '<div class="ttl fit" data-max="{m}" style="width:100%;height:60%"><div class="in">{t}</div></div></div>')
        if vertical:
            add(card.format(k="bad", img=x_img, m=78, t=wrong), f"left:{cx}px;top:{y1}px;width:{cw}px;height:{ch_}px", "slide-r")
            add(card.format(k="good", img=v_img, m=78, t=right), f"left:{cx}px;top:{y2}px;width:{cw}px;height:{ch_}px", "slide-l")
        else:
            add(card.format(k="bad", img=x_img, m=70, t=wrong), f"left:{w - cw - int(w*0.07)}px;top:{y1}px;width:{cw}px;height:{ch_}px", "slide-r")
            add(card.format(k="good", img=v_img, m=70, t=right), f"left:{int(w*0.07)}px;top:{y2}px;width:{cw}px;height:{ch_}px", "slide-l")

    elif tpl == "fact":
        es = 300 if vertical else 260
        if vertical:
            add(_emoji_img(emoji, "", es), f"left:{(w-es)//2}px;top:{top+20}px;width:{es}px;height:{es}px", "pop")
            add(f'<div class="headline fit" data-max="150" style="width:100%;height:100%"><div class="in">{headline}</div></div>',
                f"left:{int(w*0.06)}px;top:{top+es+70}px;width:{int(w*0.88)}px;height:{int(area_h*0.34)}px", "pop")
            if sub:
                add(f'<div class="sub fit" data-max="62" style="width:100%;height:100%"><div class="in">{sub}</div></div>',
                    f"left:{int(w*0.10)}px;top:{top+es+90+int(area_h*0.34)}px;width:{int(w*0.80)}px;height:{int(area_h*0.16)}px", "fade")
        else:
            add(_emoji_img(emoji, "", es), f"left:{w - es - 170}px;top:{top+140}px;width:{es}px;height:{es}px", "pop")
            add(f'<div class="headline fit" data-max="140" style="width:100%;height:100%;display:flex;align-items:center;justify-content:center"><div class="in">{headline}</div></div>',
                f"left:{int(w*0.07)}px;top:{top+50}px;width:{int(w*0.62)}px;height:{int(area_h*0.56)}px", "pop")
            if sub:
                add(f'<div class="sub fit" data-max="56" style="width:100%;height:100%"><div class="in">{sub}</div></div>',
                    f"left:{int(w*0.10)}px;top:{top+int(area_h*0.66)}px;width:{int(w*0.80)}px;height:{int(area_h*0.20)}px", "fade")

    elif tpl == "outro":
        es = 260
        add(_emoji_img("bell", "", es), f"left:{(w-es)//2}px;top:{top + (120 if vertical else 40)}px;width:{es}px;height:{es}px", "pop")
        hy = top + es + (170 if vertical else 80)
        add(f'<div class="headline fit" data-max="{120 if vertical else 110}" style="width:100%;height:100%"><div class="in">{headline or "اشترك وفعّل الجرس"}</div></div>',
            f"left:{int(w*0.08)}px;top:{hy}px;width:{int(w*0.84)}px;height:{int(area_h*0.22)}px", "rise")
        cw = int(w * (0.7 if vertical else 0.42))
        add(f'<div class="cta" style="font-size:{70 if vertical else 62}px">{_esc(CHANNEL_NAME)} &nbsp; {_esc(CHANNEL_HANDLE)}</div>',
            f"left:{(w-cw)//2}px;top:{hy + int(area_h*0.25)}px;width:{cw}px", "pop")

    body_els = "\n".join(els)
    return f"""<!DOCTYPE html><html lang="ar" dir="rtl"><head><meta charset="utf-8">
<style>{_font_faces()}{_css(pal, w, h)}</style></head>
<body><div id="bg"><div class="dots"></div>{_bg(pal, seed, w, h)}<div class="mark">{_esc(CHANNEL_NAME)}</div></div>
{body_els}
<script>
function fitAll(){{
  document.querySelectorAll('.fit').forEach(function(el){{
    var inner=el.querySelector('.in')||el;
    var size=parseInt(el.dataset.max||'90'), guard=0;
    el.style.fontSize=size+'px';
    while((inner.scrollHeight>el.clientHeight+2||inner.scrollWidth>el.clientWidth+2)&&size>18&&guard<300){{
      size-=2; el.style.fontSize=size+'px'; guard++;
    }}
  }});
}}
</script></body></html>"""


def build_thumbnail_html(text: str, accent_word: str | None, emoji: str, avatar_svg: str, pal: dict) -> str:
    w, h = 1280, 720
    t = _hl(text, accent_word)
    return f"""<!DOCTYPE html><html lang="ar" dir="rtl"><head><meta charset="utf-8">
<style>{_font_faces()}{_css(pal, w, h)}
#bg{{background:linear-gradient(135deg,{pal['accent3']} 0%,{pal['bg']} 55%,{pal['bg2']} 100%)}}
.thead{{font-family:'Lalezar';color:{pal['ink']};line-height:1.15;text-align:center;-webkit-text-stroke:3px #fff;paint-order:stroke fill;text-shadow:0 8px 0 rgba(0,0,0,.12)}}
.thead .hl{{color:{pal['accent']}}}
</style></head><body>
<div id="bg"><div class="dots"></div>{_bg(pal, 7, w, h)}</div>
<div class="el" style="left:40px;top:60px;width:700px;height:600px"><div class="thead fit" data-max="150" style="width:100%;height:100%"><div class="in">{t}</div></div></div>
<div class="el char" style="left:760px;top:150px;width:520px;height:570px"><img src="{_svg_uri(avatar_svg)}" style="width:100%;height:100%"></div>
<div class="el" style="left:1040px;top:40px;width:200px;height:200px">{_emoji_img(emoji, '', 200)}</div>
<script>
document.querySelectorAll('.fit').forEach(function(el){{var inner=el.querySelector('.in')||el;var s=parseInt(el.dataset.max);el.style.fontSize=s+'px';
while((inner.scrollHeight>el.clientHeight+2||inner.scrollWidth>el.clientWidth+2)&&s>30){{s-=3;el.style.fontSize=s+'px';}}}});
</script></body></html>"""
