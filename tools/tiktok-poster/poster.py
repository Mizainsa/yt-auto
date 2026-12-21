"""ناشر تيك توك — posts each new Short of «رانكد» and «زوزو وكيكي» on the TikTok account @rankedksa.

Runs on the Homelab laptop every 30 minutes (Windows Task Scheduler), one video per run:
- رانكد: videos waiting in the Drive archive «رانكد - فيديوهات» (archive web app ?fn=list) with their TikTok title,
  caption and five hashtags. After the post the archive deletes the mp4 from Drive for good (?fn=done).
- زوزو وكيكي: Shorts that went public on its YouTube channel after the poster was installed (the channel's public
  feed), downloaded with yt-dlp. The local copy is deleted after the post.
- Upload in TikTok Studio with Playwright and the installed Chrome, in the poster's own Chrome profile (signed in
  once with `poster.py login`). TikTok's own "AI-generated content" switch is turned on; visibility: everyone.
  The upload steps follow the TikTok uploader of social-auto-upload (github.com/dreammis/social-auto-upload, MIT).
Everything it records stays in this folder: config.json, state.json and log.txt.

Commands:
  run [--force]   one cycle (--force: even when the poster is switched off)
  login           open the poster's Chrome window on TikTok's sign-in page and wait for the sign-in
  setup           first install: get the archive key, drop the videos already waiting, start Zuzu from now
  test            full trial: the newest Zuzu Short downloaded from YouTube and posted as «only me»
  status          print the state and the waiting videos as JSON
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
import sys
import time
import traceback
import xml.etree.ElementTree as ET
from datetime import datetime, timedelta, timezone
from pathlib import Path

import requests

HERE = Path(__file__).resolve().parent
CONFIG = HERE / "config.json"
STATE = HERE / "state.json"
LOG = HERE / "log.txt"
PROFILE = HERE / "chrome-profile"
WORK = HERE / "work"
LOCK = HERE / "run.lock"

# The «أرشيف رانكد» web app address stays out of the public repository (2026-12-21): it is kept in config.json
# ("archive_url") on the owner's laptop, or given as RANKED_ARCHIVE.
ARCHIVE = os.environ.get("RANKED_ARCHIVE", "")
ZUZU_CHANNEL = "UCGg6VxFB0hYhSemryYiRO6g"
ZUZU_RSS = "https://www.youtube.com/feeds/videos.xml?channel_id=" + ZUZU_CHANNEL
RANKED = "رانكد"
ZUZU = "زوزو وكيكي"

UPLOAD_URL = "https://www.tiktok.com/tiktokstudio/upload"
CONTENT_URL = "https://www.tiktok.com/tiktokstudio/content"
LOGIN_URL = "https://www.tiktok.com/login"

MAX_ATTEMPTS = 3            # failed tries before a video waits for the «أعد المحاولة» button
LOCK_STALE_MIN = 45         # a lock older than this belongs to a run that died
LOGIN_PROMPT_HOURS = 6      # signed out: a run opens the sign-in window on screen at most this often
CAPTION_MAX = 3950          # TikTok allows 4,000 characters
RIYADH = timezone(timedelta(hours=3))

ZUZU_CTA = ("📺 تبون حلقات أكثر؟\n"
            "حلقتين كل يوم من «زوزو وكيكي» على يوتيوب: ابحثوا في يوتيوب عن ZuzuWaKiki واشتركوا عشان ما تفوتكم ولا حلقة 🔔")
ZUZU_TAGS = ["#زوزو_وكيكي", "#كرتون", "#ضحك", "#قصص", "#سعودي"]

HTTP = requests.Session()
HTTP.headers["User-Agent"] = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) tiktok-poster"


class NeedLogin(Exception):
    """TikTok is not signed in inside the poster's Chrome profile."""


class NeedHuman(Exception):
    """TikTok shows a check (puzzle or verification) that only the owner may answer."""


# ---------------------------------------------------------------- files

def load_json(path: Path, default):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return default


def save_json(path: Path, data) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")
    os.replace(tmp, path)


def config() -> dict:
    cfg = load_json(CONFIG, {})
    cfg.setdefault("enabled", True)
    return cfg


def state() -> dict:
    st = load_json(STATE, {})
    st.setdefault("posted", [])
    st.setdefault("attempts", {})
    st.setdefault("errors", {})
    return st


def now_riyadh() -> datetime:
    return datetime.now(RIYADH)


def stamp() -> str:
    return now_riyadh().strftime("%Y-%m-%d %H:%M")


def log(line: str) -> None:
    lines = []
    if LOG.exists():
        lines = LOG.read_text(encoding="utf-8", errors="replace").splitlines()[-399:]
    lines.append(f"{stamp()}  {line}")
    LOG.write_text("\n".join(lines) + "\n", encoding="utf-8")


def parse_time(text: str) -> datetime:
    return datetime.fromisoformat(str(text).replace("Z", "+00:00"))


# ---------------------------------------------------------------- the waiting videos

def archive(fn: str, **params) -> object:
    url = ARCHIVE or load_json(CONFIG, {}).get("archive_url", "")
    if not url:
        raise RuntimeError("الأرشيف: رابطه غير موجود في config.json (archive_url)")
    r = HTTP.get(url, params={"fn": fn, **params}, timeout=90)
    r.raise_for_status()
    js = r.json()
    if not js.get("ok"):
        raise RuntimeError(f"الأرشيف: {js.get('error')}")
    return js.get("data")


def ranked_items() -> list[dict]:
    items = []
    for rec in archive("list") or []:
        if not rec.get("file_id"):
            continue
        tt = rec.get("tiktok") or {}
        items.append({
            "key": "r:" + rec["sha256"][:16],
            "channel": RANKED,
            "title": tt.get("title") or rec.get("title", ""),
            "published": rec.get("published_at", ""),
            "sha256": rec["sha256"],
            "download": rec.get("download", ""),
            "file_id": rec["file_id"],
            "body": tt.get("caption") or "",
            "tags": list(tt.get("hashtags") or []),
        })
    return items


def zuzu_items(start: str) -> list[dict]:
    r = HTTP.get(ZUZU_RSS, timeout=60)
    r.raise_for_status()
    ns = {"a": "http://www.w3.org/2005/Atom", "yt": "http://www.youtube.com/xml/schemas/2015",
          "m": "http://search.yahoo.com/mrss/"}
    root = ET.fromstring(r.content)
    since = parse_time(start) if start else None
    items = []
    for e in root.findall("a:entry", ns):
        vid = e.findtext("yt:videoId", "", ns)
        published = e.findtext("a:published", "", ns)
        if not vid or not published or (since and parse_time(published) <= since):
            continue
        items.append({
            "key": "z:" + vid,
            "channel": ZUZU,
            "title": (e.findtext("a:title", "", ns) or "").strip(),
            "published": published,
            "video_id": vid,
            "url": "https://www.youtube.com/shorts/" + vid,
            "description": e.findtext("m:group/m:description", "", ns) or "",
        })
    return items


def waiting(cfg: dict, st: dict) -> tuple[list[dict], list[dict], list[str]]:
    """(to post, given up after MAX_ATTEMPTS, problems reading a source), oldest first."""
    done = {p["key"] for p in st["posted"]}
    items, problems = [], []
    try:
        items += ranked_items()
    except Exception as err:  # noqa: BLE001 - shown on the page, the other source still works
        problems.append(f"أرشيف رانكد ما رد: {err}")
    try:
        items += zuzu_items(cfg.get("zuzu_start", ""))
    except Exception as err:  # noqa: BLE001
        problems.append(f"قناة زوزو وكيكي ما ردت: {err}")
    items = [i for i in items if i["key"] not in done]
    items.sort(key=lambda i: i["published"])
    ready = [i for i in items if st["attempts"].get(i["key"], 0) < MAX_ATTEMPTS]
    stuck = [i for i in items if st["attempts"].get(i["key"], 0) >= MAX_ATTEMPTS]
    return ready, stuck, problems


# ---------------------------------------------------------------- captions

def zuzu_body(title: str, description: str) -> str:
    desc = re.sub(r"https?://\S+", "", description)
    desc = re.sub(r"(^|\s)#[^\s#]+", r"\1", desc)
    desc = re.sub(r"[ \t]+\n", "\n", desc)
    desc = re.sub(r"\n{3,}", "\n\n", desc).strip()
    body = title.strip()
    if desc and desc != body:
        body += "\n\n" + desc
    return body + "\n\n" + ZUZU_CTA


def caption_of(item: dict) -> tuple[str, list[str]]:
    """(the text, the hashtags typed after it one by one so TikTok makes them real hashtags)."""
    if item["channel"] == RANKED:
        body = item.get("body") or item["title"]
        tags = [t if t.startswith("#") else "#" + t for t in item.get("tags") or []][:5]
    else:
        body = zuzu_body(item["title"], item.get("description", ""))
        tags = list(ZUZU_TAGS)
    room = CAPTION_MAX - len("\n\n" + " ".join(tags))
    return body.replace("\r", "").strip()[:room].rstrip(), tags


def full_caption(body: str, tags: list[str]) -> str:
    return body + ("\n\n" + " ".join(tags) if tags else "")


def first_line(text: str) -> str:
    return next((l.strip() for l in text.splitlines() if l.strip()), "")


def squash(text: str) -> str:
    return re.sub(r"[\s\u200b-\u200f\u2066-\u2069\ufeff]+", "", text or "")


# ---------------------------------------------------------------- getting the mp4

def fetch_drive(item: dict, dest: Path) -> Path:
    urls = [item["download"],
            f"https://drive.usercontent.google.com/download?id={item['file_id']}&export=download&confirm=t"]
    last = ""
    for url in [u for u in urls if u]:
        with HTTP.get(url, stream=True, timeout=120, allow_redirects=True) as r:
            r.raise_for_status()
            if "text/html" in r.headers.get("Content-Type", ""):
                last = "الدرايف رجع صفحة بدل الفيديو"
                continue
            h = hashlib.sha256()
            with open(dest, "wb") as f:
                for chunk in r.iter_content(1 << 20):
                    f.write(chunk)
                    h.update(chunk)
        if h.hexdigest() == item["sha256"]:
            return dest
        last = "الفيديو وصل من الدرايف ناقص"
    dest.unlink(missing_ok=True)
    raise RuntimeError(last or "ما قدرت أنزّل الفيديو من الدرايف")


def fetch_youtube(item: dict) -> Path:
    import deno
    import imageio_ffmpeg
    import yt_dlp

    out = WORK / f"{item['video_id']}.mp4"
    if out.exists() and out.stat().st_size > 100_000:
        return out
    opts = {
        "quiet": True, "no_warnings": True, "noprogress": True,
        "format": "bv*[ext=mp4][vcodec^=avc1]+ba[ext=m4a]/bv*[ext=mp4]+ba[ext=m4a]/b[ext=mp4]/b",
        "merge_output_format": "mp4",
        "ffmpeg_location": imageio_ffmpeg.get_ffmpeg_exe(),
        "js_runtimes": {"deno": {"path": deno.find_deno_bin()}},
        "outtmpl": str(WORK / "%(id)s.%(ext)s"),
        "overwrites": True,
    }
    with yt_dlp.YoutubeDL(opts) as ydl:
        ydl.extract_info(item["url"], download=True)
    if not out.exists() or out.stat().st_size < 100_000:
        raise RuntimeError("yt-dlp ما نزّل فيديو زوزو وكيكي")
    return out


def keep_ytdlp_fresh(cfg: dict) -> None:
    """YouTube changes often and old yt-dlp versions stop downloading: update it once a week."""
    last = cfg.get("ytdlp_updated", "")
    if last and datetime.now(timezone.utc) - parse_time(last) < timedelta(days=7):
        return
    try:
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--disable-pip-version-check", "-U",
                        "yt-dlp[default]"], timeout=600, check=True,
                       creationflags=0x08000000 if os.name == "nt" else 0)
        cfg["ytdlp_updated"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
        save_json(CONFIG, cfg)
        log("yt-dlp updated")
    except Exception as err:  # noqa: BLE001 - the installed version keeps working until the next try
        log(f"yt-dlp update failed: {err}")


def fetch(item: dict) -> Path:
    WORK.mkdir(exist_ok=True)
    if item["channel"] == RANKED:
        return fetch_drive(item, WORK / f"{item['sha256'][:16]}.mp4")
    return fetch_youtube(item)


# ---------------------------------------------------------------- the browser

CAPTCHA = ("#captcha-verify-container-main-page, #captcha_container, .captcha-verify-container, "
           "div[class*='captcha_verify'], iframe[src*='captcha']")


def open_browser(pw, visible: bool):
    PROFILE.mkdir(exist_ok=True)
    args = ["--disable-blink-features=AutomationControlled", "--disable-background-timer-throttling",
            "--disable-backgrounding-occluded-windows", "--disable-renderer-backgrounding",
            "--no-first-run", "--no-default-browser-check"]
    if not visible:
        args.append("--window-position=-2600,40")   # off screen: the window works without covering the desktop
    common = dict(user_data_dir=str(PROFILE), headless=False, args=args, chromium_sandbox=True,
                  ignore_default_args=["--enable-automation"], viewport={"width": 1366, "height": 900},
                  locale="ar-SA", timezone_id="Asia/Riyadh")
    last = None
    for channel in ("chrome", "msedge", None):
        try:
            return pw.chromium.launch_persistent_context(channel=channel, **common) if channel else \
                pw.chromium.launch_persistent_context(**common)
        except Exception as err:  # noqa: BLE001 - try the next installed browser
            last = err
    raise RuntimeError(f"ما قدرت أفتح المتصفح: {last}")


def first_page(ctx):
    page = ctx.pages[0] if ctx.pages else ctx.new_page()
    # leaving the upload page after the post may ask «leave site?»: say yes to that question only
    page.on("dialog", lambda d: d.accept() if d.type == "beforeunload" else d.dismiss())
    return page


def check_human(page) -> None:
    if page.locator(CAPTCHA).count():
        raise NeedHuman("تيك توك طلب تحقق (لغز أو تأكيد)")


def end_tour(page) -> None:
    """TikTok Studio's first-visit guided tour (react-joyride) lays an overlay over the form: skip it."""
    for _ in range(12):
        if not page.locator("#react-joyride-portal .react-joyride__overlay, .react-joyride__spotlight").count():
            return
        for action in ("skip", "close", "last", "primary"):
            b = page.locator(f"button[data-action='{action}']:visible")
            if b.count():
                b.first.click()
                break
        else:
            page.keyboard.press("Escape")
        page.wait_for_timeout(700)
    page.evaluate("() => document.querySelectorAll('#react-joyride-portal, .__floater').forEach(e => e.remove())")


def dismiss_tips(page) -> None:
    """Closes TikTok's tip or welcome windows that would cover the form (never anything that posts or deletes)."""
    end_tour(page)
    for modal in page.locator(".TUXModal:visible, [role='dialog']:visible").all():
        for b in modal.locator("button:visible").all():
            t = (b.inner_text() or "").strip()
            if re.fullmatch(r"(حسنًا|حسنا|فهمت|تم|Got it|OK|Ok|Close|إغلاق|لاحقًا|ليس الآن|Not now)", t):
                b.click()
                page.wait_for_timeout(600)
                break


def signed_in(page) -> bool:
    page.goto(UPLOAD_URL, wait_until="domcontentloaded", timeout=90_000)
    for _ in range(60):
        if "/login" in page.url:
            return False
        if page.locator("input[type='file']").count():
            return True
        check_human(page)
        page.wait_for_timeout(1000)
    return False


def find_posted(page, title: str, wait_s: int = 150) -> str:
    """The TikTok link of a post on the account whose caption starts with this title ('' if not found)."""
    want = squash(title)[:24]
    if not want:
        return ""
    end = time.time() + wait_s
    while True:
        if CONTENT_URL not in page.url:
            page.goto(CONTENT_URL, wait_until="domcontentloaded", timeout=90_000)
        page.wait_for_timeout(4000)
        for a in page.locator("a[href*='/video/']").all()[:12]:
            if squash(a.inner_text()).startswith(want):
                href = a.get_attribute("href") or ""
                return href if href.startswith("http") else "https://www.tiktok.com" + href.split("?")[0]
        if time.time() > end:
            return ""
        page.reload(wait_until="domcontentloaded")


CAPTION_SEL = "[data-e2e='caption_container'] .public-DraftEditor-content"
PASTE_JS = """([sel, text]) => {
  const el = document.querySelector(sel);
  const dt = new DataTransfer();
  dt.setData('text/plain', text);
  el.dispatchEvent(new ClipboardEvent('paste', {clipboardData: dt, bubbles: true, cancelable: true}));
}"""


def caption_diff(got: str, want: str) -> str:
    a, b = squash(got), squash(want)
    i = next((k for k in range(min(len(a), len(b))) if a[k] != b[k]), min(len(a), len(b)))
    return f"طول {len(a)} بدل {len(b)}، أول فرق عند {i}: «{a[max(0, i - 12):i + 12]}» بدل «{b[max(0, i - 12):i + 12]}»"


SUGGESTION = "[role='option'].hashtag-suggestion-item, [role='option'][class*='hashtag-suggestion']"


def pick_suggestion(page, tag: str, wait_s: float = 6.0) -> bool:
    """Clicks TikTok's suggestion named exactly `tag` (that makes it a real, clickable hashtag)."""
    end = time.time() + wait_s
    while time.time() < end:
        opts = page.locator(SUGGESTION)
        for i in range(min(opts.count(), 30)):
            o = opts.nth(i)
            first = squash((o.inner_text() or "").split("\n")[0])
            if first == squash(tag):
                o.click()
                page.wait_for_timeout(500)
                return True
        page.wait_for_timeout(400)
    return False


def add_hashtags(page, tags: list[str]) -> int:
    """Each hashtag goes in as one piece of text (typed letter by letter, TikTok's suggestions drop letters),
    then TikTok's own suggestion with exactly that name is picked; one TikTok does not know stays plain text.
    Returns how many are real hashtags."""
    for tag in tags:
        page.keyboard.insert_text(tag)
        page.wait_for_timeout(300)
        if not pick_suggestion(page, tag):
            page.keyboard.press("Escape")
            page.keyboard.insert_text(" ")
    page.keyboard.press("Escape")
    return page.locator(CAPTION_SEL + " span.mention").count()


def type_caption(page, body: str, tags: list[str]) -> int:
    """Clears the caption, pastes the text in one go, then types the hashtags. Returns the real hashtags."""
    editor = page.locator(CAPTION_SEL)
    editor.wait_for(state="visible", timeout=120_000)
    want = full_caption(body, tags)
    got = ""
    for _ in range(3):
        dismiss_tips(page)
        editor.click()
        page.keyboard.press("Control+A")
        page.keyboard.press("Delete")
        page.wait_for_timeout(500)
        page.evaluate(PASTE_JS, [CAPTION_SEL, body])
        page.wait_for_timeout(1200)
        page.keyboard.press("Escape")
        page.keyboard.press("Control+End")
        real = 0
        if tags:
            page.keyboard.press("Enter")
            page.keyboard.press("Enter")
            page.wait_for_timeout(400)
            real = add_hashtags(page, tags)
        page.wait_for_timeout(500)
        got = editor.inner_text()
        if squash(got) == squash(want):
            return real
    raise RuntimeError("النبذة ما انكتبت مثل ما هي في تيك توك: " + caption_diff(got, want))


def wait_uploaded(page) -> None:
    status = page.locator("[data-e2e='upload_status_container']")
    post = page.locator("[data-e2e='post_video_button']")
    end = time.time() + 15 * 60
    while time.time() < end:
        check_human(page)
        text = status.inner_text() if status.count() else ""
        if re.search(r"فشل|Failed|failed|خطأ", text):
            raise RuntimeError("تيك توك رفض رفع الفيديو: " + text.replace("\n", " ")[:120])
        ready = post.count() and post.get_attribute("aria-disabled") != "true" and post.is_enabled()
        if ready and re.search(r"تم التحميل|Uploaded", text):
            return
        page.wait_for_timeout(2000)
    raise RuntimeError("رفع الفيديو لتيك توك ما خلص خلال 15 دقيقة")


def ai_label_on(page) -> None:
    switch = page.locator("[data-e2e='aigc_container'] input[role='switch']")
    root = page.locator("[data-e2e='aigc_container'] .Switch__root").first
    if not (root.count() and root.is_visible()):   # the switch sits in the folded «إظهار المزيد» part
        more = page.get_by_text(re.compile(r"^\s*(إظهار المزيد|عرض المزيد|Show more)\s*$")).first
        more.scroll_into_view_if_needed()
        more.click()
        root.wait_for(state="visible", timeout=20_000)
    root.scroll_into_view_if_needed()
    if not switch.is_checked():
        root.click()
        page.wait_for_timeout(1000)
        for b in page.locator(".TUXModal:visible button:visible").all():   # TikTok may ask to confirm the label
            if re.fullmatch(r"\s*(تشغيل|Turn on|متابعة|Continue|موافق|OK)\s*", b.inner_text() or ""):
                b.click()
                page.wait_for_timeout(800)
                break
    if not switch.is_checked():
        raise RuntimeError("ما قدرت أشغّل خيار «محتوى أنشأه الذكاء الاصطناعي»")


def set_visibility(page, private: bool) -> None:
    want = r"(أنت فقط|أنا فقط|Only me)" if private else r"(الجميع|Everyone)"
    box = page.locator("[data-e2e='video_visibility_container'] [role='combobox']")
    box.wait_for(state="visible", timeout=20_000)
    if re.search(want, box.inner_text() or ""):
        return
    box.click()
    page.get_by_role("option", name=re.compile(want)).first.click()
    page.wait_for_timeout(600)
    if not re.search(want, box.inner_text() or ""):
        raise RuntimeError("ما قدرت أضبط مين يشوف المنشور")


def click_post(page) -> None:
    """Presses «نشر» and answers TikTok's follow-up windows; the post itself is checked on the posts page after."""
    page.locator("[data-e2e='post_video_button']").click()
    end = time.time() + 120
    while time.time() < end:
        if "/tiktokstudio/content" in page.url:
            return
        check_human(page)
        body = page.locator("body").inner_text(timeout=5000) if page.locator("body").count() else ""
        if re.search(r"تم نشر|تم تحميل الفيديو|Your video (has been|is being) (posted|uploaded|published)|Video published",
                     body):
            return
        for b in page.locator(".TUXModal:visible button:visible").all():   # e.g. «post now» while checks still run
            t = (b.inner_text() or "").strip()
            if re.search(r"نشر|Post|متابعة|Continue", t) and not re.search(r"إلغاء|Cancel|تعديل|Edit", t):
                b.click()
                break
        page.wait_for_timeout(1500)


def post_video(page, path: Path, body: str, tags: list[str], private: bool) -> str:
    page.goto(UPLOAD_URL, wait_until="domcontentloaded", timeout=90_000)
    file_input = page.locator("input[type='file']")
    file_input.wait_for(state="attached", timeout=60_000)
    dismiss_tips(page)
    file_input.set_input_files(str(path))
    page.locator("[data-e2e='caption_container']").wait_for(state="visible", timeout=180_000)
    dismiss_tips(page)
    wait_uploaded(page)
    dismiss_tips(page)
    real = type_caption(page, body, tags)
    log(f"hashtags: {real} of {len(tags)} are real TikTok hashtags")
    dismiss_tips(page)
    ai_label_on(page)
    dismiss_tips(page)
    set_visibility(page, private)
    dismiss_tips(page)
    click_post(page)
    link = find_posted(page, first_line(body))
    if not link:
        raise RuntimeError("ضغطت نشر بس ما لقيت المنشور في قائمة منشورات تيك توك")
    return link


# ---------------------------------------------------------------- one cycle

def lock() -> bool:
    if LOCK.exists() and time.time() - LOCK.stat().st_mtime < LOCK_STALE_MIN * 60:
        return False
    LOCK.write_text(str(os.getpid()), encoding="utf-8")
    return True


def finish(item: dict, link: str, cfg: dict, st: dict) -> None:
    if item["channel"] == RANKED:
        archive("done", sha=item["sha256"], k=cfg["archive_key"], link=link)
    st["posted"].insert(0, {"key": item["key"], "channel": item["channel"], "title": item["title"],
                            "at": stamp(), "link": link})
    st["posted"] = st["posted"][:200]
    st["attempts"].pop(item["key"], None)
    st["errors"].pop(item["key"], None)
    for f in WORK.glob("*.mp4"):
        if f.stem in (item.get("video_id", ""), item.get("sha256", "")[:16]):
            f.unlink(missing_ok=True)


def run(force: bool = False) -> str:
    cfg, st = config(), state()
    if not cfg.get("enabled") and not force:
        return "النشر موقّف"
    if not lock():
        return "فيه دورة نشر شغّالة الحين"
    item = None
    try:
        st["last_run"] = stamp()
        ready, _, problems = waiting(cfg, st)
        st["source_problems"] = problems
        if not ready:
            st["last_result"] = "ما فيه فيديو جديد للنشر"
            return st["last_result"]
        item = ready[0]
        body, tags = caption_of(item)
        if item["channel"] == ZUZU:
            keep_ytdlp_fresh(cfg)
        path = fetch(item)
        from playwright.sync_api import sync_playwright
        with sync_playwright() as pw:
            ctx = open_browser(pw, visible=False)
            try:
                page = first_page(ctx)
                if not signed_in(page):
                    raise NeedLogin("تيك توك يحتاج دخول")
                link = ""
                if st["attempts"].get(item["key"]):   # an earlier try may have posted it before failing
                    link = find_posted(page, first_line(body), wait_s=20)
                if not link:
                    link = post_video(page, path, body, tags, private=False)
            finally:
                ctx.close()
        finish(item, link, cfg, st)
        st["logged_in"] = True
        st.pop("needs_human", None)
        st["last_result"] = f"انتشر في تيك توك: {item['title']}"
        log(f"posted [{item['channel']}] {item['title']} -> {link}")
        return st["last_result"]
    except NeedLogin as err:
        st["logged_in"] = False
        st["last_result"] = str(err)
        log(str(err))
        last = st.get("login_prompted_at")
        if not last or datetime.now(timezone.utc) - parse_time(last) > timedelta(hours=LOGIN_PROMPT_HOURS):
            # the owner signs in once in this window (QR code from the TikTok app); the next run posts
            st["login_prompted_at"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
            save_json(STATE, st)
            ok = login_window(minutes=20)
            st["logged_in"] = ok
            st["last_result"] = "تم الدخول على تيك توك" if ok else str(err)
            log(st["last_result"])
        return st["last_result"]
    except NeedHuman as err:
        st["needs_human"] = stamp()
        st["last_result"] = str(err)
        log(str(err))
        return st["last_result"]
    except Exception as err:  # noqa: BLE001 - one failed video must not stop the next runs
        msg = str(err).splitlines()[0][:300] if str(err) else type(err).__name__
        if item:
            st["attempts"][item["key"]] = st["attempts"].get(item["key"], 0) + 1
            st["errors"][item["key"]] = msg
        st["last_result"] = f"تعذّر النشر: {msg}"
        log(f"error {item['key'] if item else ''}: {msg}\n{traceback.format_exc()[-1500:]}")
        return st["last_result"]
    finally:
        save_json(STATE, st)
        LOCK.unlink(missing_ok=True)


# ---------------------------------------------------------------- sign-in and first install

def login_window(minutes: int) -> bool:
    """Opens the poster's Chrome on TikTok's sign-in page and waits for the owner to sign in."""
    from playwright.sync_api import sync_playwright
    with sync_playwright() as pw:
        ctx = open_browser(pw, visible=True)
        try:
            page = first_page(ctx)
            page.goto(LOGIN_URL, wait_until="domcontentloaded", timeout=90_000)
            end = time.time() + minutes * 60
            ok = False
            while time.time() < end and not ok:
                ok = any(c["name"] == "sessionid" and c["value"] for c in ctx.cookies("https://www.tiktok.com"))
                if not ok:
                    page.wait_for_timeout(3000)
            if ok:
                ok = signed_in(page)
        finally:
            ctx.close()
    return ok


def login(minutes: int = 15) -> str:
    if not lock():
        return "فيه دورة نشر شغّالة الحين، جرّب بعد دقائق"
    try:
        ok = login_window(minutes)
    finally:
        LOCK.unlink(missing_ok=True)
    st = state()
    st["logged_in"] = ok
    st["last_result"] = "تم الدخول على تيك توك" if ok else "ما تم الدخول على تيك توك"
    save_json(STATE, st)
    log(st["last_result"])
    return st["last_result"]


def setup() -> str:
    cfg = config()
    if not cfg.get("archive_key"):
        cfg["archive_key"] = archive("pair")
        save_json(CONFIG, cfg)
    cfg.setdefault("zuzu_start", datetime.now(timezone.utc).isoformat(timespec="seconds"))
    dropped = 0
    if not cfg.get("old_dropped"):
        for item in ranked_items():   # the owner chose: only videos published from now on go to TikTok
            archive("drop", sha=item["sha256"], k=cfg["archive_key"])
            dropped += 1
        cfg["old_dropped"] = True
    save_json(CONFIG, cfg)
    st = state()
    save_json(STATE, st)
    msg = f"setup ok: dropped {dropped} old Drive videos, Zuzu from {cfg['zuzu_start']}"
    log(msg)
    return msg


def test() -> str:
    """Whole chain on the newest Zuzu Short, posted as «only me» so nobody sees it; the queue is not touched."""
    from playwright.sync_api import sync_playwright
    st = state()
    if not lock():
        return "فيه دورة نشر شغّالة الحين"
    try:
        newest = sorted(zuzu_items(""), key=lambda i: i["published"])[-1]
        WORK.mkdir(exist_ok=True)
        path = fetch_youtube(newest)
        body, tags = caption_of(newest)
        with sync_playwright() as pw:
            ctx = open_browser(pw, visible=False)
            try:
                page = first_page(ctx)
                if not signed_in(page):
                    raise NeedLogin("تيك توك يحتاج دخول")
                link = post_video(page, path, body, tags, private=True)
            finally:
                ctx.close()
        path.unlink(missing_ok=True)
        st["last_test"] = {"at": stamp(), "ok": True, "title": newest["title"], "link": link}
        msg = f"test ok: {link}"
    except Exception as err:  # noqa: BLE001
        st["last_test"] = {"at": stamp(), "ok": False, "error": str(err).splitlines()[0][:300] if str(err) else ""}
        msg = f"test failed: {err}"
        log(msg + "\n" + traceback.format_exc()[-1500:])
    finally:
        save_json(STATE, st)
        LOCK.unlink(missing_ok=True)
    log(msg.splitlines()[0])
    return msg


def debug_tags() -> str:
    """Diagnostic: types one hashtag on a throw-away draft and saves what TikTok shows (JSON + picture) beside the
    installer, then discards the draft. Nothing is posted."""
    import imageio_ffmpeg
    from playwright.sync_api import sync_playwright
    out_dir = Path.home() / "Downloads" / "tiktok-poster-setup"
    WORK.mkdir(exist_ok=True)
    probe = WORK / "probe.mp4"
    subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-loglevel", "error", "-y", "-f", "lavfi", "-i",
                    "color=c=0x5a2ea6:s=1080x1920:d=6", "-f", "lavfi", "-i", "sine=frequency=440:duration=6",
                    "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac", "-shortest", str(probe)],
                   check=True, creationflags=0x08000000 if os.name == "nt" else 0)
    report = {}
    if not lock():
        return "busy"
    try:
        with sync_playwright() as pw:
            ctx = open_browser(pw, visible=True)
            try:
                page = first_page(ctx)
                page.goto(UPLOAD_URL, wait_until="domcontentloaded", timeout=90_000)
                page.locator("input[type='file']").wait_for(state="attached", timeout=60_000)
                dismiss_tips(page)
                page.locator("input[type='file']").set_input_files(str(probe))
                page.locator(CAPTION_SEL).wait_for(state="visible", timeout=180_000)
                dismiss_tips(page)
                editor = page.locator(CAPTION_SEL)
                editor.click()
                page.keyboard.press("Control+A")
                page.keyboard.press("Delete")
                page.keyboard.insert_text("تجربة ")
                page.keyboard.insert_text("#ضحك")
                for wait in (1500, 3000, 5000):
                    page.wait_for_timeout(wait if wait == 1500 else wait - 1500)
                    report[f"after_{wait}ms"] = page.evaluate("""(sel) => {
                      const ed = document.querySelector(sel);
                      return [...document.querySelectorAll('body *')].filter(e => e.offsetParent !== null
                        && !ed.contains(e) && /^\\s*#/.test(e.innerText || '') && (e.innerText || '').length < 90
                        && e.children.length >= 1).slice(0, 25).map(e => ({tag: e.tagName,
                          cls: String(e.className).slice(0, 60), role: e.getAttribute('role'),
                          text: (e.innerText || '').replace(/\\n/g, ' | ').slice(0, 80)}));
                    }""", CAPTION_SEL)
                page.screenshot(path=str(out_dir / "debug-tags.png"))
                report["picked"] = pick_suggestion(page, "#ضحك")
                report["mentions"] = [m.inner_text() for m in page.locator(CAPTION_SEL + " span.mention").all()]
                report["editor_text"] = editor.inner_text()
                page.locator("[data-e2e='discard_post_button']").click()
                page.wait_for_timeout(1200)
                for b in page.locator(".TUXModal:visible button:visible").all():
                    if (b.inner_text() or "").strip() in ("تجاهل", "Discard"):
                        b.click()
                        break
                page.wait_for_timeout(1500)
            finally:
                ctx.close()
    except Exception as err:  # noqa: BLE001
        report["error"] = str(err)[:500]
    finally:
        LOCK.unlink(missing_ok=True)
        probe.unlink(missing_ok=True)
    (out_dir / "debug-tags.json").write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
    return "debug written"


def status() -> dict:
    cfg, st = config(), state()
    ready, stuck, problems = waiting(cfg, st)
    running = LOCK.exists() and time.time() - LOCK.stat().st_mtime < LOCK_STALE_MIN * 60
    strip = lambda i: {k: i.get(k) for k in ("key", "channel", "title", "published")}  # noqa: E731
    return {
        "enabled": bool(cfg.get("enabled")),
        "running": running,
        "logged_in": st.get("logged_in"),
        "needs_human": st.get("needs_human"),
        "last_run": st.get("last_run"),
        "last_result": st.get("last_result"),
        "problems": problems,
        "queue": [strip(i) for i in ready],
        "stuck": [dict(strip(i), error=st["errors"].get(i["key"], "")) for i in stuck],
        "posted": st["posted"][:15],
        "last_test": st.get("last_test"),
    }


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "run"
    if cmd == "run":
        print(run(force="--force" in sys.argv))
    elif cmd == "login":
        print(login())
    elif cmd == "setup":
        print(setup())
    elif cmd == "test":
        print(test())
    elif cmd == "debug-tags":
        print(debug_tags())
    elif cmd == "status":
        print(json.dumps(status(), ensure_ascii=False, indent=1))
    else:
        print(__doc__)
