"""YouTube Data API: OAuth (device flow + refresh), upload, thumbnails, stats, search."""
from __future__ import annotations

import base64
import hashlib
import json
import os
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

import requests
from cryptography.fernet import Fernet

from .config import STATE, TOKEN_FILE
from .util import log

API = "https://www.googleapis.com/youtube/v3"
UPLOAD = "https://www.googleapis.com/upload/youtube/v3"
SCOPES = "https://www.googleapis.com/auth/youtube https://www.googleapis.com/auth/youtube.upload"
CLIENT_FILE = STATE / "oauth_client.json"


# ------------------------------------------------------------------ token storage

def _client() -> tuple[str, str]:
    cid = os.environ.get("YT_CLIENT_ID", "").strip()
    if not cid and CLIENT_FILE.exists():
        cid = json.loads(CLIENT_FILE.read_text())["client_id"]
    secret = os.environ.get("YT_CLIENT_SECRET", "").strip()
    if not cid or not secret:
        raise RuntimeError("YouTube OAuth client id/secret missing")
    return cid, secret


def _fernet() -> Fernet:
    material = (os.environ.get("GEMINI_API_KEY", "") + "|" + os.environ.get("YT_CLIENT_SECRET", "") + "|3ashanKetha").encode()
    return Fernet(base64.urlsafe_b64encode(hashlib.sha256(material).digest()))


def save_refresh_token(token: str) -> None:
    TOKEN_FILE.parent.mkdir(parents=True, exist_ok=True)
    TOKEN_FILE.write_bytes(_fernet().encrypt(token.encode()))


def load_refresh_token() -> str:
    if not TOKEN_FILE.exists():
        raise RuntimeError("YouTube is not authorised yet (state/yt_token.enc missing)")
    return _fernet().decrypt(TOKEN_FILE.read_bytes()).decode()


_access = {"token": None, "exp": 0.0}


def access_token() -> str:
    if _access["token"] and time.time() < _access["exp"] - 60:
        return _access["token"]
    cid, secret = _client()
    r = requests.post("https://oauth2.googleapis.com/token", data={
        "client_id": cid, "client_secret": secret, "refresh_token": load_refresh_token(),
        "grant_type": "refresh_token"}, timeout=60)
    if r.status_code != 200:
        raise RuntimeError(f"token refresh failed HTTP {r.status_code}: {r.text[:300]}")
    js = r.json()
    _access["token"] = js["access_token"]
    _access["exp"] = time.time() + int(js.get("expires_in", 3600))
    return _access["token"]


def authorised() -> bool:
    try:
        access_token()
        return True
    except Exception as e:  # noqa: BLE001
        log(f"YouTube auth not ready: {e}")
        return False


# ------------------------------------------------------------------ device flow (one-time setup)

def device_start() -> dict:
    cid, _ = _client()
    r = requests.post("https://oauth2.googleapis.com/device/code", data={"client_id": cid, "scope": SCOPES}, timeout=60)
    r.raise_for_status()
    return r.json()


def device_poll(device_code: str, interval: int, timeout_s: int = 1500) -> str:
    cid, secret = _client()
    deadline = time.time() + timeout_s
    wait = max(5, interval)
    while time.time() < deadline:
        time.sleep(wait)
        r = requests.post("https://oauth2.googleapis.com/token", data={
            "client_id": cid, "client_secret": secret, "device_code": device_code,
            "grant_type": "urn:ietf:params:oauth:grant-type:device_code"}, timeout=60)
        js = r.json()
        if r.status_code == 200 and js.get("refresh_token"):
            return js["refresh_token"]
        err = js.get("error")
        if err == "authorization_pending":
            continue
        if err == "slow_down":
            wait += 5
            continue
        raise RuntimeError(f"device authorisation failed: {err} {js.get('error_description', '')}")
    raise RuntimeError("device authorisation timed out")


# ------------------------------------------------------------------ API helpers

def _h() -> dict:
    return {"Authorization": f"Bearer {access_token()}"}


def api_get(path: str, params: dict) -> dict:
    r = requests.get(f"{API}/{path}", params=params, headers=_h(), timeout=60)
    if r.status_code != 200:
        raise RuntimeError(f"GET {path} HTTP {r.status_code}: {r.text[:300]}")
    return r.json()


def upload_video(path: Path, title: str, description: str, tags: list[str], publish_at: datetime | None,
                 category: str = "27") -> str:
    status = {"selfDeclaredMadeForKids": False, "embeddable": True, "license": "youtube"}
    if publish_at and publish_at > datetime.now(timezone.utc) + timedelta(minutes=20):
        status["privacyStatus"] = "private"
        status["publishAt"] = publish_at.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.000Z")
    else:
        status["privacyStatus"] = "public"
    meta = {"snippet": {"title": title[:100], "description": description[:4900], "tags": tags[:30],
                        "categoryId": category, "defaultLanguage": "ar", "defaultAudioLanguage": "ar"},
            "status": status}
    size = path.stat().st_size
    init = requests.post(f"{UPLOAD}/videos", params={"uploadType": "resumable", "part": "snippet,status"},
                         headers={**_h(), "Content-Type": "application/json; charset=UTF-8",
                                  "X-Upload-Content-Type": "video/mp4", "X-Upload-Content-Length": str(size)},
                         data=json.dumps(meta, ensure_ascii=False).encode("utf-8"), timeout=60)
    if init.status_code != 200:
        raise RuntimeError(f"upload init HTTP {init.status_code}: {init.text[:400]}")
    loc = init.headers["Location"]
    for attempt in range(5):
        with open(path, "rb") as f:
            r = requests.put(loc, data=f, headers={**_h(), "Content-Type": "video/mp4", "Content-Length": str(size)},
                             timeout=3600)
        if r.status_code in (200, 201):
            vid = r.json()["id"]
            log(f"uploaded {path.name} -> {vid} ({status['privacyStatus']}{' at ' + status.get('publishAt', '') if 'publishAt' in status else ''})")
            return vid
        log(f"upload attempt {attempt+1} HTTP {r.status_code}: {r.text[:200]}")
        time.sleep(10 * (attempt + 1))
    raise RuntimeError(f"upload failed after retries: HTTP {r.status_code} {r.text[:300]}")


def set_thumbnail(video_id: str, jpg: Path) -> None:
    r = requests.post(f"{UPLOAD}/thumbnails/set", params={"videoId": video_id},
                      headers={**_h(), "Content-Type": "image/jpeg"}, data=jpg.read_bytes(), timeout=120)
    if r.status_code != 200:
        raise RuntimeError(f"thumbnail HTTP {r.status_code}: {r.text[:300]}")


def video_stats(ids: list[str]) -> dict[str, dict]:
    out = {}
    for i in range(0, len(ids), 50):
        js = api_get("videos", {"part": "statistics,status,snippet", "id": ",".join(ids[i:i+50])})
        for it in js.get("items", []):
            out[it["id"]] = {"views": int(it["statistics"].get("viewCount", 0)),
                             "likes": int(it["statistics"].get("likeCount", 0)),
                             "comments": int(it["statistics"].get("commentCount", 0)),
                             "privacy": it["status"].get("privacyStatus"),
                             "title": it["snippet"]["title"]}
    return out


def channel_stats() -> dict:
    js = api_get("channels", {"part": "statistics,snippet", "mine": "true"})
    it = js["items"][0]
    s = it["statistics"]
    return {"title": it["snippet"]["title"], "subscribers": int(s.get("subscriberCount", 0)),
            "views": int(s.get("viewCount", 0)), "videos": int(s.get("videoCount", 0))}


def search_trending(query: str, days: int = 30, n: int = 25) -> list[dict]:
    after = (datetime.now(timezone.utc) - timedelta(days=days)).strftime("%Y-%m-%dT%H:%M:%SZ")
    js = api_get("search", {"part": "snippet", "type": "video", "q": query, "order": "viewCount",
                            "publishedAfter": after, "relevanceLanguage": "ar", "regionCode": "SA", "maxResults": n})
    ids = [it["id"]["videoId"] for it in js.get("items", []) if it.get("id", {}).get("videoId")]
    if not ids:
        return []
    vs = api_get("videos", {"part": "statistics,snippet", "id": ",".join(ids)})
    out = []
    now = datetime.now(timezone.utc)
    for it in vs.get("items", []):
        pub = datetime.fromisoformat(it["snippet"]["publishedAt"].replace("Z", "+00:00"))
        age = max(1, (now - pub).days)
        out.append({"title": it["snippet"]["title"], "channel": it["snippet"]["channelTitle"],
                    "views": int(it["statistics"].get("viewCount", 0)), "age_days": age})
    return out
