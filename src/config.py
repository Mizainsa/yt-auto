"""Static configuration for the 3ashanKetha automation."""
from __future__ import annotations

import os
from pathlib import Path
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parent.parent
ASSETS = ROOT / "assets"
FONTS = ASSETS / "fonts"
EMOJI_DIR = ASSETS / "emoji"
STATE = ROOT / "state"
WORK = ROOT / "work"
HISTORY_FILE = STATE / "history.json"
RUNS_DIR = STATE / "runs"
TOKEN_FILE = STATE / "yt_token.enc"

TZ = ZoneInfo("Asia/Riyadh")

CHANNEL_NAME = "عشان كذا"
CHANNEL_HANDLE = "@3ashanKetha"

# Publishing slots (Riyadh local time, 24h). One long video + three Shorts per day.
SLOTS = [
    {"kind": "short", "hour": 13, "minute": 0},
    {"kind": "short", "hour": 16, "minute": 0},
    {"kind": "long", "hour": 18, "minute": 0},
    {"kind": "short", "hour": 21, "minute": 0},
]

# Seed searches used to read what is trending in the niche.
TREND_QUERIES = [
    "علم النفس",
    "تربية الأطفال",
    "سلوك الأطفال",
    "لغة الجسد",
    "تحليل الشخصية",
    "عناد الطفل",
    "عادات غريبة تكشف شخصيتك",
    "علم النفس السلوكي",
    "كيف تتعامل مع طفلك",
    "حقائق نفسية",
]

# Gemini model preference (matched against model ids returned by the API).
TEXT_MODEL_PREFS = [
    "gemini-3.5-flash-lite",
    "gemini-3.1-flash-lite",
    "gemma-4-31b",
    "gemma-4-26b",
    "gemini-3.8-flash",
    "gemini-3.6-flash",
    "gemini-3-flash",
    "gemini-2.5-flash-lite",
]
TTS_MODEL_PREFS = [
    "gemini-3.8-flash-tts",
    "gemini-3.8-flash-lite-tts",
    "gemini-3.1-flash-tts",
    "gemini-2.5-flash-tts",
    "gemini-2.5-flash-preview-tts",
]
TTS_VOICES = ["Charon", "Orus", "Kore", "Zephyr"]
EDGE_TTS_VOICE = "ar-SA-HamedNeural"

# Video formats
LONG_SIZE = (1920, 1080)
SHORT_SIZE = (1080, 1920)
FPS = 30

# Target lengths
LONG_SECTIONS = 6          # TTS requests for the long video
LONG_WORDS = (850, 1050)   # roughly 6-8 minutes of narration
SHORT_WORDS = (95, 135)    # roughly 40-55 seconds

# Colour palettes; one is picked per video so the visuals vary between uploads.
PALETTES = [
    {"bg": "#FFF4E6", "bg2": "#FFE3C4", "ink": "#1E2A4A", "accent": "#FF6B57", "accent2": "#2EC4B6", "accent3": "#FFC93C", "card": "#FFFFFF"},
    {"bg": "#EEF6FF", "bg2": "#D6E9FF", "ink": "#14213D", "accent": "#3A86FF", "accent2": "#FF006E", "accent3": "#FFBE0B", "card": "#FFFFFF"},
    {"bg": "#F1FAEE", "bg2": "#D8F0DC", "ink": "#1D3557", "accent": "#E63946", "accent2": "#457B9D", "accent3": "#F4A261", "card": "#FFFFFF"},
    {"bg": "#FDF0F5", "bg2": "#F9D5E5", "ink": "#2B1B3D", "accent": "#9B5DE5", "accent2": "#00BBF9", "accent3": "#FEE440", "card": "#FFFFFF"},
    {"bg": "#FFF8E1", "bg2": "#FFECB3", "ink": "#263238", "accent": "#FB8500", "accent2": "#219EBC", "accent3": "#8ECAE6", "card": "#FFFFFF"},
    {"bg": "#1B1F3B", "bg2": "#2A2F5B", "ink": "#FFFFFF", "accent": "#FF7A59", "accent2": "#43D9AD", "accent3": "#FFD166", "card": "#2F3566"},
]

GITHUB_REPOSITORY = os.environ.get("GITHUB_REPOSITORY", "Mizainsa/yt-auto")
OWNER_MENTION = "@Mizainsa"
CONTROL_LABEL = "control"
REPORT_LABEL = "daily-report"
CONTROL_TITLE = "تشغيل الأتمتة"
REPORT_TITLE = "التقرير اليومي"
