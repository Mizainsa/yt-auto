"""Text and speech generation.

Text: FreeLLMAPI gateway (running inside the GitHub job, one unified key over the
Gemini key + keyless providers) -> direct Gemini models as fallback.
Speech: direct Gemini TTS models (rotating across models/voices) -> FreeLLMAPI
/v1/audio/speech -> edge-tts.
"""
from __future__ import annotations

import base64
import io
import json
import os
import re
import subprocess
import tempfile
import time
import wave
from pathlib import Path

import requests

from .config import EDGE_TTS_VOICE, TEXT_MODEL_PREFS, TTS_MODEL_PREFS, TTS_VOICES
from .util import log

GEMINI_BASE = "https://generativelanguage.googleapis.com/v1beta"
_models_cache: list[str] | None = None
_dead_tts: set[str] = set()
_dead_text: set[str] = set()
USAGE = {"text": [], "tts": []}


def _gkey() -> str:
    k = os.environ.get("GEMINI_API_KEY", "").strip()
    if not k:
        raise RuntimeError("GEMINI_API_KEY is not set")
    return k


def list_models() -> list[str]:
    global _models_cache
    if _models_cache is None:
        names, token = [], None
        while True:
            params = {"pageSize": 1000}
            if token:
                params["pageToken"] = token
            r = requests.get(f"{GEMINI_BASE}/models", params=params, headers={"x-goog-api-key": _gkey()}, timeout=60)
            r.raise_for_status()
            js = r.json()
            for m in js.get("models", []):
                if "generateContent" in m.get("supportedGenerationMethods", []):
                    names.append(m["name"].split("/", 1)[1])
            token = js.get("nextPageToken")
            if not token:
                break
        _models_cache = names
        log(f"gemini models available: {len(names)}")
    return _models_cache


def _ranked(prefs: list[str], want_tts: bool) -> list[str]:
    avail = list_models()
    out = []
    for p in prefs:
        for a in avail:
            is_tts = "tts" in a
            if is_tts != want_tts:
                continue
            if a == p or a.startswith(p + "-") or a.startswith(p):
                if a not in out:
                    out.append(a)
    if want_tts:
        for a in avail:
            if "tts" in a and a not in out:
                out.append(a)
    return out


# ------------------------------------------------------------------ JSON helpers

def _extract_json(text: str):
    text = text.strip()
    text = re.sub(r"^```(?:json)?\s*", "", text)
    text = re.sub(r"\s*```$", "", text)
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass
    start = min([i for i in (text.find("{"), text.find("[")) if i >= 0], default=-1)
    if start < 0:
        raise ValueError("no JSON in model output")
    opener = text[start]
    closer = "}" if opener == "{" else "]"
    end = text.rfind(closer)
    return json.loads(text[start:end + 1])


# ------------------------------------------------------------------ text

def _gateway_chat(prompt: str, temperature: float) -> str:
    url = os.environ.get("FREELLM_URL", "").rstrip("/")
    key = os.environ.get("FREELLM_KEY", "")
    if not url or not key:
        raise RuntimeError("gateway not running")
    body = {"model": os.environ.get("FREELLM_MODEL", "auto"),
            "messages": [{"role": "user", "content": prompt}],
            "temperature": temperature, "max_tokens": 12000}
    r = requests.post(f"{url}/v1/chat/completions", json=body, headers={"Authorization": f"Bearer {key}"}, timeout=300)
    if r.status_code != 200:
        raise RuntimeError(f"gateway HTTP {r.status_code}: {r.text[:300]}")
    js = r.json()
    used = js.get("model", "?")
    USAGE["text"].append(f"FreeLLMAPI:{used}")
    return js["choices"][0]["message"]["content"]


def _gemini_text(model: str, prompt: str, temperature: float, as_json: bool) -> str:
    cfg = {"temperature": temperature, "maxOutputTokens": 16000}
    if as_json and not model.startswith("gemma"):
        cfg["responseMimeType"] = "application/json"
    body = {"contents": [{"role": "user", "parts": [{"text": prompt}]}], "generationConfig": cfg}
    r = requests.post(f"{GEMINI_BASE}/models/{model}:generateContent", json=body,
                      headers={"x-goog-api-key": _gkey()}, timeout=300)
    if r.status_code != 200:
        raise RuntimeError(f"{model} HTTP {r.status_code}: {r.text[:300]}")
    js = r.json()
    parts = js["candidates"][0]["content"]["parts"]
    USAGE["text"].append(f"Gemini:{model}")
    return "".join(p.get("text", "") for p in parts if not p.get("thought"))


def generate_json(prompt: str, temperature: float = 0.85, validate=None):
    """Returns parsed JSON. Tries the gateway first, then Gemini models directly."""
    errors = []
    attempts = [("gateway", None)] + [("gemini", m) for m in _ranked(TEXT_MODEL_PREFS, False) if m not in _dead_text]
    for kind, model in attempts:
        for _ in range(2):
            try:
                raw = _gateway_chat(prompt, temperature) if kind == "gateway" else _gemini_text(model, prompt, temperature, True)
                data = _extract_json(raw)
                if validate:
                    validate(data)
                return data
            except Exception as e:  # noqa: BLE001
                msg = str(e)
                errors.append(f"{kind}:{model or ''}: {msg[:160]}")
                log(f"text via {kind} {model or ''} failed: {msg[:200]}")
                if kind == "gemini" and (" 429" in msg or "HTTP 429" in msg or "HTTP 404" in msg or "HTTP 403" in msg):
                    _dead_text.add(model)
                    break
                if kind == "gateway" and "not running" in msg:
                    break
                time.sleep(4)
    raise RuntimeError("all text models failed: " + " | ".join(errors[-6:]))


# ------------------------------------------------------------------ speech

def _pcm_to_wav(pcm: bytes, rate: int = 24000) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(rate)
        wf.writeframes(pcm)
    return buf.getvalue()


_TTS_STYLE = ("Read the following Arabic text aloud as a warm, engaging Saudi Gulf storyteller, natural pace, "
              "clear pronunciation, expressive but calm. Read only the Arabic text:\n\n")


def _gemini_tts(model: str, voice: str, text: str) -> bytes:
    body = {
        "contents": [{"role": "user", "parts": [{"text": _TTS_STYLE + text}]}],
        "generationConfig": {"responseModalities": ["AUDIO"],
                              "speechConfig": {"voiceConfig": {"prebuiltVoiceConfig": {"voiceName": voice}}}},
    }
    r = requests.post(f"{GEMINI_BASE}/models/{model}:generateContent", json=body,
                      headers={"x-goog-api-key": _gkey()}, timeout=600)
    if r.status_code != 200:
        raise RuntimeError(f"{model}/{voice} HTTP {r.status_code}: {r.text[:300]}")
    js = r.json()
    part = js["candidates"][0]["content"]["parts"][0]["inlineData"]
    mime = part.get("mimeType", "")
    rate = 24000
    m = re.search(r"rate=(\d+)", mime)
    if m:
        rate = int(m.group(1))
    pcm = base64.b64decode(part["data"])
    if len(pcm) < rate:  # less than half a second of audio means something went wrong
        raise RuntimeError(f"{model} returned too little audio")
    USAGE["tts"].append(f"Gemini:{model}:{voice}")
    return _pcm_to_wav(pcm, rate)


def _gateway_tts(text: str) -> bytes:
    url = os.environ.get("FREELLM_URL", "").rstrip("/")
    key = os.environ.get("FREELLM_KEY", "")
    if not url or not key:
        raise RuntimeError("gateway not running")
    r = requests.post(f"{url}/v1/audio/speech", json={"model": "auto", "input": text, "voice": "alloy", "response_format": "wav"},
                      headers={"Authorization": f"Bearer {key}"}, timeout=600)
    if r.status_code != 200 or len(r.content) < 20000:
        raise RuntimeError(f"gateway speech HTTP {r.status_code}: {r.text[:200] if r.status_code != 200 else 'short audio'}")
    USAGE["tts"].append("FreeLLMAPI:speech")
    return _to_wav(r.content)


def _edge_tts(text: str) -> bytes:
    with tempfile.TemporaryDirectory() as td:
        mp3 = Path(td) / "e.mp3"
        subprocess.run(["edge-tts", "--voice", EDGE_TTS_VOICE, "--text", text, "--write-media", str(mp3)],
                       check=True, capture_output=True, timeout=600)
        USAGE["tts"].append(f"edge-tts:{EDGE_TTS_VOICE}")
        return _to_wav(mp3.read_bytes())


def _to_wav(data: bytes) -> bytes:
    """Normalise any audio bytes to 24 kHz mono 16-bit WAV with ffmpeg."""
    with tempfile.TemporaryDirectory() as td:
        src = Path(td) / "in.bin"
        dst = Path(td) / "out.wav"
        src.write_bytes(data)
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(src), "-ac", "1", "-ar", "24000",
                        "-sample_fmt", "s16", str(dst)], check=True)
        return dst.read_bytes()


def _gemini_chunk(text: str, voice: str, errors: list) -> bytes:
    """One chunk with a fixed voice; rotates across Gemini TTS models as quotas run out."""
    models = [m for m in _ranked(TTS_MODEL_PREFS, True) if m not in _dead_tts]
    for model in models:
        for attempt in range(2):
            try:
                wav = _gemini_tts(model, voice, text)
                time.sleep(21)  # free tier: 3 requests per minute per model
                return wav
            except Exception as e:  # noqa: BLE001
                msg = str(e)
                errors.append(msg[:160])
                log(f"tts {model}/{voice} failed: {msg[:200]}")
                if "HTTP 429" in msg or "HTTP 404" in msg or "HTTP 403" in msg:
                    _dead_tts.add(model)
                    break
                if "HTTP 400" in msg:
                    raise
                time.sleep(8)
    raise RuntimeError("no Gemini TTS model left")


def synthesize_all(chunks: list[str], voice_index: int = 0) -> tuple[list[bytes], str]:
    """Voices every chunk with ONE engine/voice so the narrator never changes mid-video.
    Returns (wav bytes per chunk, engine label)."""
    errors: list[str] = []
    voices = TTS_VOICES[voice_index % len(TTS_VOICES):] + TTS_VOICES[:voice_index % len(TTS_VOICES)]
    for voice in voices[:2]:
        try:
            out = [_gemini_chunk(c, voice, errors) for c in chunks]
            return out, f"Gemini TTS ({voice})"
        except Exception as e:  # noqa: BLE001
            errors.append(f"gemini/{voice}: {str(e)[:160]}")
            log(f"Gemini voice {voice} could not finish: {e}")
            if "no Gemini TTS model left" in str(e):
                break
    for fn, label in ((_gateway_tts, "FreeLLMAPI speech"), (_edge_tts, f"edge-tts ({EDGE_TTS_VOICE})")):
        try:
            return [fn(c) for c in chunks], label
        except Exception as e:  # noqa: BLE001
            errors.append(f"{label}: {str(e)[:160]}")
            log(f"{label} failed: {e}")
    raise RuntimeError("all speech engines failed: " + " | ".join(errors[-6:]))
