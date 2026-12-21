"""Voices a script and times every beat against the audio."""
from __future__ import annotations

import io
import wave
from pathlib import Path

import numpy as np

from .llm import synthesize_all

RATE = 24000


def _wav_to_np(b: bytes) -> np.ndarray:
    with wave.open(io.BytesIO(b), "rb") as wf:
        rate = wf.getframerate()
        data = np.frombuffer(wf.readframes(wf.getnframes()), dtype=np.int16)
        if wf.getnchannels() > 1:
            data = data.reshape(-1, wf.getnchannels()).mean(axis=1).astype(np.int16)
    if rate != RATE:
        idx = np.linspace(0, len(data) - 1, int(len(data) * RATE / rate))
        data = np.interp(idx, np.arange(len(data)), data).astype(np.int16)
    return data


def _trim(a: np.ndarray, thresh: int = 500) -> np.ndarray:
    loud = np.where(np.abs(a) > thresh)[0]
    if len(loud) == 0:
        return a
    s = max(0, loud[0] - int(0.05 * RATE))
    e = min(len(a), loud[-1] + int(0.12 * RATE))
    return a[s:e]


def voice_script(sections: list[list[dict]], out_wav: Path, voice_index: int = 0) -> tuple[float, str]:
    """Fills beat['start'] / beat['end'] (seconds) in place, writes the WAV.
    Returns (total duration, engine label)."""
    texts = [" ".join(b["text"] for b in sec) for sec in sections]
    wavs, engine = synthesize_all(texts, voice_index)
    lead = np.zeros(int(0.35 * RATE), dtype=np.int16)
    gap = np.zeros(int(0.45 * RATE), dtype=np.int16)
    tail = np.zeros(int(0.9 * RATE), dtype=np.int16)
    pieces = [lead]
    t = len(lead) / RATE
    for sec, wb in zip(sections, wavs):
        a = _trim(_wav_to_np(wb))
        dur = len(a) / RATE
        total_chars = sum(max(1, len(b["text"])) for b in sec)
        cur = t
        for b in sec:
            d = dur * max(1, len(b["text"])) / total_chars
            b["start"], b["end"] = cur, cur + d
            cur += d
        pieces.append(a)
        pieces.append(gap)
        t += dur + len(gap) / RATE
    pieces.append(tail)
    audio = np.concatenate(pieces)
    total = len(audio) / RATE
    # stretch the last beat of each section over the following gap, and the very last beat to the end
    flat = [b for sec in sections for b in sec]
    for i, b in enumerate(flat):
        b["end"] = flat[i + 1]["start"] if i + 1 < len(flat) else total
    flat[0]["start"] = 0.0
    # gentle loudness normalisation
    peak = np.max(np.abs(audio)) or 1
    audio = (audio.astype(np.float32) * (0.89 * 32767 / peak)).astype(np.int16)
    with wave.open(str(out_wav), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(RATE)
        wf.writeframes(audio.tobytes())
    return total, engine
