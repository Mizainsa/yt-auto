"""Reads the structure of a model video the owner picked (brain.watch_file, Gemini video understanding) and keeps it
in pipeline/assets/model_videos.json, where every script of the engine sees it.

    GEMINI_API_KEY=... python tools/study_video.py <video.mp4> <source url> <views> [out.json]
"""
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "pipeline"))
import brain  # noqa: E402

path, source, views = sys.argv[1], sys.argv[2], int(sys.argv[3])
out = sys.argv[4] if len(sys.argv) > 4 else brain.MODEL_VIDEOS
bp = brain.watch_file(path)
bp.update({"source": source, "views": views})
try:
    rows = json.load(open(out, encoding="utf-8"))
except (OSError, ValueError):
    rows = []
rows = [r for r in rows if r.get("source") != source] + [bp]
json.dump(rows, open(out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print(json.dumps(bp, ensure_ascii=False, indent=1))
