"""Small shared helpers."""
from __future__ import annotations

import json
import sys
import time
from datetime import datetime
from pathlib import Path

from .config import TZ


def log(msg: str) -> None:
    stamp = datetime.now(TZ).strftime("%H:%M:%S")
    print(f"[{stamp}] {msg}", flush=True)


def now() -> datetime:
    return datetime.now(TZ)


def read_json(path: Path, default):
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except (FileNotFoundError, json.JSONDecodeError):
        return default


def write_json(path: Path, data) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def retry(fn, tries: int = 3, wait: float = 5.0, what: str = "call"):
    last = None
    for i in range(tries):
        try:
            return fn()
        except Exception as e:  # noqa: BLE001
            last = e
            log(f"{what} failed (try {i+1}/{tries}): {e}")
            if i < tries - 1:
                time.sleep(wait * (i + 1))
    raise last


class StageError(RuntimeError):
    """Error tagged with the pipeline stage where it happened (for the daily report)."""

    def __init__(self, stage: str, err: Exception | str):
        self.stage = stage
        super().__init__(f"{stage}: {err}")


def die(msg: str) -> None:
    log(msg)
    sys.exit(1)
