"""ناشر تيك توك — the one-page desktop window to watch the poster and switch it on or off.

Serves page.html and a small API on 127.0.0.1 and opens it as an app window (Chrome or Edge in --app mode, with
its own profile so the window is separate from the owner's browser). Closing the window ends the program.
"""
from __future__ import annotations

import json
import os
import socket
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import poster  # noqa: E402

PYTHONW = Path(sys.executable).with_name("pythonw.exe")
NO_WINDOW = 0x08000000 | 0x00000008   # CREATE_NO_WINDOW | DETACHED_PROCESS
CACHE = {"at": 0.0, "data": None}
CACHE_S = 25


def spawn(*args: str) -> None:
    exe = str(PYTHONW if PYTHONW.exists() else sys.executable)
    subprocess.Popen([exe, str(HERE / "poster.py"), *args], cwd=str(HERE),
                     creationflags=NO_WINDOW if os.name == "nt" else 0, close_fds=True)


def status(fresh: bool = False) -> dict:
    if fresh or not CACHE["data"] or time.time() - CACHE["at"] > CACHE_S:
        try:
            CACHE["data"] = poster.status()
        except Exception as err:  # noqa: BLE001 - the page shows it
            CACHE["data"] = {"error": str(err)}
        CACHE["at"] = time.time()
    data = dict(CACHE["data"])
    cfg, st = poster.config(), poster.state()   # cheap local values always fresh
    data["enabled"] = bool(cfg.get("enabled"))
    data["running"] = poster.LOCK.exists() and time.time() - poster.LOCK.stat().st_mtime < poster.LOCK_STALE_MIN * 60
    for k in ("logged_in", "needs_human", "last_run", "last_result", "last_test"):
        data[k] = st.get(k)
    data["posted"] = st["posted"][:15]
    return data


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):  # quiet
        pass

    def send(self, code: int, body: bytes, kind: str) -> None:
        self.send_response(code)
        self.send_header("Content-Type", kind)
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def send_json(self, data) -> None:
        self.send(200, json.dumps(data, ensure_ascii=False).encode("utf-8"), "application/json; charset=utf-8")

    def do_GET(self):
        if self.path in ("/", "/index.html"):
            self.send(200, (HERE / "page.html").read_bytes(), "text/html; charset=utf-8")
        elif self.path == "/icon.ico":
            self.send(200, (HERE / "icon.ico").read_bytes(), "image/x-icon")
        elif self.path.startswith("/api/status"):
            self.send_json(status(fresh="fresh" in self.path))
        else:
            self.send(404, b"", "text/plain")

    def do_POST(self):
        size = int(self.headers.get("Content-Length") or 0)
        body = json.loads(self.rfile.read(size) or b"{}") if size else {}
        if self.path == "/api/toggle":
            cfg = poster.config()
            cfg["enabled"] = not cfg.get("enabled")
            poster.save_json(poster.CONFIG, cfg)
            poster.log("switched " + ("on" if cfg["enabled"] else "off") + " from the window")
            self.send_json({"enabled": cfg["enabled"]})
        elif self.path == "/api/run":
            spawn("run", "--force")
            self.send_json({"ok": True})
        elif self.path == "/api/login":
            spawn("login")
            self.send_json({"ok": True})
        elif self.path == "/api/retry":
            st = poster.state()
            st["attempts"].pop(str(body.get("key", "")), None)
            st["errors"].pop(str(body.get("key", "")), None)
            poster.save_json(poster.STATE, st)
            CACHE["data"] = None
            self.send_json({"ok": True})
        else:
            self.send(404, b"", "text/plain")


def browser_exe() -> str:
    candidates = []
    if os.name == "nt":
        import winreg
        for root in (winreg.HKEY_CURRENT_USER, winreg.HKEY_LOCAL_MACHINE):
            for name in ("chrome.exe", "msedge.exe"):
                try:
                    with winreg.OpenKey(root, r"SOFTWARE\Microsoft\Windows\CurrentVersion\App Paths\\" + name) as k:
                        candidates.append(winreg.QueryValue(k, None))
                except OSError:
                    pass
        pf = [os.environ.get(v, "") for v in ("ProgramFiles", "ProgramFiles(x86)", "LOCALAPPDATA")]
        candidates += [str(Path(p) / "Google/Chrome/Application/chrome.exe") for p in pf if p]
        candidates += [str(Path(p) / "Microsoft/Edge/Application/msedge.exe") for p in pf if p]
    for c in candidates:
        if c and Path(c).exists():
            return c
    raise SystemExit("ما لقيت Chrome ولا Edge")


def main() -> None:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    profile = HERE / "app-profile"
    proc = subprocess.Popen([browser_exe(), f"--app=http://127.0.0.1:{port}/", f"--user-data-dir={profile}",
                             "--window-size=560,860", "--no-first-run", "--no-default-browser-check"])
    proc.wait()
    server.shutdown()


if __name__ == "__main__":
    main()
