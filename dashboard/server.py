"""Live training dashboard: python -m dashboard.server --runs runs --port 8050

Listens on localhost only. From another machine, reach it through an SSH tunnel.
"""
from __future__ import annotations

import argparse
import json
import re
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

from chess_consciousness.critic.stockfish import StockfishCritic

from .bench import Bench
from .data import Analyst, Store, SystemSampler, read_json
from .video import VideoMaker

PAGE = Path(__file__).with_name("index.html")


class App:
    def __init__(self, root: Path, stockfish: str):
        root.mkdir(parents=True, exist_ok=True)
        self.store = Store(root)
        self.system = SystemSampler(root)
        self.bench = Bench(root)
        self.videos = VideoMaker(self.store)
        self.analyst = Analyst(self.store, lambda: StockfishCritic(stockfish, nodes=1000))
        for t in (self.system, self.videos, self.analyst):
            t.start()

    def api(self, name: str, q: dict):
        if name == "runs":
            return {"now": time.time(), "runs": [r.summary() for r in self.store.scan()]}
        if name == "system":
            return self.system.history(min(1440.0, float(q.get("minutes", 15))))
        if name == "experiments":
            return self.bench.overview()
        if name == "experiment":
            return self.bench.summary(q["plan"])
        if name == "example":
            return self.bench.example(q["plan"], q["condition"], q["id"])
        run = self.store.get(q["run"])
        if name == "metrics":
            return run.metrics()
        if name == "index":
            run.refresh()
            return {"rows": run.rows[int(q.get("since", 0)) :]}
        if name == "decision":
            run.refresh()
            return run.decision(int(q["i"]))
        if name == "games":
            return {"games": run.games(), "jobs": self.videos.jobs(run.name)}
        if name == "influence":
            return (read_json(run.folder / "summary.json") or {}).get("influence") or {}
        if name == "log":
            log = run.folder / "console.log"
            text = log.read_bytes()[-12000:].decode("utf-8", "replace") if log.exists() else ""
            lines = [x.split("\r")[-1] for x in text.split("\n")]
            return {"lines": [x for x in lines if x.strip()][-40:]}
        raise KeyError(name)


def handler(app: App):
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *args):
            pass

        def _local(self) -> bool:
            """Refuse other host names, so a web page cannot reach this via DNS tricks."""
            host = (self.headers.get("Host") or "").rsplit(":", 1)[0]
            return host in ("localhost", "127.0.0.1")

        def _send(self, body: bytes, kind: str, code: int = 200, extra=()):
            self.send_response(code)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            for k, v in extra:
                self.send_header(k, v)
            self.end_headers()
            self.wfile.write(body)

        def _json(self, data, code=200):
            self._send(json.dumps(data).encode(), "application/json", code)

        def _video(self, run: str, name: str, download: bool):
            folder = app.store.get(run).folder / "videos"
            if not re.fullmatch(r"[A-Za-z0-9_-]+\.mp4", name) or not (folder / name).exists():
                raise KeyError(name)
            data = (folder / name).read_bytes()
            extra = [("Accept-Ranges", "bytes")]
            if download:
                extra.append(("Content-Disposition", f'attachment; filename="{run}_{name}"'))
            m = re.fullmatch(r"bytes=(\d*)-(\d*)", self.headers.get("Range") or "")
            if not m or m.group(0) == "bytes=-":
                return self._send(data, "video/mp4", 200, extra)
            if m.group(1):
                lo, hi = int(m.group(1)), int(m.group(2) or len(data) - 1)
            else:
                lo, hi = max(0, len(data) - int(m.group(2))), len(data) - 1
            hi = min(hi, len(data) - 1)
            if lo > hi:
                return self._send(b"", "video/mp4", 416,
                                  [("Content-Range", f"bytes */{len(data)}")])  # fmt: skip
            extra.append(("Content-Range", f"bytes {lo}-{hi}/{len(data)}"))
            self._send(data[lo : hi + 1], "video/mp4", 206, extra)

        def _route(self, post: bool):
            if not self._local():
                return self._json({"error": "localhost only"}, 403)
            url = urlparse(self.path)
            q = {k: v[0] for k, v in parse_qs(url.query).items()}
            parts = url.path.strip("/").split("/")
            try:
                if post:
                    if parts != ["api", "render"]:
                        raise KeyError(url.path)
                    app.videos.request(app.store.get(q["run"]).name, q["game"])
                    return self._json({"ok": True})
                if url.path == "/":
                    return self._send(PAGE.read_bytes(), "text/html; charset=utf-8")
                if parts[0] == "api" and len(parts) == 2:
                    return self._json(app.api(parts[1], q))
                if parts[0] == "video" and len(parts) == 3:
                    return self._video(parts[1], parts[2], "download" in q)
                raise KeyError(url.path)
            except (KeyError, IndexError, ValueError) as e:
                self._json({"error": f"{type(e).__name__}: {e}"}, 404)
            except (BrokenPipeError, ConnectionResetError):
                pass

        def do_GET(self):
            self._route(False)

        def do_POST(self):
            self._route(True)

    return Handler


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="runs")
    ap.add_argument("--port", type=int, default=8050)
    ap.add_argument("--stockfish", default="stockfish")
    args = ap.parse_args()
    app = App(Path(args.runs), args.stockfish)
    server = ThreadingHTTPServer(("127.0.0.1", args.port), handler(app))
    server.daemon_threads = True
    print(f"dashboard on http://localhost:{args.port}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
