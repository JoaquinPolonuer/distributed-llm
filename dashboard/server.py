"""HTTP server for the stage screen. Stdlib only, no external assets.

One background thread pumps lines from a source into the `Dashboard` under a
lock. Browsers get the page, a JSON snapshot at /api/state and a
Server-Sent Events stream at /api/stream that pushes snapshots several times
per second, so a reloaded or late tab is immediately complete. /api/receipts
returns every kept answer receipt.
"""
import json
import mimetypes
import threading
import time
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from .events import InvalidEvent, parse
from .state import Dashboard

STATIC = Path(__file__).resolve().parent / "static"
ASSETS = {"/": "index.html", "/index.html": "index.html", "/app.js": "app.js",
          "/style.css": "style.css"}


class Hub:
    """Owns the dashboard state and the thread that feeds it."""

    def __init__(self, dashboard, source_name, *, clock=time.time):
        self.dashboard = dashboard
        self.source_name = source_name
        self.clock = clock
        self.lock = threading.Lock()
        self.stop = threading.Event()
        self.version = 0
        self.ended = False

    def feed(self, lines):
        """Apply lines until the source ends or `stop` is set. Runs on its own thread."""
        try:
            for line in lines:
                if self.stop.is_set():
                    break
                self.ingest(line)
        finally:
            with self.lock:
                self.ended = True
                self.version += 1

    def ingest(self, line):
        try:
            event = parse(line)
        except InvalidEvent:
            with self.lock:
                self.dashboard.reject()
                self.version += 1
            return
        if event is None:
            return
        with self.lock:
            try:
                self.dashboard.apply(event)
            except Exception:  # noqa: BLE001  one odd line must not stop the screen
                self.dashboard.reject()
            self.version += 1

    def snapshot(self):
        with self.lock:
            snap = self.dashboard.snapshot(self.clock())
            snap.update(source=self.source_name, ended=self.ended, version=self.version)
        return snap

    def receipts(self):
        """Every kept receipt, oldest first, to save or print after the demo."""
        with self.lock:
            return list(self.dashboard.receipts.receipts)

    def start(self, lines):
        thread = threading.Thread(target=self.feed, args=(lines,), name="dashboard-feed",
                                  daemon=True)
        thread.start()
        return thread


def make_handler(hub, *, interval_s=0.2):
    class Handler(BaseHTTPRequestHandler):
        server_version = "ElasticDashboard/1"

        def log_message(self, fmt, *args):  # keep the terminal for the demo
            pass

        def do_GET(self):
            path = self.path.split("?", 1)[0]
            if path in ASSETS:
                return self._file(STATIC / ASSETS[path])
            if path == "/api/state":
                return self._json(hub.snapshot())
            if path == "/api/receipts":
                return self._json(hub.receipts())
            if path == "/api/stream":
                return self._stream()
            self.send_error(HTTPStatus.NOT_FOUND)

        def _file(self, file):
            body = file.read_bytes()
            kind = mimetypes.guess_type(file.name)[0] or "application/octet-stream"
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", f"{kind}; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _json(self, data):
            body = json.dumps(data, ensure_ascii=False).encode()
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _stream(self):
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "text/event-stream; charset=utf-8")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Connection", "keep-alive")
            self.end_headers()
            try:
                # Push even without new events: rates decay and "last seen" ages.
                while not hub.stop.is_set():
                    data = json.dumps(hub.snapshot(), ensure_ascii=False)
                    self.wfile.write(f"data: {data}\n\n".encode())
                    self.wfile.flush()
                    hub.stop.wait(interval_s)
            except (BrokenPipeError, ConnectionResetError):
                pass  # tab closed

    return Handler


class Server(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True


def serve(hub, host, port, *, interval_s=0.2):
    return Server((host, port), make_handler(hub, interval_s=interval_s))
