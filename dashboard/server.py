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
from urllib.parse import parse_qs

from .events import InvalidEvent, parse
from .state import Dashboard

STATIC = Path(__file__).resolve().parent / "static"
ASSETS = {"/": "index.html", "/index.html": "index.html", "/app.js": "app.js",
          "/style.css": "style.css"}


class Hub:
    """Owns the dashboard state and the thread that feeds it."""

    def __init__(self, dashboard, source_name, *, clock=time.time, name="Oficina"):
        self.dashboard = dashboard
        self.source_name = source_name
        self.name = name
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

    def summary(self):
        """Only aggregate telemetry for the cluster directory, never user text."""
        with self.lock:
            d = self.dashboard
            nodes = [n for n in d.nodes.values() if n.layers]
            coverage = d.coverage()
            active = bool(nodes and not self.ended and not coverage["holes"]
                          and all(n.status == "up" for n in nodes))
            return dict(name=self.name, source=self.source_name, active=active,
                        model=(d.plan or {}).get("model") or (d.request or {}).get("model"),
                        layers=coverage["total"], costs=d.receipts.costs.copy(),
                        macs=sum(n.status == "up" and n.role != "standby" for n in d.nodes.values()),
                        answers=d.completed, tokens=sum(row["tokens"] for row in d.receipts.ledger.values()),
                        stages=[dict(id=n.id, layers=n.layers) for n in sorted(nodes, key=lambda n: n.layers)])

    def receipts(self):
        """Every kept receipt, oldest first, to save or print after the demo."""
        with self.lock:
            return list(self.dashboard.receipts.receipts)

    def start(self, lines):
        thread = threading.Thread(target=self.feed, args=(lines,), name="dashboard-feed",
                                  daemon=True)
        thread.start()
        return thread


def make_handler(hub, *, interval_s=0.2, others=(), projector=False):
    clusters = (hub, *others)

    class Handler(BaseHTTPRequestHandler):
        server_version = "ElasticDashboard/1"

        def log_message(self, fmt, *args):  # keep the terminal for the demo
            pass

        def do_GET(self):
            path, _, query = self.path.partition("?")
            if path == "/api/clusters":
                return self._json([item.summary() for item in clusters], summary=True)
            if path in ASSETS:
                return self._file(STATIC / ASSETS[path])
            key = parse_qs(query).get("cluster", ["0"])[0]
            if not key.isdecimal() or len(key) > 6 or int(key) >= len(clusters):
                return self.send_error(HTTPStatus.NOT_FOUND)
            selected = clusters[int(key)]
            if path == "/api/state":
                return self._json(selected.snapshot())
            if path == "/api/receipts":
                return self._json(selected.receipts())
            if path == "/api/stream":
                return self._stream(selected)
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

        def _json(self, data, *, summary=False):
            body = json.dumps(data, ensure_ascii=False).encode()
            self.send_response(HTTPStatus.OK)
            origin = self.headers.get("Origin")
            if projector and summary and origin in ("http://127.0.0.1:8787", "http://localhost:8787"):
                self.send_header("Access-Control-Allow-Origin", origin)
                self.send_header("Vary", "Origin")
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _stream(self, selected):
            self.close_connection = True
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "text/event-stream; charset=utf-8")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Connection", "close")
            self.end_headers()
            try:
                # Push even without new events: rates decay and "last seen" ages.
                while not selected.stop.is_set():
                    data = json.dumps(selected.snapshot(), ensure_ascii=False)
                    self.wfile.write(f"data: {data}\n\n".encode())
                    self.wfile.flush()
                    selected.stop.wait(interval_s)
            except (BrokenPipeError, ConnectionResetError):
                pass  # tab closed

    return Handler


class Server(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True


def serve(hub, host, port, *, interval_s=0.2, others=(), projector=False):
    return Server((host, port), make_handler(hub, interval_s=interval_s, others=others, projector=projector))
