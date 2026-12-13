"""Read-only projection of an existing demo room at http://127.0.0.1:8790/oficina."""
import argparse
import http.client
import ipaddress
import json
import threading
import time
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs

STATIC = Path(__file__).parent / "static"
ASSETS = {"/board.js": "text/javascript", "/style.css": "text/css", "/logo.svg": "image/svg+xml"}
PORT = 8790


class Mirror:
    """One authenticated long poll for all local views. Never forward the key."""

    def __init__(self, ip, folder):
        self.ip = ip
        self.key = (folder / "display").read_text().strip()
        if not self.key:
            raise ValueError("Empty display key")
        self.last = None

    def refresh(self):
        version = self.last[1]["version"] if self.last else -1
        conn = http.client.HTTPConnection(self.ip, PORT, timeout=28)
        try:
            conn.request("GET", f"/results?v={version}", headers={"Authorization": "Bearer " + self.key})
            response = conn.getresponse()
            if response.status != 200:
                raise ValueError("Scoreboard unavailable")
            data = json.loads(response.read(262144))
            if (not isinstance(data, dict) or "me" in data or "turn" in data
                    or not isinstance(data.get("ranking"), list) or type(data.get("version")) is not int):
                raise ValueError("Not a presentation snapshot")
            self.last = time.monotonic(), data
        finally:
            conn.close()

    def work(self):
        while True:
            try:
                self.refresh()
                time.sleep(.4)
            except (OSError, http.client.HTTPException, ValueError):
                time.sleep(2)

    def snapshot(self):
        last = self.last
        if last and time.monotonic() - last[0] <= 35:
            return last[1]
        raise OSError("Waiting for the room")


@contextmanager
def presentation_dashboard(folder):
    config = folder / "stage-events"
    if not config.is_file():
        yield 8766  # Existing viewer on the presentation Mac.
        return
    from dashboard.server import Hub, serve
    from dashboard.sources import follow
    from dashboard.state import Dashboard

    events = Path(config.read_text().strip()).expanduser()
    hub = Hub(Dashboard(baseline_tps=2.97), "live")
    with serve(hub, "127.0.0.1", 8792) as dashboard:
        hub.start(follow(events, hub.stop))
        threading.Thread(target=dashboard.serve_forever, daemon=True).start()
        try:
            yield dashboard.server_port
        finally:
            hub.stop.set()
            dashboard.shutdown()


def invitation(folder, lan=False):
    if not lan:
        try:
            info = json.loads((folder / "public.json").read_text())
            if info["until"] > time.time() and info["url"].startswith("https://"):
                return info["url"], folder / "public-qr.png"
        except (FileNotFoundError, KeyError, ValueError, TypeError, AttributeError):
            pass
    url = (folder / "join-url").read_text().strip()
    if not url.startswith("http://"):
        raise ValueError("Invalid LAN invitation")
    return url, folder / "qr.png"


class Presenter(ThreadingHTTPServer):
    def __init__(self, folder, mirror, office, *, port=PORT):
        self.folder, self.mirror, self.office = folder, mirror, office
        super().__init__(("127.0.0.1", port), Handler)


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def do_GET(self):
        path, _, query = self.path.partition("?")
        host, origin = self.headers.get("Host"), self.headers.get("Origin")
        local = ("127.0.0.1", "localhost")
        dashboard = path == "/results" and origin in {
            f"http://{name}:{self.server.office}" for name in local
        }
        if host not in {f"{name}:{self.server.server_port}" for name in local} or (
                origin and origin != f"http://{host}" and not dashboard):
            return self.send_error(403)
        try:
            data, content = self.resource(path, query)
        except (OSError, ValueError):
            return self.send_error(503)
        if data is None:
            return self.send_error(404)
        self.send_response(200)
        self.send_header("Content-Type", content)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Referrer-Policy", "no-referrer")
        self.send_header("Content-Security-Policy",
                         "default-src 'self'; base-uri 'none'; object-src 'none'; "
                         "form-action 'none'; frame-ancestors 'none'; "
                         f"frame-src http://127.0.0.1:{self.server.office}")
        if dashboard:
            self.send_header("Access-Control-Allow-Origin", origin)
            self.send_header("Vary", "Origin")
        self.end_headers()
        self.wfile.write(data)

    def resource(self, path, query):
        if path in ("/", "/oficina"):
            html = (STATIC / "stage.html").read_text().replace("{{OFFICE}}", str(self.server.office))
            return html.encode(), "text/html; charset=utf-8"
        if path in ASSETS:
            return (STATIC / path[1:]).read_bytes(), ASSETS[path]
        if path == "/results":
            return json.dumps(self.server.mirror.snapshot()).encode(), "application/json"
        if path in ("/invitation", "/qr.png"):
            link, qr = invitation(self.server.folder, "lan" in parse_qs(query))
            if path == "/qr.png":
                return qr.read_bytes(), "image/png"
            return json.dumps(dict(url=link, mirror=True)).encode(), "application/json"
        return None, None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ip", type=ipaddress.IPv4Address, required=True, help="Coordinator LAN IP")
    parser.add_argument("--folder", type=Path, default=Path(".cluster/demo-lan"))
    args = parser.parse_args()
    if not args.ip.is_private or args.ip.is_loopback or args.ip.is_unspecified:
        parser.error("Use the private IPv4 address of the room coordinator")
    mirror = Mirror(str(args.ip), args.folder)
    with presentation_dashboard(args.folder) as office, Presenter(args.folder, mirror, office) as screen:
        threading.Thread(target=mirror.work, daemon=True).start()
        print(f"http://127.0.0.1:{screen.server_port}/oficina", flush=True)
        try:
            screen.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
