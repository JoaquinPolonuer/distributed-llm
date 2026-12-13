"""The employee's own AI endpoint: http://127.0.0.1:8642/v1 on their Mac.

Any OpenAI-compatible tool (an editor, a script, a chat app) points its
base_url here, with any API key. The agent forwards the request to the
office gateway with the owner's personal key, which the tool never sees,
and streams the answer back unchanged.

Only this Mac can reach it (it listens on 127.0.0.1). A web page in the
owner's browser could still send it a request, so a request that carries an
Origin header (browsers send one on every POST and cross-site fetch), is not
JSON, or names another Host (DNS rebinding) is refused: web pages can neither
spend the owner's quota nor read what this endpoint says.
"""
from __future__ import annotations

import json
import logging
import threading
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

log = logging.getLogger("nodeagent.proxy")
DEFAULT_PORT = 8642
MAX_BODY = 1 << 20
FORWARD_HEADERS = ("Content-Type", "Retry-After", "Cache-Control")


class Credentials:
    """The owner's personal key, kept in the agent's config file (mode 600)."""

    def __init__(self, store):
        self._store = store  # nodeagent.__main__.Config
        self._lock = threading.Lock()

    @property
    def key(self) -> str | None:
        # Read through: the installer's first heartbeat may have stored it.
        return self._store.load().get("personal_key")

    @property
    def node_secret(self) -> str:
        return self._store.node_secret()

    def save(self, key: str) -> None:
        with self._lock:
            self._store.update(personal_key=key)


class Handler(BaseHTTPRequestHandler):
    server_version = "office-ai-agent/1"
    protocol_version = "HTTP/1.1"
    gateway_url = ""  # set by serve()
    credentials: Credentials = None
    timeout = 30  # idle sockets; streaming answers keep writing

    def log_message(self, fmt, *args):  # never log bodies
        log.debug("%s %s", self.address_string(), fmt % args)

    def _error(self, status: int, message: str) -> None:
        body = json.dumps({"error": {"message": message, "type": "office_agent_error"}},
                          ensure_ascii=False).encode()
        self.close_connection = True
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Connection", "close")
        self.end_headers()
        self.wfile.write(body)

    def _from_a_page(self) -> bool:
        """Refuse what a web page could send: an Origin, or a Host that is not us."""
        port = self.server.server_address[1]
        host_ok = self.headers.get("Host") in (f"127.0.0.1:{port}", f"localhost:{port}")
        if self.headers.get("Origin") is not None or not host_ok:
            self._error(403, "Este endpoint es solo para programas de esta Mac, no para páginas web")
            return True
        return False

    def do_GET(self):
        if self._from_a_page():
            return
        if self.path == "/health":
            self._local_health()
        elif self.path == "/v1/models":
            self._forward(None)
        else:
            self._error(404, "Not found")

    def do_POST(self):
        if not self.path.startswith("/v1/"):
            self._error(404, "Not found")
            return
        if self._from_a_page():
            return
        if (self.headers.get("Content-Type") or "").split(";")[0].strip() != "application/json":
            self._error(415, "Content-Type must be application/json")
            return
        try:
            length = int(self.headers.get("Content-Length") or 0)
        except ValueError:
            length = -1
        if not 0 < length <= MAX_BODY:
            self._error(400, "Invalid or too large request body")
            return
        self._forward(self.rfile.read(length))

    def _local_health(self):
        body = json.dumps({"status": "ok", "gateway": self.gateway_url,
                           "has_key": bool(self.credentials.key)}).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _forward(self, body: bytes | None) -> None:
        key = self.credentials.key
        if not key:
            self._error(503, "Esta Mac todavía no recibió su clave personal del gateway. "
                             "Probá en un minuto, o pedile al administrador que la reemita.")
            return
        headers = {"Authorization": f"Bearer {key}"}
        if body is not None:
            headers["Content-Type"] = "application/json"
        if self.headers.get("Idempotency-Key"):
            headers["Idempotency-Key"] = self.headers["Idempotency-Key"]
        request = urllib.request.Request(self.gateway_url + self.path, data=body,
                                         headers=headers, method="POST" if body else "GET")
        try:
            response = urllib.request.urlopen(request, timeout=600)
        except urllib.error.HTTPError as err:
            response = err  # the gateway's own error body, passed through
        except (urllib.error.URLError, OSError) as err:
            self._error(502, f"No se pudo llegar al gateway de la oficina: {err}")
            return
        with response:
            self._relay(response)

    def _relay(self, response) -> None:
        """Copy status, a few headers and the body as it arrives (SSE included)."""
        self.close_connection = True
        self.send_response(response.status if hasattr(response, "status") else response.code)
        for name in FORWARD_HEADERS:
            if response.headers.get(name):
                self.send_header(name, response.headers[name])
        self.send_header("Connection", "close")
        self.end_headers()
        try:
            while True:
                chunk = response.read1(65536) if hasattr(response, "read1") else response.read()
                if not chunk:
                    break
                self.wfile.write(chunk)
                self.wfile.flush()
        except OSError:
            pass  # the local client went away; closing the upstream cancels the answer


def serve(gateway_url: str, credentials: Credentials, *, port: int = DEFAULT_PORT,
          host: str = "127.0.0.1") -> ThreadingHTTPServer:
    """Start the local endpoint in a daemon thread and return its server."""
    handler = type("LocalHandler", (Handler,), {"gateway_url": gateway_url.rstrip("/"),
                                                 "credentials": credentials})
    server = ThreadingHTTPServer((host, port), handler)
    server.daemon_threads = True
    threading.Thread(target=server.serve_forever, name="local-endpoint", daemon=True).start()
    return server
