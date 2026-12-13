"""HTTP front of the gateway. Stdlib only.

Routes:

    GET  /health                      liveness, no auth
    GET  /install.sh, /agent.tar.gz   the node agent installer and code, no auth
                                      (no secrets: the join token is passed by hand)
    GET  /v1/models                   team or personal key
    POST /v1/chat/completions         team or personal key; "stream": true for SSE;
                                      optional Idempotency-Key header
    POST /v1/agent/heartbeat          join token (node agents); a new Mac's answer
                                      carries its owner's personal key, once
    GET  /admin                       the admin panel (static page; it asks for the key)
    GET  /api/admin/state             admin key
    GET  /api/admin/people            admin key: people, key status, today's tokens
    GET  /api/admin/usage?days=N      admin key: tokens per person and team
    GET  /api/admin/nodes             admin key: every Mac, owner, state, contribution
    GET  /api/admin/activity          admin key: recent answers, plan, failovers, audit
    POST /api/admin/nodes/<id>/revive admin key, audited
    POST /api/admin/people/<id>/revoke   admin key, audited
    POST /api/admin/people/<id>/reissue  admin key, audited: the Mac's agent gets a new key
    POST /api/admin/people/<id>/approve  admin key, audited: approve a new Mac's owner, or
                                      reactivate a revoked person (their Mac gets a key)
    POST /api/admin/simulate          admin key, only with --simulate:
                                      {"unplug": "<node>"} or {"plug": "<node>"}

While a failover is in progress a streaming client receives SSE comment
lines (": recovering"), which OpenAI clients ignore, so their read timeouts
don't fire. A client that sends an Idempotency-Key and disconnects does not
cancel its answer: retrying with the same key re-attaches and receives the
whole answer.
"""
from __future__ import annotations

import io
import json
import logging
import queue
import re
import select
import socket
import tarfile
from pathlib import Path
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlsplit

from . import openai_api as api
from .auth import AuthError, Forbidden, NotFound, QuotaExceeded
from .scheduler import QueueFull
from .sessions import Status

log = logging.getLogger(__name__)
MAX_BODY = 1 << 20
KEEPALIVE_S = 5.0
REVIVE = re.compile(r"^/api/admin/nodes/([\w.-]{1,64})/revive$")
PERSON_ACTION = re.compile(r"^/api/admin/people/([a-z0-9-]{1,40})/(revoke|reissue|approve)$")
ROOT = Path(__file__).resolve().parents[1]
PANEL = Path(__file__).resolve().parent / "static" / "admin"
PANEL_FILES = {"/admin": ("index.html", "text/html; charset=utf-8"),
               "/admin/": ("index.html", "text/html; charset=utf-8"),
               "/admin/app.js": ("app.js", "text/javascript; charset=utf-8"),
               "/admin/style.css": ("style.css", "text/css; charset=utf-8")}
# The panel loads only its own files and talks only to this gateway.
PANEL_HEADERS = {"Content-Security-Policy":
                 "default-src 'self'; img-src 'self' data:; frame-ancestors 'none'",
                 "X-Content-Type-Options": "nosniff", "Referrer-Policy": "no-referrer",
                 "Cache-Control": "no-store"}
HOST_HEADER = re.compile(r"^[\w.-]+(:\d{1,5})?$")


class Handler(BaseHTTPRequestHandler):
    server_version = "office-gateway/1"
    protocol_version = "HTTP/1.1"
    gateway = None  # set by make_server
    simulator = None

    def log_message(self, fmt, *args):  # route through logging, never print request bodies
        log.info("%s %s", self.address_string(), fmt % args)

    # -- plumbing ------------------------------------------------------------

    def _json(self, status: int, payload: dict, headers: dict | None = None) -> None:
        body = json.dumps(payload, ensure_ascii=False).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        for key, value in (headers or {}).items():
            self.send_header(key, value)
        self.end_headers()
        self.wfile.write(body)

    def _fail(self, status: int, message: str, kind: str, *, param=None, headers=None):
        # The request body may be unread: close, so it is never parsed as the next request.
        self.close_connection = True
        self._json(status, api.error(message, kind, param=param),
                   {**(headers or {}), "Connection": "close"})

    def _body(self) -> object:
        try:
            length = int(self.headers.get("Content-Length") or 0)
        except ValueError:
            raise api.BadRequest("Invalid Content-Length") from None
        if length < 0 or length > MAX_BODY:
            raise api.BadRequest("Invalid or too large request body")
        raw = self.rfile.read(length) if length else b""
        try:
            return json.loads(raw or b"{}")
        except json.JSONDecodeError as exc:
            raise api.BadRequest(f"Invalid JSON: {exc.msg}") from None

    def _guard(self, action) -> None:
        """Run `action`, mapping domain errors to OpenAI-style HTTP errors."""
        try:
            action()
        except AuthError as exc:
            self._fail(401, str(exc), "invalid_request_error",
                       headers={"WWW-Authenticate": "Bearer"})
        except Forbidden as exc:
            self._fail(403, str(exc), "permission_error")
        except QuotaExceeded as exc:
            self._fail(429, str(exc), "rate_limit_error",
                       headers={"Retry-After": str(exc.retry_after)})
        except QueueFull as exc:
            self._fail(503, str(exc), "server_error", headers={"Retry-After": "5"})
        except NotFound:
            self._fail(404, "Not found", "invalid_request_error")
        except api.BadRequest as exc:
            self._fail(400, str(exc), "invalid_request_error", param=exc.param)
        except ValueError as exc:
            self._fail(400, str(exc), "invalid_request_error")
        except (BrokenPipeError, ConnectionResetError):
            pass
        except Exception:  # noqa: BLE001
            log.exception("unhandled error on %s", self.path)
            self._fail(500, "Internal error", "server_error")

    # -- routes ----------------------------------------------------------------

    def do_GET(self):
        auth = self.headers.get("Authorization")
        url = urlsplit(self.path)
        if url.path in PANEL_FILES:
            name, content_type = PANEL_FILES[url.path]
            self._bytes((PANEL / name).read_bytes(), content_type, PANEL_HEADERS)
        elif url.path.startswith("/api/admin/") and url.path != "/api/admin/state":
            self._guard(lambda: self._admin_get(auth, url))
        elif url.path == "/api/admin/state":
            def state():
                self.gateway.check_admin(auth)
                self._json(200, self.gateway.state(), {"Cache-Control": "no-store"})
            self._guard(state)
        elif self.path == "/health":
            plan = self.gateway.runner.plan
            self._json(200, {"status": "ok", "model": plan.model if plan else None})
        elif self.path == "/install.sh":
            self._install_script()
        elif self.path == "/agent.tar.gz":
            self._agent_archive()
        elif self.path == "/v1/models":
            self._guard(lambda: self._json(200, api.models(
                self.gateway.models(self.gateway.caller(auth).team))))
        else:
            self._fail(404, "Not found", "invalid_request_error")

    def do_POST(self):
        auth = self.headers.get("Authorization")
        if self.path == "/v1/chat/completions":
            self._guard(lambda: self._chat(auth))
        elif self.path == "/v1/agent/heartbeat":
            def beat():
                self.gateway.check_agent(auth)
                self._json(200, self.gateway.heartbeat(self._body()))
            self._guard(beat)
        elif match := REVIVE.match(self.path):
            def revive():
                self.gateway.check_admin(auth)
                self.gateway.revive(match[1])
                self._json(200, {"revived": match[1]})
            self._guard(revive)
        elif match := PERSON_ACTION.match(self.path):
            def act():
                self.gateway.check_admin(auth)
                action = {"revoke": self.gateway.revoke, "reissue": self.gateway.reissue,
                          "approve": self.gateway.approve}[match[2]]
                self._json(200, {"person": action(match[1]).to_dict()})
            self._guard(act)
        elif self.path == "/api/admin/simulate" and self.simulator is not None:
            self._guard(lambda: self._simulate(auth))
        else:
            self._fail(404, "Not found", "invalid_request_error")

    def _install_script(self):
        host = self.headers.get("Host", "")
        if not HOST_HEADER.match(host):
            self._fail(400, "Bad Host header", "invalid_request_error")
            return
        script = (ROOT / "scripts" / "install-agent.sh").read_text()
        script = script.replace('GATEWAY="${OFFICE_AI_GATEWAY:-}"',
                                f'GATEWAY="${{OFFICE_AI_GATEWAY:-http://{host}}}"', 1)
        self._bytes(script.encode(), "text/x-shellscript")

    def _agent_archive(self):
        buffer = io.BytesIO()
        with tarfile.open(fileobj=buffer, mode="w:gz") as tar:
            for path in sorted((ROOT / "nodeagent").glob("*.py")):
                tar.add(path, arcname=f"nodeagent/{path.name}")
        self._bytes(buffer.getvalue(), "application/gzip")

    def _bytes(self, body: bytes, content_type: str, headers: dict | None = None) -> None:
        self.send_response(200)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        for key, value in (headers or {}).items():
            self.send_header(key, value)
        self.end_headers()
        self.wfile.write(body)

    def _admin_get(self, auth, url) -> None:
        self.gateway.check_admin(auth)
        gateway = self.gateway
        if url.path == "/api/admin/people":
            payload = gateway.admin_people()
        elif url.path == "/api/admin/usage":
            raw = parse_qs(url.query).get("days", ["1"])[0]
            if not raw.isdigit():
                raise api.BadRequest("days must be a whole number", "days")
            payload = gateway.admin_usage(int(raw))
        elif url.path == "/api/admin/nodes":
            payload = gateway.admin_nodes()
        elif url.path == "/api/admin/activity":
            payload = gateway.admin_activity()
        else:
            raise NotFound(url.path)
        self._json(200, payload, {"Cache-Control": "no-store"})

    def _simulate(self, auth):
        self.gateway.check_admin(auth)
        body = self._body()
        if not isinstance(body, dict) or not ({"unplug", "plug"} & body.keys()):
            raise api.BadRequest('Send {"unplug": node} or {"plug": node}')
        if "unplug" in body:
            self.simulator.unplug(str(body["unplug"]))
            self.gateway.simulated("unplug", str(body["unplug"]))
        if "plug" in body:
            node = str(body["plug"])
            self.simulator.plug(node)
            self.gateway.membership.revive(node)
            self.gateway.simulated("plug", node)
        self._json(200, {"unplugged": sorted(self.simulator.unplugged)})

    def _chat(self, auth):
        caller = self.gateway.caller(auth)
        settings = self.gateway.settings
        request = api.parse_chat(self._body(), default_max_tokens=settings.default_max_tokens,
                                 max_tokens_limit=settings.max_tokens_limit)
        key = self.headers.get("Idempotency-Key")
        if key is not None and not 0 < len(key) <= 128:
            raise api.BadRequest("Idempotency-Key must be 1 to 128 characters")
        session = self.gateway.submit(caller, request, key)
        if request.stream:
            updates = session.attach()
            try:
                self._stream(session, updates, cancel_on_disconnect=key is None)
            finally:
                session.detach(updates)
        else:
            self._wait(session, cancel_on_disconnect=key is None)

    def _client_gone(self) -> bool:
        """True if the client closed its side (readable socket with nothing to read)."""
        try:
            readable, _, _ = select.select([self.connection], [], [], 0)
            return bool(readable) and self.connection.recv(1, socket.MSG_PEEK) == b""
        except OSError:
            return True

    def _wait(self, session, *, cancel_on_disconnect):
        while not session.finished.wait(1.0):
            if cancel_on_disconnect and self._client_gone():
                # Free the pipeline for the next team; nobody is waiting for this answer.
                session.cancelled.set()
                return
        if session.status is Status.DONE:
            self._json(200, api.completion(session))
        elif session.status is Status.CANCELLED:
            self._fail(499, "Request cancelled", "server_error")
        else:
            self._fail(503, f"The office pool could not answer: {session.error}",
                       "server_error", headers={"Retry-After": "10"})

    def _stream(self, session, updates, *, cancel_on_disconnect):
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Connection", "close")
        self.end_headers()
        self.close_connection = True
        try:
            self._event(api.chunk(session, role="assistant"))
            while True:
                try:
                    update = updates.get(timeout=KEEPALIVE_S)
                except queue.Empty:
                    self._comment("keepalive")
                    continue
                if update.kind == "text":
                    self._event(api.chunk(session, content=update.text))
                elif update.kind == "status" and update.text == Status.RECOVERING.value:
                    self._comment("recovering")
                elif update.kind == "done":
                    final = api.chunk(session, finish_reason=update.detail.get("finish_reason"))
                    final["usage"] = api.usage(session)
                    final["office"] = api.extras(session)
                    self._event(final)
                    break
                elif update.kind == "error":
                    self._event(api.error(f"The office pool could not answer: {update.text}",
                                          "server_error"))
                    break
            self.wfile.write(b"data: [DONE]\n\n")
            self.wfile.flush()
        except OSError:  # broken pipe, reset, abort or timeout: the client is gone
            if cancel_on_disconnect:
                session.cancelled.set()

    def _event(self, payload: dict) -> None:
        self.wfile.write(b"data: " + json.dumps(payload, ensure_ascii=False).encode() + b"\n\n")
        self.wfile.flush()

    def _comment(self, text: str) -> None:
        self.wfile.write(f": {text}\n\n".encode())
        self.wfile.flush()


def make_server(gateway, host: str, port: int, *, simulator=None) -> ThreadingHTTPServer:
    # Socket timeout: a client that sends nothing frees its thread. Streams
    # write a keepalive every KEEPALIVE_S, well under it.
    handler = type("GatewayHandler", (Handler,), {"gateway": gateway, "simulator": simulator,
                                                  "timeout": 30})
    server = ThreadingHTTPServer((host, port), handler)
    server.daemon_threads = True
    return server
