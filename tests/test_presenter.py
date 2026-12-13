"""Exercise the presenter with synthetic HTTP requests and no network access."""
import io
import json
import tempfile
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from demo_lan.presenter import Handler, Mirror, invitation, presentation_dashboard


class PresentationTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name)
        (self.folder / "display").write_text("synthetic-display-key")
        (self.folder / "join-url").write_text("http://example.test/#lan")
        (self.folder / "qr.png").write_bytes(b"LAN")
        self.mirror = Mirror("192.168.1.2", self.folder)
        self.server = SimpleNamespace(server_port=8790, folder=self.folder, office=8792, mirror=self.mirror)

    def get(self, path, origin=None, host="127.0.0.1:8790"):
        request = f"GET {path} HTTP/1.0\r\nHost: {host}\r\n"
        if origin:
            request += f"Origin: {origin}\r\n"
        sock = Mock()
        sock.makefile.return_value = io.BytesIO((request + "\r\n").encode())
        Handler(sock, ("127.0.0.1", 12000), self.server)
        return b"".join(call.args[0] for call in sock.sendall.call_args_list).partition(b"\r\n\r\n")[::2]

    def test_projection_and_assets(self):
        with presentation_dashboard(self.folder) as port:
            self.assertEqual(port, 8766)
        headers, page = self.get("/oficina")
        self.assertIn(b"200 OK", headers)
        self.assertIn(b"127.0.0.1:8792/?stage=1#clusters", page)
        self.assertLess(page.index(b'id="join-link"'), page.index(b'id="ranking"'))
        for path in ("/style.css", "/logo.svg", "/board.js"):
            self.assertIn(b"200 OK", self.get(path)[0])
        for path in ("/display", "/api/me", "/api/ask", "/../display"):
            self.assertIn(b"404", self.get(path)[0])
        self.assertIn(b"403", self.get("/invitation", host="example.test")[0])

    def test_qr_and_invite_follow_the_same_source(self):
        manifest = self.folder / "public.json"
        manifest.write_text(json.dumps(dict(url="https://example.test/#join", until=time.time()+120)))
        (self.folder / "public-qr.png").write_bytes(b"PUBLIC")
        self.assertEqual(self.get("/qr.png?v=4")[1], b"PUBLIC")
        self.assertEqual(json.loads(self.get("/invitation")[1])["url"], "https://example.test/#join")
        self.assertEqual(self.get("/qr.png?lan=1&v=4")[1], b"LAN")
        manifest.write_text(json.dumps(dict(url="https://example.test/#expired", until=0)))
        self.assertEqual(invitation(self.folder)[0], "http://example.test/#lan")
        self.assertEqual(self.get("/qr.png")[1], b"LAN")

    @patch("demo_lan.presenter.http.client.HTTPConnection")
    def test_snapshot_is_public_and_read_only(self, connect):
        origin = "http://127.0.0.1:8792"
        self.assertIn(b"503", self.get("/results")[0])
        response = connect.return_value.getresponse.return_value
        response.status = 200
        response.read.return_value = b'{"version":1,"ranking":[],"turn":{}}'
        with self.assertRaises(ValueError):
            self.mirror.refresh()
        response.read.return_value = b'{"version":2,"ranking":[]}'
        self.mirror.refresh()
        headers, body = self.get("/results?v=1", origin)
        self.assertIn(b"Access-Control-Allow-Origin: " + origin.encode(), headers)
        self.assertEqual(json.loads(body), {"version": 2, "ranking": []})
        self.assertIn(b"403", self.get("/invitation", origin)[0])
        self.assertIn(b"403", self.get("/results", "https://example.test")[0])
        self.mirror.refresh()
        connect.return_value.request.assert_called_with(
            "GET", "/results?v=2", headers={"Authorization": "Bearer synthetic-display-key"})
        with patch("demo_lan.presenter.time.monotonic", return_value=time.monotonic()+40):
            self.assertIn(b"503", self.get("/results")[0])
