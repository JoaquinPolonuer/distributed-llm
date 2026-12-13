"""Session accounting and the public cluster directory. No running server required."""
import json
import unittest
from types import SimpleNamespace

from dashboard.receipt import ApiPrice, ReceiptBook
from dashboard.server import Hub, make_handler
from dashboard.state import Dashboard


class DashboardSummaryTests(unittest.TestCase):
    def setUp(self):
        price = ApiPrice("Test", input_per_m=1, output_per_m=2, same_model=True)
        book = ReceiptBook(prices=[price], keep=2)
        self.hub = Hub(Dashboard(receipts=book), "live", name="North", clock=lambda: 100)
        self.send("node", 0, node="a", status="up", role="target", layers=[0, 80])

    def send(self, kind, t, **fields):
        self.hub.ingest(json.dumps(dict(v=1, type=kind, t=t, **fields)))

    def answer(self, number, *, model="qwen72", tokens=3, **extra):
        self.send("request_start", 2 * number, request=number, model=model, **extra)
        self.send("request_end", 2 * number + 1, request=number, tokens=tokens)

    def test_totals_outlive_receipts_and_reset_at_session_boundary(self):
        for i in range(1, 4):
            self.answer(i, prompt_tokens=2)
        self.assertEqual([r["id"] for r in self.hub.receipts()], [2, 3])
        summary = self.hub.summary()
        self.assertEqual((summary["answers"], summary["tokens"]), (3, 9))
        costs = summary["costs"]
        self.assertEqual((costs["answers"], costs["tokens"]), (3, 15))
        self.assertAlmostEqual(costs["api"], 24 / 1e6)
        self.assertGreater(costs["electricity"], 0)
        self.assertEqual(costs, self.hub.snapshot()["costs"])
        self.send("session", 10)
        reset = self.hub.summary()
        self.assertEqual((reset["answers"], reset["tokens"]), (0, 0))
        for field in ("api", "electricity", "answers", "tokens", "excluded", "estimated"):
            self.assertEqual(reset["costs"][field], 0)
        self.assertEqual(self.hub.receipts(), [])

    def test_unpriced_and_aborted_requests_do_not_distort_either_side_of_savings(self):
        self.answer(1, prompt_tokens=2)
        before = self.hub.summary()["costs"]
        self.answer(2, model="other", prompt_tokens=2)
        self.answer(3)
        self.answer(4, prompt_tokens=2, tokens=0)
        summary = self.hub.summary()
        self.assertEqual((summary["answers"], summary["tokens"]), (4, 9))
        self.assertEqual(summary["costs"], dict(before, excluded=3))

    def test_cluster_directory_excludes_chat_text_and_drops_reassigned_layers(self):
        self.send("request_start", 1, request=1, prompt="private-question", team="private-team")
        self.send("step", 2, request=1, draft=[], accepted=0, committed=["private-reply"])
        self.assertEqual(self.hub.snapshot()["request"]["tokens"], 1)
        other = Hub(Dashboard(), "live", name="South")
        handler = make_handler(self.hub, others=[other])
        # Exercise the HTTP route without creating a socket.
        request = SimpleNamespace(path="/api/clusters", _json=lambda data, **kw: data)
        rows = handler.do_GET(request)
        self.assertEqual([r["name"] for r in rows], ["North", "South"])
        self.assertNotIn("private-", json.dumps(rows))
        self.assertTrue(rows[0]["active"])
        self.assertFalse(rows[1]["active"])
        self.send("node", 3, node="a", status="up", role="standby")
        self.assertEqual(self.hub.summary()["stages"], [])
        self.assertFalse(self.hub.summary()["active"])
