"""Exercise the production observer without MLX, a gateway or a real model."""
import unittest
from unittest.mock import Mock, patch

from elastic.prefill import run_prefill
from elastic.prefix import public_chat_prefix
from elastic.telemetry import Telemetry


class FakeTarget:
    def forward(self, ids, pos, *, events=None):
        self.args = ids, pos, events
        if events is not None:
            events.extend([[0, "target", 4, 5], [1, "io", 5, 5.2], [1, "target", 5.2, 6]])
        return [42]


class PrefillTest(unittest.TestCase):
    def test_uses_only_the_public_tokens_before_message_content(self):
        def encode(messages):
            return [1, 2, 3, *map(ord, messages[0]["content"]), 9]

        self.assertEqual(public_chat_prefix(encode), (1, 2, 3))
        self.assertEqual(public_chat_prefix(lambda messages: [1, 2, 3]), ())
        self.assertEqual(public_chat_prefix(lambda messages: encode(messages)[3:]), ())

    @patch("elastic.prefill.perf_counter", side_effect=[4, 6])
    def test_prefill_reaches_the_existing_telemetry_schema(self, timer):
        target = FakeTarget()
        target.reused_prefix_tokens = 2
        with patch("pathlib.Path.open"), patch.object(Telemetry, "emit") as emit:
            tel = Telemetry("unused", lambda _: "", ("head", "remote"),
                            clock=lambda: 100, perf=lambda: 4)
            tel.request_start(prompt_tokens=3)
            result = run_prefill(target, [11, 12, 13], trace=True, on_step=tel.on_step)
            call = emit.call_args
        self.assertEqual(result, (42, 4, 6))
        self.assertEqual(target.args[:2], ([11, 12, 13], 0))
        self.assertEqual(call.args, ("step",))
        self.assertEqual(call.kwargs["phase"], "prefill")
        self.assertEqual(call.kwargs["verify_s"], 2)
        self.assertEqual(call.kwargs["reused_prefix_tokens"], 2)
        self.assertEqual(call.kwargs["prefill_tokens"], 1)
        self.assertEqual(call.kwargs["committed"], [""])
        self.assertEqual(call.kwargs["activity"], [
            dict(node="head", kind="target", start=100, end=101),
            dict(node="remote", kind="io", start=101, end=101.2),
            dict(node="remote", kind="target", start=101.2, end=102),
        ])

    def test_no_extra_trace_in_benchmarks_or_without_observer(self):
        for trace, observer in [(False, Mock()), (True, None), (False, None)]:
            target = FakeTarget()
            token, start, end = run_prefill(target, [11], trace=trace, on_step=observer)
            self.assertEqual(token, 42)
            self.assertIsNone(target.args[2])
            if observer:
                observer.assert_called_once_with(dict(phase="prefill", verify_s=end-start,
                                                       reused_prefix_tokens=0, prefill_tokens=1),
                                                 [], [42], [])


if __name__ == "__main__":
    unittest.main()
