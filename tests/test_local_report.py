import unittest

from elastic.local_report import summarize


class ReportTests(unittest.TestCase):
    def setUp(self):
        self.rows = [
            dict(phase="setup", methods=["solo", "mixed"], messages={"dev_1":"x", "query":"y"},
                 repeats=1),
            dict(phase="selection", policy={}),
        ]
        for method, cost in (("solo", .5), ("mixed", .3)):
            self.rows.append(dict(phase="test", prompt="query", method=method, trial=0,
                                  ids=[11, 12, 13], match=True, elapsed=cost, first=.1,
                                  decode=cost-.1, accepted=0, proposed=0, hits=0, branches=0,
                                  fallback=0, steps=2))

    def test_metrics(self):
        *_, results = summarize(self.rows)
        self.assertEqual(results["solo"]["wins"], 1)
        self.assertEqual(results["solo"]["speed"], 5)
        self.assertAlmostEqual(results["mixed"]["avg"], 300)

    def test_reject_incomplete_duplicate_or_changed(self):
        for broken in (self.rows[:-1], self.rows + self.rows[-1:],
                       [*self.rows[:-1], dict(self.rows[-1], ids=[11, 12, 14])]):
            with self.assertRaises(ValueError):
                summarize(broken)
