import argparse
import io
import json
import unittest
from contextlib import redirect_stdout
from unittest.mock import patch

from parth.train.throughput import Decoder, report, timed_steps


class ThroughputTest(unittest.TestCase):
    def test_report_counts_all_device_tokens(self):
        args = argparse.Namespace(backend="cuda", batch_per_device=1, warmup=5, output=None)
        model = Decoder()
        self.assertEqual(model.parameters, 138_437_376)
        output = io.StringIO()
        with redirect_stdout(output):
            report(args, model, ["Tesla T4"] * 2, "float16", 2, 5, 10.0)
        metrics = json.loads(output.getvalue())
        self.assertEqual(metrics["tokens_per_second"], 10_240)
        self.assertEqual(metrics["tokens_per_20h"], 737_280_000)
        self.assertAlmostEqual(metrics["mfu"], 10_240 * 981_619_200 / 130e12)

    def test_warmup_is_not_counted(self):
        args = argparse.Namespace(warmup=2, seconds=1)
        calls = iter(range(10))
        with patch("parth.train.throughput.time.perf_counter", side_effect=[10, 10.5, 11.5]):
            self.assertEqual(timed_steps(args, lambda: next(calls)), (1.5, 8, 9))
