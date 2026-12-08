import hashlib
import tempfile
import unittest
from dataclasses import asdict
from pathlib import Path
from unittest.mock import patch

import numpy as np

from scripts import train_t4_continue as continuation


class T4ContinuationTest(unittest.TestCase):
    def test_resume_allows_append_but_rejects_changed_manifest(self):
        schedule = continuation.schedule_for(continuation.TARGET)
        pins = [{"ref": "part-00/1", "sha256": "a"}, {"ref": "part-01/1", "sha256": "b"}]
        identity = dict(backend="cuda", seed=17, model={}, batch_rows=6, base={},
                        data={"revision": "new", "runs": ["matched-10b"]}, matched_parts=pins)
        meta = dict(identity, step=12, row=72, schedule=asdict(schedule), matched_parts=pins[:1],
                    data=dict(identity["data"], revision="old"))
        continuation.validate_resume(meta, identity, schedule)
        for changed in (dict(identity, matched_parts=[dict(pins[0], sha256="x"), pins[1]]),
                        dict(identity, matched_parts=[dict(pins[0], ref="part-00/2"), pins[1]])):
            with self.assertRaisesRegex(ValueError, "pinned corpus prefix"):
                continuation.validate_resume(meta, changed, schedule)
        with self.assertRaisesRegex(ValueError, "pinned corpus prefix"):
            continuation.validate_resume(meta, dict(identity, matched_parts=pins[1:]), schedule)

    def test_schedule_builds_linear_tail_to_aligned_budget(self):
        schedule = continuation.schedule_for(continuation.TARGET)
        steps = continuation.TARGET // (continuation.BATCH * continuation.LENGTH)
        self.assertEqual(schedule.decay_start + schedule.decay_steps, steps)
        self.assertAlmostEqual(schedule.decay_steps / steps, 0.15, places=5)
        self.assertEqual(schedule.lr(schedule.warmup - 1), schedule.peak)
        self.assertEqual(schedule.lr(schedule.decay_start - 1), schedule.peak)
        self.assertAlmostEqual(schedule.lr(schedule.decay_start + schedule.decay_steps // 4 - 1),
                               schedule.peak * (1 - (schedule.decay_steps // 4) / schedule.decay_steps))
        self.assertEqual(schedule.lr(steps - 1), 0)

    def test_fetches_and_checks_one_shard_before_releasing_disk(self):
        data = np.zeros((1, continuation.LENGTH), dtype="<u2").tobytes()
        entry = {"file": "shard-00000.bin", "sequences": 1, "tokens": continuation.LENGTH,
                 "bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()}
        with tempfile.TemporaryDirectory() as root:
            folder = Path(root)
            part = continuation.KagglePart("owner/kernel/1", folder / "matched-part-00/manifest.json",
                                           {"shards": [entry]})

            def fetch(args, *, check):
                self.assertTrue(check)
                self.assertIn("owner/kernel/1", args)
                self.assertEqual(args[args.index("--file-pattern") + 1], r"^matched\-part\-00/shard\-00000\.bin$")
                target = Path(args[args.index("-p") + 1]) / "matched-part-00" / entry["file"]
                target.parent.mkdir()
                target.write_bytes(data)

            with patch.object(continuation.subprocess, "run", side_effect=fetch):
                self.assertEqual(part.load_shard(0, folder).shape, (1, continuation.LENGTH))
                self.assertEqual(list(folder.iterdir()), [])
                entry["sha256"] = "0" * 64
                with self.assertRaisesRegex(ValueError, "checksum"):
                    part.load_shard(0, folder)
