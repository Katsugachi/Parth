import json
import sys
import tempfile
import unittest
from contextlib import redirect_stderr
from io import StringIO
from pathlib import Path
from unittest.mock import patch

from parth.data.matched import LENGTH, OBJECTIVE, PARTS, RUN, TOKENIZER_SHA, TOKENS, piece, verify_manifests
from parth.train.data import resolve_matched_kernels
from scripts import launch_kaggle_matched, push_kaggle_matched_data


class MatchedKaggleTest(unittest.TestCase):
    def test_continue_arm_without_its_journal_stops_before_kaggle(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "b").mkdir()
            (root / "b" / "chain.json").write_text("{}")
            argv = ["launch", "--workspace", directory, "--arm", "a", "--continue-arm",
                    *(f"{kernel}/1" for kernel in push_kaggle_matched_data.BUILD_KERNELS)]
            stderr = StringIO()
            with (patch.object(sys, "argv", argv), redirect_stderr(stderr),
                  patch.object(launch_kaggle_matched.subprocess, "run") as run):
                with self.assertRaises(SystemExit) as error:
                    launch_kaggle_matched.main()
            self.assertEqual(error.exception.code, 2)
            self.assertIn(f"--continue-arm requires the existing arm journal: {root / 'a' / 'chain.json'}",
                          stderr.getvalue())
            run.assert_not_called()

    def test_cpu_submission_has_no_accelerator_and_checks_status_once(self):
        def command(args, **kwargs):
            if args[2] == "push":
                directory = Path(args[args.index("--path") + 1])
                metadata = json.loads((directory / "kernel-metadata.json").read_text())
                self.assertFalse(metadata["enable_tpu"])
                self.assertFalse(metadata["enable_gpu"])
                self.assertTrue(metadata["is_private"])
                self.assertTrue(metadata["enable_internet"])
                self.assertEqual(args[-2:], ["--timeout", "43200"])
                compile((directory / metadata["code_file"]).read_text(), "<kaggle>", "exec")
                return "Kernel version 4 successfully pushed"
            self.assertEqual(args, ["kaggle", "kernels", "status", "katsugachi/parth-matched-build-00/4"])
            return "KernelWorkerStatus.QUEUED"

        with patch.object(push_kaggle_matched_data.subprocess, "check_output", side_effect=command) as call:
            self.assertEqual(push_kaggle_matched_data.push(0, "a" * 40), "katsugachi/parth-matched-build-00/4")
            self.assertEqual(call.call_count, 2)

    def test_mounts_parts_in_logical_order_and_pins_manifest_contents(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for index in reversed(range(PARTS)):
                path = root / str(PARTS - index) / f"matched-part-{index:02d}"
                path.mkdir(parents=True)
                desc = piece(index, "a" * 40)
                tokens = desc["end"] - desc["start"]
                (path / "tokenizer.json").touch()
                with (path / "shard-00000.bin").open("wb") as stream:
                    stream.truncate(tokens * 2)
                (path / "manifest.json").write_text(json.dumps({
                    "format": "parth-uint16-v1", "dtype": "<u2", "sequence_length": LENGTH,
                    "total_tokens": tokens, "distillation": OBJECTIVE, "matched_part": desc,
                    "tokenizer": {"file": "tokenizer.json", "sha256": TOKENIZER_SHA, "vocab_size": 32768},
                    "sources": [{"tokens": end - start} for start, end in desc["source_offsets"]],
                    "decontamination": {},
                    "shards": [{"file": "shard-00000.bin", "tokens": tokens, "bytes": tokens * 2,
                                "sequences": tokens // LENGTH, "sha256": "b" * 64}],
                }))
            with patch("parth.train.data.sha256_file", return_value=TOKENIZER_SHA):
                (run,), revision, _ = resolve_matched_kernels(root)
                self.assertEqual(run.manifest["total_tokens"], TOKENS)
                self.assertEqual([p.parent.name for p in run.paths.values()],
                                 [f"matched-part-{index:02d}" for index in range(PARTS)])
                path = run.paths[0].with_name("manifest.json")
                second = run.paths[1].with_name("manifest.json")
                prefix, _ = verify_manifests([second, path], allow_prefix=True)
                self.assertEqual([p for p, _ in prefix], [path, second])
                with self.assertRaisesRegex(ValueError, "contiguous prefix"):
                    verify_manifests([second], allow_prefix=True)
                meta = json.loads(path.read_text())
                meta["shards"][0]["sha256"] = "c" * 64
                path.write_text(json.dumps(meta))
                self.assertNotEqual(resolve_matched_kernels(root)[1][RUN], revision[RUN])
                meta["matched_part"]["source_offsets"][0][1] -= 1
                path.write_text(json.dumps(meta))
                with self.assertRaisesRegex(ValueError, "invalid matched part"):
                    resolve_matched_kernels(root)
