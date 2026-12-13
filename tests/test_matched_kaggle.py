import json
import sys
import tempfile
import unittest
from contextlib import redirect_stderr
from io import StringIO
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from parth.data.matched import LENGTH, OBJECTIVE, PARTS, RUN, TOKENIZER_SHA, TOKENS, piece, verify_manifests
from parth.data.shards import sha256_file
from parth.train.data import resolve_matched_kernels
from parth.train.local_checkpoint import LocalCheckpoints
from parth.train.pretrain import prepare
from parth.train.throughput import Decoder
from scripts import chain_kaggle_pretrain, launch_kaggle_matched, push_kaggle_matched_data
from scripts.chain_kaggle_pretrain import distillation_budget, push_next


class MatchedKaggleTest(unittest.TestCase):
    def test_chain_submits_and_resumes_the_dedicated_matched_continuation(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            refs = [f"{kernel}/1" for kernel in push_kaggle_matched_data.BUILD_KERNELS[:6]]
            self.write_parts(root, range(6))
            args = SimpleNamespace(
                part_manifests=root, data_kernel=refs, tokens=TOKENS, backend="tpu", run=[RUN],
                checkpoint_run="parth-tpu-continue", resume_dataset="owner/parth-t4-continue-seed",
                session_seconds=31200, checkpoint_seconds=840, batch_per_device=1, log_every=100,
                timeout=32400, dataset_source=[],
            )
            tokens, revision = distillation_budget(args, None, LENGTH)
            self.assertEqual(tokens, piece(5, "a" * 40)["end"] - LENGTH)
            previous = 97968

            def submit(command, *, text):
                folder = Path(command[command.index("--path") + 1])
                meta = json.loads((folder / "kernel-metadata.json").read_text())
                code = (folder / "train_kernel.py").read_text()
                self.assertEqual(meta["id"], "katsugachi/parth-tpu-continue")
                self.assertTrue(meta["enable_tpu"])
                self.assertTrue(meta["is_private"])
                self.assertFalse(meta["enable_internet"])
                self.assertIn(repr(revision), code)
                self.assertIn("'--matched-kernel-parts'", code)
                if meta["dataset_sources"]:
                    self.assertEqual(meta["dataset_sources"], [args.resume_dataset])
                    self.assertEqual(meta["kernel_sources"], refs)
                    self.assertIn("'--kaggle-checkpoint-input', 'parth-t4-continue-seed'", code)
                else:
                    self.assertEqual(meta["kernel_sources"], [*refs, meta["id"]])
                    self.assertNotIn("--kaggle-checkpoint-input", code)
                return "Kernel version 1 successfully pushed"

            with patch("scripts.push_kaggle_pretrain.subprocess.check_output", side_effect=submit) as push:
                push_next(args, 305175, previous, "initial", args.resume_dataset, data_revision=revision)
                push_next(args, 305175, previous + 100, "resume", data_revision=revision)
                self.assertEqual(push.call_count, 2)

            state = root / "state.npz"
            state.write_bytes(b"seed")
            seed_dir = root / "inputs/parth-t4-continue-seed"
            LocalCheckpoints(seed_dir).save(args.checkpoint_run, dict(backend="tpu", step=previous, row=783748,
                                                                       loss=2.54), state)
            mounted = LocalCheckpoints(root / "output", root / "inputs", previous, seed_dir.name)
            self.assertEqual(mounted.download(mounted.latest(args.checkpoint_run), None).read_bytes(), b"seed")

    def test_batch_aligned_matched_chain_stops_at_last_trainable_batch(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            self.write_parts(root, range(6))
            args = SimpleNamespace(
                workspace=root / "chain", part_manifests=root, tokens=TOKENS, backend="tpu",
                data_kernel=[f"{kernel}/1" for kernel in push_kaggle_matched_data.BUILD_KERNELS[:6]],
                run=[RUN], checkpoint_run="parth-tpu-continue", resume_dataset="owner/seed",
                batch_per_device=1,
            )
            seed = dict(backend="tpu", batch_rows=8, step=10, row=80, data={"runs": [RUN]},
                        matched_parts=[True])
            prefix_rows = piece(5, "a" * 40)["end"] // LENGTH
            last_step = (prefix_rows - 1) // 8
            with (patch.object(chain_kaggle_pretrain, "checkpoint_store") as store,
                  patch.object(chain_kaggle_pretrain, "latest_kernel", return_value=(0, None, None)),
                  patch.object(chain_kaggle_pretrain, "push_next", return_value=1) as push,
                  patch.object(chain_kaggle_pretrain, "await_session"),
                  patch.object(chain_kaggle_pretrain, "archive", side_effect=[last_step]) as archive):
                store.return_value.latest.return_value = seed
                chain_kaggle_pretrain.run(args)
                args.part_manifests = None
                chain_kaggle_pretrain.run(args)

            push.assert_called_once()
            self.assertEqual(push.call_args.args[1], last_step)
            archive.assert_called_once_with("katsugachi/parth-tpu-continue/1", args, seed["step"], last_step)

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

    def write_parts(self, root, indexes):
        for index in indexes:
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

    def test_mounts_parts_in_logical_order_and_pins_manifest_contents(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            self.write_parts(root, reversed(range(PARTS)))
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

    def test_converted_t4_checkpoint_resumes_on_same_or_extended_mount(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            self.write_parts(root, range(5))
            parts, prefix = verify_manifests(list(root.rglob("manifest.json")), allow_prefix=True)
            pins = [{"ref": f"{kernel}/1", "sha256": sha256_file(path)}
                    for (path, _), kernel in zip(parts, push_kaggle_matched_data.BUILD_KERNELS)]
            args = SimpleNamespace(cpu_smoke=False, checkpoint_run="parth-t4-continue", resume_from=None,
                                   data_revision=None, mounted_data=root, run=[RUN], sft=False, seed=None,
                                   backend="tpu", devices=8, batch_per_device=1, dataset="owner/data",
                                   peak_lr=None, warmup_steps=None, decay_steps=None, scratch=root,
                                   matched_kernel_parts=True, kaggle_data_revision=prefix, max_steps=None)
            meta = dict(backend="tpu", step=10, row=84, row_offset=4, optimizer_step_offset=11,
                        batch_rows=8, seed=17, model=Decoder().configuration(), matched_parts=pins,
                        data={"repo": args.dataset, "runs": [RUN], "revision": {RUN: prefix},
                              "tokenizer": TOKENIZER_SHA},
                        schedule={"peak": 2e-5, "warmup": 200, "unit_rows": 4, "decay_shape": "linear"})
            store = SimpleNamespace(latest=lambda _: meta, download=lambda *_: root / "state")
            with patch("parth.train.data.sha256_file", return_value=TOKENIZER_SHA):
                self.write_parts(root, range(5, PARTS))
                _, full = verify_manifests(list(root.rglob("manifest.json")))
                args.kaggle_data_revision = full
                extended, _ = prepare(args, store)
                self.assertEqual(extended.identity["data"]["revision"], {RUN: full})
                self.assertEqual(extended.initial["row"], 84)
                self.assertEqual(extended.identity["optimizer_step_offset"], 11)
                self.assertEqual(extended.schedule.unit_rows, 4)
                self.assertEqual(extended.identity["matched_parts"], pins)

                path = parts[0][0]
                manifest = json.loads(path.read_text())
                manifest["shards"][0]["sha256"] = "c" * 64
                path.write_text(json.dumps(manifest))
                _, args.kaggle_data_revision = verify_manifests(list(root.rglob("manifest.json")))
                with self.assertRaisesRegex(ValueError, "pinned matched prefix"):
                    prepare(args, store)

                path.write_text(json.dumps(parts[0][1]))
                for index in range(5, PARTS):
                    subdir = root / str(PARTS - index) / f"matched-part-{index:02d}"
                    for file in subdir.iterdir():
                        file.unlink()
                    subdir.rmdir()
                args.kaggle_data_revision = prefix
                same, _ = prepare(args, store)
                self.assertEqual(same.identity["data"]["revision"], {RUN: prefix})
                prefix_rows = sum(manifest["total_tokens"] for _, manifest in parts) // LENGTH
                self.assertEqual(args.max_steps, (prefix_rows - 1 - meta["row_offset"]) // 8)
                args.matched_arm = "a"
                del meta["matched_parts"]
                with self.assertRaisesRegex(ValueError, "expected 7 matched parts"):
                    prepare(args, store)
