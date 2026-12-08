import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from parth.data.overlap import PackedOverlap
from parth.data.shards import DTYPE, ShardWriter, sha256_file
from parth.data.sources import SOURCES, plan_files
from parth.train.checkpoint import Checkpoints
from parth.train.data import Batches, resolve_mounted
from parth.train.local_checkpoint import DIRECTORY, LocalCheckpoints
from parth.train.pretrain import prepare
from parth.train.schedule import WSD
from parth.train.session import Session, train
from parth.train.throughput import Decoder
from scripts.chain_kaggle_pretrain import archive, run as run_chain


class SourceRun:
    def __init__(self, *shards):
        self.shards = [np.asarray(shard, dtype=np.uint16) for shard in shards]
        self.manifest = {"shards": [{"sequences": len(shard)} for shard in shards]}
        self.loaded = []

    def load_shard(self, index, directory):
        self.loaded.append(index)
        return self.shards[index]


class PretrainingTest(unittest.TestCase):
    def test_mounted_resume_only_appends_after_identically_pinned_data(self):
        args = SimpleNamespace(cpu_smoke=False, checkpoint_run="main", resume_from=None, data_revision=None,
                               mounted_data=Path("/input"), run=["part-00", "part-01", "part-02"],
                               sft=False, seed=None, backend="tpu", devices=8, batch_per_device=1,
                               dataset="owner/data", peak_lr=None, warmup_steps=None, decay_steps=None,
                               scratch=Path("/scratch"), append_mounted_runs=True)
        saved = {"repo": args.dataset, "runs": args.run[:2], "tokenizer": "digest",
                 "revision": {"part-00": "first", "part-01": "second"}}
        meta = dict(backend="tpu", step=10, row=80, batch_rows=8, seed=17, model=vars(Decoder()),
                    data=saved, schedule={"peak": 0.0003, "warmup": 100, "unit_rows": 2})
        checkpoints = SimpleNamespace(latest=lambda run: meta, download=lambda meta, scratch: Path("/state"))
        revisions = dict(saved["revision"], **{"part-02": "third"})
        runs = [SourceRun([[0, 1]])]
        with patch("parth.train.pretrain.resolve_mounted", return_value=(runs, revisions, (2048, "digest", 32768))):
            session, _ = prepare(args, checkpoints)
            self.assertEqual(session.initial["row"], 80)
            self.assertEqual(session.identity["data"]["revision"], revisions)
            self.assertEqual(session.schedule, WSD(0.0003, 100, unit_rows=2))
            revisions["part-00"] = "different"
            with self.assertRaisesRegex(ValueError, "data differs"):
                prepare(args, checkpoints)
            revisions["part-00"] = "first"
            args.run = ["part-01", "part-00", "part-02"]
            with self.assertRaisesRegex(ValueError, "data differs"):
                prepare(args, checkpoints)

    def test_decoder_parameter_budget(self):
        self.assertEqual(Decoder().parameters, 138_437_376)

    def test_continue_pretraining_with_new_data_preserves_base_identity(self):
        args = SimpleNamespace(cpu_smoke=False, checkpoint_run="distill", resume_from=None,
                               data_revision=None, mounted_data=None, run=["teacher"], sft=False,
                               seed=None, backend="cuda", devices=1, batch_per_device=1, dataset="owner/data",
                               peak_lr=None, warmup_steps=None, decay_steps=None, scratch=Path("/scratch"),
                               base_run="base", base_step=1831054)
        parent = dict(step=args.base_step, backend="cuda", model=vars(Decoder()), sha256="base-weights",
                      data={"tokenizer": "digest", "revision": "old-corpus"})
        records = {"base": parent}
        checkpoints = SimpleNamespace(latest=records.get, download=lambda meta, scratch: Path(meta["sha256"]))
        with patch("parth.train.pretrain.resolve_runs", return_value=(
                [SourceRun([[0, 1]])], "teacher-corpus", (2048, "digest", 32768))):
            session, _ = prepare(args, checkpoints)
            self.assertIsNone(session.initial)
            self.assertIsNone(session.state)
            self.assertEqual(session.base, Path("base-weights"))
            self.assertEqual(session.identity["base"], {"run": "base", "step": 1831054, "sha256": "base-weights"})
            self.assertEqual(session.identity["data"]["revision"], "teacher-corpus")
            self.assertNotIn("objective", session.identity)
            records["distill"] = dict(session.identity, step=1, row=1, schedule=vars(session.schedule),
                                      sha256="trained-weights")
            args.base_run = args.base_step = None
            resumed, _ = prepare(args, checkpoints)
            self.assertEqual(resumed.identity, session.identity)
            self.assertIsNone(resumed.base)
            self.assertEqual(resumed.state, Path("trained-weights"))

    def test_local_continue_pretraining_prefers_its_saved_output_to_base_initialization(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            mount = root / "mount"
            output = root / "output"
            state = root / "weights.pt"
            state.write_bytes(b"base weights")
            LocalCheckpoints(mount / "base" / DIRECTORY).save("base", dict(
                backend="cuda", step=10, row=10, loss=2.0, model=vars(Decoder()), data={"tokenizer": "digest"},
            ), state)
            args = SimpleNamespace(cpu_smoke=False, checkpoint_run="distill", resume_from=None,
                                   data_revision=None, mounted_data=mount, local_checkpoints=output,
                                   run=["teacher"], sft=False, seed=None, backend="cuda", devices=1,
                                   batch_per_device=1, dataset="owner/data", peak_lr=None, warmup_steps=None,
                                   decay_steps=None, scratch=root, base_run="base", base_step=10)
            store = LocalCheckpoints(output)
            with patch("parth.train.pretrain.resolve_mounted", return_value=(
                    [SourceRun([[0, 1]])], {"teacher": "revision"}, (2048, "digest", 32768))):
                args.kaggle_data_revision = "pilot"
                with self.assertRaisesRegex(ValueError, "mounted corpus revision"):
                    prepare(args, store)
                args.kaggle_data_revision = "revision"
                first, _ = prepare(args, store)
                self.assertEqual(first.base.read_bytes(), b"base weights")
                state.write_bytes(b"step four weights and optimizer")
                store.save("distill", dict(first.identity, step=4, row=4, loss=1.0,
                                           schedule=vars(first.schedule)), state)
                resumed, _ = prepare(args, LocalCheckpoints(output, mount, expected_step=2))
                self.assertIsNone(resumed.base)
                self.assertEqual(resumed.initial["step"], 4)
                self.assertEqual(resumed.initial["row"], 4)
                self.assertEqual(resumed.state.read_bytes(), b"step four weights and optimizer")
                with self.assertRaisesRegex(ValueError, "output checkpoint does not match"):
                    LocalCheckpoints(output).latest("another-run")

    def test_disjoint_file_partitions_exclude_pilot(self):
        def tree(repo, directory, **kwargs):
            spec = next(s for s in SOURCES if s.repo == repo and s.directory == directory)
            return [SimpleNamespace(path=f"data/{spec.prefix}{i}.parquet") for i in range(5)]

        with patch("parth.data.sources.HfApi") as api:
            api.return_value.list_repo_tree.side_effect = tree
            source = next(iter(plan_files(83)))
            reserved = {source.name: {"data/0.parquet"}}
            first = set(plan_files(83, 2, 0, reserved)[source])
            second = set(plan_files(83, 2, 1, reserved)[source])
        self.assertTrue(first.isdisjoint(second))
        self.assertEqual(first | second, {f"data/{i}.parquet" for i in range(1, 5)})

    def test_row_seek_and_next_token_across_shards(self):
        first = SourceRun([[0, 1]], [[2, 3], [4, 5]])
        second = SourceRun([[6, 7], [8, 9]])
        batches = Batches([first, second], None)
        self.assertEqual(batches.training_batch(1, 3).tolist(), [[2, 3, 4], [4, 5, 6], [6, 7, 8]])
        self.assertEqual(first.loaded, [1])
        self.assertEqual(second.loaded, [0])
        with self.assertRaisesRegex(ValueError, "outside"):
            batches.training_batch(5, 1)

    def test_pilot_filter_matches_token_documents_crossing_shard_boundaries(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            with ShardWriter(root, sequence_length=3, shard_sequences=1) as writer:
                writer.append(np.array([3, 4, 5, 2, 9, 2, 7, 8, 10], dtype=DTYPE))
            (root / "manifest.json").write_text(json.dumps({
                "format": "parth-uint16-v1", "dtype": "<u2", "sequence_length": 3, "total_tokens": 9,
                "shards": writer.shards, "tokenizer": {"file": "tokenizer.json", "sha256": "digest", "vocab_size": 16},
            }))
            excluded = PackedOverlap(root, "digest", eos=2)
            self.assertTrue(excluded.contains(np.array([3, 4, 5, 2], dtype=DTYPE)))
            self.assertTrue(excluded.contains(np.array([9, 2], dtype=DTYPE)))
            self.assertTrue(excluded.contains(np.array([7, 8, 10, 11, 2], dtype=DTYPE)))
            self.assertFalse(excluded.contains(np.array([3, 4, 2], dtype=DTYPE)))
            self.assertFalse(excluded.contains(np.array([3, 4, 5, 6, 2], dtype=DTYPE)))

    def test_wsd_warms_stabilizes_and_forks_decay(self):
        stable = WSD(0.001, 2)
        self.assertEqual([stable.lr(step) for step in (0, 1, 100)], [0.0005, 0.001, 0.001])
        fork = stable.begin_decay(100, 4)
        self.assertAlmostEqual(fork.lr(101), 0.0005)
        self.assertEqual(fork.lr(103), 0)
        self.assertFalse(fork.finished(103))
        self.assertTrue(fork.finished(104))
        self.assertEqual(stable.lr(103), 0.001)

    def test_resume_starts_at_saved_row_and_saves_next_cursor(self):
        with tempfile.TemporaryDirectory() as directory:
            args = SimpleNamespace(devices=2, batch_per_device=1, resume_from=None, deadline=float("inf"),
                                   max_steps=3, checkpoint_seconds=1800, backend="cuda", log_every=20,
                                   scratch=Path(directory), checkpoint_run="test")
            source = Batches([SourceRun([[0, 1], [2, 3]], [[4, 5], [6, 7], [8, 9], [10, 11], [12, 13]])], None)
            session = Session(Decoder(), WSD(), {"backend": "cuda"}, {"step": 2, "row": 4, "loss": 3}, None)
            calls = {}

            def step(data, lr):
                calls["batch"] = data.tolist()
                calls["lr"] = lr
                return 2.5

            def save(run, meta, path):
                self.assertEqual(path.read_bytes(), b"optimizer state")
                self.assertEqual(run, "test")
                calls["meta"] = meta

            driver = SimpleNamespace(sync_flags=lambda stop, save: (stop, save), step=step,
                                     save=lambda path: path.write_bytes(b"optimizer state"))
            train(args, session, source, SimpleNamespace(save=save), driver)
            self.assertEqual(calls["batch"], [[8, 9, 10], [10, 11, 12]])
            self.assertEqual(calls["lr"], session.schedule.lr(2))
            self.assertEqual((calls["meta"]["step"], calls["meta"]["row"]), (3, 6))

    def test_train_includes_last_full_batch_without_an_extra_shard_row(self):
        with tempfile.TemporaryDirectory() as directory:
            args = SimpleNamespace(devices=2, batch_per_device=1, resume_from=None, deadline=float("inf"),
                                   max_steps=2, checkpoint_seconds=1800, backend="cuda", log_every=20,
                                   scratch=Path(directory), checkpoint_run="test")
            run = SourceRun([[0, 1], [2, 3]], [[4, 5], [6, 7]])
            run.manifest["tokenizer"] = {"special_tokens": {"<|eos|>": 15}}
            source = Batches([run], None)
            session = Session(Decoder(), WSD(), {"backend": "cuda"}, None, None)
            rows, checkpoints = [], []

            def step(batch, lr):
                rows.extend(batch.tolist())
                return 2.5

            driver = SimpleNamespace(sync_flags=lambda stop, save: (stop, save), step=step,
                                     save=lambda path: path.write_bytes(b"optimizer state"))
            train(args, session, source,
                  SimpleNamespace(save=lambda run, meta, path: checkpoints.append(meta)), driver)
            self.assertEqual((checkpoints[-1]["step"], checkpoints[-1]["row"]), (2, 4))
            self.assertEqual(rows, [[0, 1, 2], [2, 3, 4], [4, 5, 6], [6, 7, 15]])

    def test_checkpoint_metadata_and_state_share_one_parent_guarded_commit(self):
        with tempfile.TemporaryDirectory() as directory, patch("parth.train.checkpoint.HfApi") as api:
            api.return_value.model_info.return_value = SimpleNamespace(private=True, sha="parent")
            api.return_value.create_commit.return_value = SimpleNamespace(oid="child")
            store = Checkpoints("owner/repo")
            state = Path(directory) / "current.pt"
            state.write_bytes(b"state")
            store.save("pilot", {"backend": "cuda", "step": 2, "row": 4, "loss": 3}, state)
            call = api.return_value.create_commit.call_args.kwargs
            self.assertEqual(call["parent_commit"], "parent")
            self.assertEqual([op.path_in_repo for op in call["operations"]],
                             ["runs/pilot/step-000000002.pt", "runs/pilot/latest.json"])
            self.assertEqual(store.revision, "child")

    def test_checkpoint_branch_pins_reads_and_targets_writes(self):
        with (tempfile.TemporaryDirectory() as directory, patch("parth.train.checkpoint.HfApi") as api,
              patch("parth.train.checkpoint.hf_hub_download") as download):
            api.return_value.model_info.return_value = SimpleNamespace(private=True, sha="branch-parent")
            api.return_value.create_commit.return_value = SimpleNamespace(oid="branch-child")
            state = Path(directory) / "current.pt"
            state.write_bytes(b"state")
            download.return_value = str(state)
            store = Checkpoints("owner/repo", branch="experiment")
            store.download({"state": "runs/pilot/step-000000002.pt", "sha256": sha256_file(state)}, directory)
            store.save("pilot", {"backend": "cuda", "step": 2, "row": 4, "loss": 3}, state)
            api.return_value.model_info.assert_called_once_with("owner/repo", revision="experiment")
            self.assertEqual(download.call_args.kwargs["revision"], "branch-parent")
            call = api.return_value.create_commit.call_args.kwargs
            self.assertEqual((call["revision"], call["parent_commit"]), ("experiment", "branch-parent"))

    def test_mounted_run_assembles_all_pieces_without_a_download(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            with ShardWriter(root, sequence_length=2, shard_sequences=1) as writer:
                writer.append(np.array([1, 2, 3, 4], dtype=DTYPE))
            manifest = {
                "format": "parth-uint16-v1", "dtype": "<u2", "sequence_length": 2, "total_tokens": 4,
                "shards": writer.shards, "tokenizer": {"file": "tokenizer.json", "sha256": "same", "vocab_size": 16},
            }
            for i, entry in enumerate(writer.shards):
                folder = root / "datasets" / f"piece-{i}"
                folder.mkdir(parents=True)
                (root / entry["file"]).replace(folder / entry["file"])
                info = dict(manifest, kaggle_mirror={"run": "pilot", "revision": "source", "start": i, "end": i + 1})
                (folder / "manifest.json").write_text(json.dumps(info))
            runs, revisions, signature = resolve_mounted(root, ["pilot"])
            self.assertEqual(revisions, {"pilot": "source"})
            self.assertEqual(signature, (2, "same", 16))
            self.assertEqual(Batches(runs, None).training_batch(0, 1).tolist(), [[1, 2, 3]])
            (root / "datasets" / "piece-0" / "manifest.json").unlink()
            with self.assertRaisesRegex(ValueError, "incomplete"):
                resolve_mounted(root, ["pilot"])

    def test_local_checkpoint_replaces_only_completed_state_and_seeks_exact_step(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            working = root / "notebooks" / "kernel" / DIRECTORY
            writer = LocalCheckpoints(working)
            state = root / "temporary.pt"
            state.write_bytes(b"checkpoint one")
            writer.save("pilot", {"backend": "cuda", "step": 1, "row": 2, "loss": 6}, state)
            state.write_bytes(b"checkpoint two")
            writer.save("pilot", {"backend": "cuda", "step": 2, "row": 4, "loss": 5}, state)
            self.assertFalse((working / "step-000000001.pt").exists())
            reader = LocalCheckpoints(root / "new", root, expected_step=2)
            self.assertEqual(reader.download(reader.latest("pilot"), root).read_bytes(), b"checkpoint two")
            with self.assertRaisesRegex(ValueError, "expected run or step"):
                LocalCheckpoints(root / "new", root, expected_step=1).latest("pilot")

    def test_local_resume_step_is_a_floor_for_output_checkpoints(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            state = root / "weights.npz"
            output = root / "output"
            inputs = root / "inputs"
            writer = LocalCheckpoints(output)

            def save(store, step, content):
                state.write_bytes(content)
                store.save("distill", dict(backend="tpu", step=step, row=step * 8, loss=2.0), state)

            save(writer, 4, b"older local output")
            save(LocalCheckpoints(inputs / DIRECTORY), 8, b"pinned mounted output")
            reader = LocalCheckpoints(output, inputs, expected_step=8)
            mounted = reader.latest("distill")
            self.assertEqual(mounted["step"], 8)
            self.assertEqual(reader.download(mounted, root).read_bytes(), b"pinned mounted output")
            save(writer, 9, b"newer local output")
            current = reader.latest("distill")
            self.assertEqual(current["step"], 9)
            self.assertEqual(reader.download(current, root).read_bytes(), b"newer local output")

    def test_chain_advances_the_previous_step_to_the_next_version_and_stops_at_budget(self):
        with tempfile.TemporaryDirectory() as directory:
            args = SimpleNamespace(workspace=Path(directory), backend="cuda", tokens=12_300,
                                   run=["pilot"], dataset_source=["owner/pilot"], checkpoint_run="validation",
                                   checkpoint_repo="owner/checkpoints", session_seconds=320, checkpoint_seconds=180,
                                   timeout=1200, batch_per_device=1, log_every=20, warmup_steps=40)
            with (patch("scripts.chain_kaggle_pretrain.push", side_effect=[2, 3]) as push,
                  patch("scripts.chain_kaggle_pretrain.Checkpoints") as checkpoints,
                  patch("scripts.chain_kaggle_pretrain.latest_kernel", side_effect=[
                      (1, "COMPLETE", None), (2, "COMPLETE", None)]),
                  patch("scripts.chain_kaggle_pretrain.await_session"),
                  patch("scripts.chain_kaggle_pretrain.archive", side_effect=[1, 3]) as archive):
                checkpoints.return_value.latest.return_value = None
                run_chain(args)
                run_chain(args)
            self.assertEqual([call.args[-1] for call in push.call_args_list], [None, 1])
            self.assertEqual([call.args[-1] for call in archive.call_args_list], [3, 3])
            self.assertEqual(json.loads((args.workspace / "chain.json").read_text())["completed_step"], 3)

    def test_chain_recovers_kernel_accepted_before_vm_restart(self):
        with tempfile.TemporaryDirectory() as directory:
            args = SimpleNamespace(workspace=Path(directory), backend="cuda", tokens=4096,
                                   run=["pilot"], dataset_source=["owner/pilot"], checkpoint_run="validation",
                                   checkpoint_repo="owner/checkpoints", session_seconds=320, checkpoint_seconds=180,
                                   timeout=1200, batch_per_device=1, log_every=20, warmup_steps=40)
            latest = (3, "COMPLETE", None)

            def accept_then_interrupt(*args, submission_id):
                nonlocal latest
                latest = (4, "COMPLETE", submission_id)
                raise KeyboardInterrupt

            with (patch("scripts.chain_kaggle_pretrain.push", side_effect=accept_then_interrupt) as push,
                  patch("scripts.chain_kaggle_pretrain.Checkpoints") as checkpoints,
                  patch("scripts.chain_kaggle_pretrain.latest_kernel", side_effect=lambda kernel: latest),
                  patch("scripts.chain_kaggle_pretrain.await_session"),
                  patch("scripts.chain_kaggle_pretrain.archive", return_value=1) as archive):
                checkpoints.return_value.latest.return_value = None
                with self.assertRaises(KeyboardInterrupt):
                    run_chain(args)
                run_chain(args)
            self.assertEqual(push.call_count, 1)
            self.assertEqual(archive.call_args.args[0], "katsugachi/parth-t4-pretrain-pilot/4")

    def test_tpu_distillation_submits_once_then_resumes_and_archives(self):
        with tempfile.TemporaryDirectory() as directory:
            manifest = Path(directory) / "manifest.json"
            manifest.write_text(json.dumps({
                "format": "parth-uint16-v1", "dtype": "<u2", "sequence_length": 2048, "total_tokens": 81_920,
                "shards": [{"tokens": 81_920, "file": "shard-00000.bin"}], "tokenizer": {"file": "tokenizer.json"},
                "distillation": "sequence-level-next-token", "kaggle_mirror": {"run": "teacher", "revision": "packed"},
            }))
            args = SimpleNamespace(
                workspace=Path(directory), backend="tpu", tokens=114_688, run=["teacher"], data_manifest=manifest,
                dataset_source=["owner/data"], checkpoint_run="distill", checkpoint_repo="owner/checkpoints",
                session_seconds=320, checkpoint_seconds=180, timeout=1200, batch_per_device=1,
                log_every=20, warmup_steps=100, distill=True, submit_only=True,
                base_run="base", base_step=10, base_sha256="abc", base_kernel="owner/base",
            )
            with (patch("scripts.chain_kaggle_pretrain.push", side_effect=[1, 2]) as push,
                  patch("scripts.chain_kaggle_pretrain.Checkpoints") as checkpoints,
                  patch("scripts.chain_kaggle_pretrain.latest_kernel", side_effect=[
                      (0, None, None), (1, "COMPLETE", None)]),
                  patch("scripts.chain_kaggle_pretrain.subprocess.check_output",
                        return_value="KernelWorkerStatus.QUEUED") as status,
                  patch("scripts.chain_kaggle_pretrain.await_session") as await_session,
                  patch("scripts.chain_kaggle_pretrain.archive", side_effect=[1, 5]) as archive):
                checkpoints.return_value.latest.return_value = None
                run_chain(args)
                self.assertEqual(json.loads((args.workspace / "chain.json").read_text())["configuration"]["tokens"],
                                 81_920)
                status.assert_called_once_with(
                    ["kaggle", "kernels", "status", "katsugachi/parth-distill-tpu/1"], text=True)
                await_session.assert_not_called()
                archive.assert_not_called()
                args.submit_only = False
                args.data_manifest = None
                run_chain(args)
            first, second = push.call_args_list
            for call in (first, second):
                self.assertEqual(call.args[2][call.args[2].index("--max-steps") + 1], "5")
                self.assertEqual(call.args[2][call.args[2].index("--kaggle-data-revision") + 1], "packed")
            self.assertEqual((first.args[-1], second.args[-1]), (None, 1))
            self.assertEqual(first.kwargs["base_kernel"], "owner/base")
            self.assertNotIn("base_kernel", second.kwargs)
            self.assertTrue(all(call.kwargs["distill"] and "--sft" not in call.args[2]
                                and "--base-sha256" in call.args[2] for call in (first, second)))
            self.assertEqual([call.args[0] for call in archive.call_args_list],
                             ["katsugachi/parth-distill-tpu/1", "katsugachi/parth-distill-tpu/2"])

    def test_matched_tpu_arms_share_the_pinned_corpus_and_use_distinct_journals(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            manifest = root / "manifest.json"
            manifest.write_text(json.dumps({
                "format": "parth-uint16-v1", "dtype": "<u2", "sequence_length": 2048, "total_tokens": 81_920,
                "shards": [{"tokens": 81_920, "file": "shard-00000.bin"}], "tokenizer": {"file": "tokenizer.json"},
                "distillation": "matched-token-next-token", "kaggle_mirror": {"run": "shared", "revision": "packed"},
            }))
            with (patch("scripts.chain_kaggle_pretrain.push", return_value=1) as push,
                  patch("scripts.chain_kaggle_pretrain.Checkpoints") as checkpoints,
                  patch("scripts.chain_kaggle_pretrain.latest_kernel", return_value=(0, None, None)) as latest,
                  patch("scripts.chain_kaggle_pretrain.subprocess.check_output",
                        return_value="KernelWorkerStatus.QUEUED") as status):
                checkpoints.return_value.latest.return_value = None
                for arm in ("a", "b"):
                    name = f"parth-matched-10b-{arm}"
                    args = SimpleNamespace(
                        workspace=root / arm, backend="tpu", tokens=114_688, run=["shared"], data_manifest=manifest,
                        dataset_source=["owner/data"], checkpoint_run=name, checkpoint_repo="owner/checkpoints",
                        checkpoint_branch=name, session_seconds=320, checkpoint_seconds=180, timeout=1200,
                        batch_per_device=1, log_every=20, warmup_steps=100, matched_arm=arm, submit_only=True,
                    )
                    run_chain(args)
                    saved = json.loads((args.workspace / "chain.json").read_text())
                    self.assertEqual(saved["configuration"]["tokens"], 81_920)
                    self.assertEqual(saved["configuration"]["mounted_data_revision"], "packed")
                    self.assertEqual(saved["pending_version"], 1)
                    self.assertEqual(checkpoints.call_args.kwargs["branch"], name)
                    latest.assert_called_with(f"katsugachi/{name}")
                    status.assert_called_with(["kaggle", "kernels", "status", f"katsugachi/{name}/1"], text=True)
                    self.assertEqual(push.call_args.kwargs["matched_arm"], arm)
                    self.assertIsNone(push.call_args.args[-1])
                    trainer = push.call_args.args[2]
                    self.assertEqual(trainer[trainer.index("--matched-arm") + 1], arm)
                    self.assertEqual(trainer[trainer.index("--seed") + 1], "17")
                    self.assertEqual(trainer[trainer.index("--max-steps") + 1], "5")
                    self.assertNotIn("--base-run", trainer)

    def test_chain_refuses_fresh_workspace_for_existing_checkpoint_run(self):
        with tempfile.TemporaryDirectory() as directory:
            args = SimpleNamespace(workspace=Path(directory), backend="cuda", tokens=12_288,
                                   run=["pilot"], dataset_source=["owner/pilot"], checkpoint_run="validation",
                                   checkpoint_repo="owner/checkpoints", session_seconds=320, checkpoint_seconds=180,
                                   timeout=1200, batch_per_device=1, log_every=20, warmup_steps=40)
            with (patch("scripts.chain_kaggle_pretrain.Checkpoints") as checkpoints,
                  patch("scripts.chain_kaggle_pretrain.latest_kernel", return_value=(3, "COMPLETE", None)),
                  patch("scripts.chain_kaggle_pretrain.push", return_value=4) as push,
                  patch("scripts.chain_kaggle_pretrain.await_session"),
                  patch("scripts.chain_kaggle_pretrain.archive", return_value=3)):
                checkpoints.return_value.latest.return_value = {"step": 2}
                with self.assertRaisesRegex(ValueError, "existing checkpoint run"):
                    run_chain(args)
                push.assert_not_called()

    def test_chain_archives_pending_version_and_pauses_without_pushing(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            config = dict(backend="cuda", tokens=16_384, batch_per_device=1)
            journal = root / "chain.json"
            journal.write_text(json.dumps(dict(configuration=config, completed_step=1, pending_version=6)))
            args = SimpleNamespace(workspace=root, stop_after_version=6, **config)
            with (patch("scripts.chain_kaggle_pretrain.push") as push,
                  patch("scripts.chain_kaggle_pretrain.await_session"),
                  patch("scripts.chain_kaggle_pretrain.archive", return_value=2) as archive):
                run_chain(args)
                run_chain(args)
                archive.assert_called_once_with("katsugachi/parth-t4-pretrain-pilot/6", args, 1, 4)
                push.assert_not_called()
            self.assertIsNone(json.loads(journal.read_text())["pending_version"])

    def test_chain_extends_an_idle_journal_and_resumes_from_the_last_archive(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            config = dict(backend="tpu", tokens=32_768, run=["first"], dataset_source=["owner/first"],
                          batch_per_device=1, checkpoint_run="main", session_seconds=320,
                          checkpoint_seconds=180, timeout=1200, log_every=20, warmup_steps=100,
                          resume_dataset="owner/parth-checkpoint")
            journal = root / "chain.json"
            saved = dict(configuration=config, completed_step=2, completed_version=3, pending_version=None,
                         completed_sessions=1)
            extension = dict(config, tokens=49_152, run=["first", "second"],
                             dataset_source=["owner/first", "owner/second"], append_mounted_runs=True)
            for bad in (dict(extension, run=["second", "first"]),
                        dict(extension, dataset_source=["owner/other", "owner/second"]),
                        dict(extension, checkpoint_run="other")):
                journal.write_text(json.dumps(saved))
                with self.assertRaisesRegex(ValueError, "arguments do not match"):
                    run_chain(SimpleNamespace(workspace=root, **bad))
                self.assertEqual(json.loads(journal.read_text()), saved)
            for pending in (dict(saved, pending_version=4), dict(saved, pending_submission={"id": "old"})):
                journal.write_text(json.dumps(pending))
                with self.assertRaisesRegex(ValueError, "arguments do not match"):
                    run_chain(SimpleNamespace(workspace=root, **extension))
                self.assertEqual(json.loads(journal.read_text()), pending)
            journal.write_text(json.dumps(saved))
            with patch("scripts.chain_kaggle_pretrain.latest_kernel") as latest_kernel:
                run_chain(SimpleNamespace(workspace=root, max_sessions=1, **extension))
                run_chain(SimpleNamespace(workspace=root, max_sessions=1, **config))
                latest_kernel.assert_not_called()
            self.assertEqual(json.loads(journal.read_text()), saved)
            args = SimpleNamespace(workspace=root, **extension)
            with (patch("scripts.chain_kaggle_pretrain.latest_kernel", return_value=(3, "COMPLETE", None)),
                  patch("scripts.chain_kaggle_pretrain.push", return_value=4) as push,
                  patch("scripts.chain_kaggle_pretrain.await_session"),
                  patch("scripts.chain_kaggle_pretrain.archive", return_value=3)):
                run_chain(args)
                run_chain(args)
            push.assert_called_once()
            self.assertEqual(push.call_args.args[-1], 2)
            self.assertIn("--append-mounted-runs", push.call_args.args[2])
            self.assertEqual(json.loads(journal.read_text())["configuration"], extension)

    def test_tpu_chain_seeds_once_from_dataset_then_resumes_from_kernel_output(self):
        with tempfile.TemporaryDirectory() as directory:
            args = SimpleNamespace(
                workspace=Path(directory), backend="tpu", tokens=65_536, run=["main"],
                dataset_source=["owner/main"], checkpoint_run="migration", checkpoint_repo="owner/checkpoints",
                session_seconds=320, checkpoint_seconds=180, timeout=1200, batch_per_device=1,
                log_every=20, warmup_steps=100, resume_dataset="owner/parth-checkpoint", max_sessions=2)
            with (patch("scripts.chain_kaggle_pretrain.push", side_effect=[2, 3]) as push,
                  patch("scripts.chain_kaggle_pretrain.Checkpoints") as checkpoints,
                  patch("scripts.chain_kaggle_pretrain.latest_kernel", side_effect=[
                      (1, "COMPLETE", None), (2, "COMPLETE", None)]),
                  patch("scripts.chain_kaggle_pretrain.await_session"),
                  patch("scripts.chain_kaggle_pretrain.archive", side_effect=[1, 2]) as archive):
                checkpoints.return_value.latest.return_value = {
                    "backend": "tpu", "batch_rows": 8, "step": 0, "row": 6, "row_offset": 6,
                    "optimizer_step_offset": 3, "data": {"runs": ["main"]},
                }
                run_chain(args)
                run_chain(args)
            first, second = push.call_args_list
            self.assertEqual((first.args[-1], second.args[-1]), (0, 1))
            self.assertEqual(first.kwargs["resume_dataset"], "owner/parth-checkpoint")
            self.assertNotIn("resume_dataset", second.kwargs)
            self.assertTrue(all("--warmup-steps" not in call.args[2] for call in (first, second)))
            self.assertEqual([call.args[3] for call in archive.call_args_list], [3, 3])
            progress = json.loads((args.workspace / "chain.json").read_text())
            self.assertEqual((progress["completed_step"], progress["completed_sessions"]), (2, 2))

    def test_legacy_seeded_chain_recovers_first_submission_under_a_session_cap(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            config = dict(backend="tpu", tokens=65_536, run=["main"], dataset_source=["owner/main"],
                          batch_per_device=1, checkpoint_run="migration", session_seconds=320,
                          checkpoint_seconds=180, timeout=1200, log_every=20, warmup_steps=100,
                          resume_dataset="owner/parth-checkpoint")
            args = SimpleNamespace(workspace=root, max_sessions=1, **config)
            journal = root / "chain.json"
            saved = dict(configuration=config, completed_step=2, row_offset=0, pending_version=None,
                         pending_submission={"id": "seeded", "previous_version": 1})
            for accepted in (False, True):
                with self.subTest(accepted=accepted):
                    journal.write_text(json.dumps(saved))
                    latest = (2, "COMPLETE", "seeded") if accepted else (1, "COMPLETE", None)
                    with (patch("scripts.chain_kaggle_pretrain.latest_kernel", return_value=latest),
                          patch("scripts.chain_kaggle_pretrain.push", return_value=2) as push,
                          patch("scripts.chain_kaggle_pretrain.await_session"),
                          patch("scripts.chain_kaggle_pretrain.archive", return_value=3) as archive):
                        run_chain(args)
                        run_chain(args)
                        archive.assert_called_once_with("katsugachi/parth-pretrain-tpu/2", args, 2, 4)
                        if accepted:
                            push.assert_not_called()
                        else:
                            push.assert_called_once()
                            self.assertEqual(push.call_args.args[-1], 2)
                            self.assertEqual(push.call_args.kwargs["resume_dataset"], config["resume_dataset"])
                    self.assertEqual(json.loads(journal.read_text())["completed_sessions"], 1)

    def test_legacy_chain_does_not_assume_zero_completed_sessions_under_a_cap(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            config = dict(backend="cuda", tokens=16_384, batch_per_device=1)
            journal = root / "chain.json"
            archived = dict(configuration=config, completed_step=1, completed_version=6, pending_version=None)
            args = SimpleNamespace(workspace=root, max_sessions=2, **config)
            for pending in (None, 7):
                with self.subTest(pending=pending):
                    journal.write_text(json.dumps(dict(archived, pending_version=pending)))
                    with (patch("scripts.chain_kaggle_pretrain.latest_kernel") as latest_kernel,
                          patch("scripts.chain_kaggle_pretrain.push") as push,
                          patch("scripts.chain_kaggle_pretrain.await_session"),
                          patch("scripts.chain_kaggle_pretrain.archive", return_value=2) as archive):
                        with self.assertRaisesRegex(ValueError, "legacy chain has no completed-session count"):
                            run_chain(args)
                        latest_kernel.assert_not_called()
                        push.assert_not_called()
                        self.assertEqual(archive.call_count, int(pending is not None))
                    progress = json.loads(journal.read_text())
                    self.assertIsNone(progress["pending_version"])
                    self.assertNotIn("completed_sessions", progress)
            intent = {"id": "not-yet-accepted", "previous_version": 6}
            journal.write_text(json.dumps(dict(archived, pending_submission=intent)))
            with (patch("scripts.chain_kaggle_pretrain.latest_kernel", return_value=(6, "COMPLETE", None)),
                  patch("scripts.chain_kaggle_pretrain.push") as push):
                with self.assertRaisesRegex(ValueError, "legacy chain has no completed-session count"):
                    run_chain(args)
                push.assert_not_called()

    def test_archive_does_not_supersede_checkpoint_created_after_training_started(self):
        with tempfile.TemporaryDirectory() as directory:
            args = SimpleNamespace(workspace=Path(directory), backend="cuda", checkpoint_run="validation",
                                   checkpoint_repo="owner/checkpoints")
            state = args.workspace / "current.pt"
            state.write_bytes(b"model and optimizer")

            def download(command, **kwargs):
                output = Path(command[command.index("-p") + 1])
                LocalCheckpoints(output / DIRECTORY).save(
                    "validation", {"backend": "cuda", "step": 3, "row": 6, "batch_rows": 2, "loss": 4}, state)

            with (patch("scripts.chain_kaggle_pretrain.Checkpoints") as checkpoints,
                  patch("scripts.chain_kaggle_pretrain.subprocess.run", side_effect=download)):
                store = checkpoints.return_value
                store.latest.return_value = {"step": 2, "sha256": "existing"}
                with self.assertRaisesRegex(ValueError, "durable checkpoint conflicts"):
                    archive("owner/kernel/4", args, previous=0, limit=3)
                store.save.assert_not_called()
