import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from parth.data.overlap import PackedOverlap
from parth.data.shards import DTYPE, ShardWriter
from parth.data.sources import SOURCES, plan_files
from parth.train.checkpoint import Checkpoints
from parth.train.data import Batches
from parth.train.schedule import WSD
from parth.train.session import Session, train
from parth.train.throughput import Decoder


class SourceRun:
    def __init__(self, *shards):
        self.shards = [np.asarray(shard, dtype=np.uint16) for shard in shards]
        self.manifest = {"shards": [{"sequences": len(shard)} for shard in shards]}
        self.loaded = []

    def load_shard(self, index, directory):
        self.loaded.append(index)
        return self.shards[index]


class PretrainingTest(unittest.TestCase):
    def test_decoder_parameter_budget(self):
        self.assertEqual(Decoder().parameters, 138_437_376)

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
            batches.training_batch(4, 1)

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
