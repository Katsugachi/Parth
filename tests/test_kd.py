import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from transformers import AutoModelForCausalLM

from parth.train.kd import proxy, register_memory_model, topk_kl
from scripts.bootstrap_kd import compare
from scripts.cache_kd_teacher import CONTEXT, K, cache_shard, open_teacher_shard
from scripts.train_kd_proxy import order


class KnowledgeDistillationTest(unittest.TestCase):
    def test_topk_kl_keeps_tail_mass_and_is_differentiable(self):
        probs = torch.tensor([0.45, 0.30, 0.15, 0.10], dtype=torch.float64)
        logits = probs.log().reshape(1, 1, -1).requires_grad_()
        teacher = torch.tensor([0.4, 0.2, 0.4])
        indices = torch.tensor([[[0, 1]]])
        value = topk_kl(logits, indices, teacher[:2].log().reshape(1, 1, -1))
        expected = (teacher * (teacher / torch.tensor([0.45, 0.30, 0.25])).log()).sum()
        torch.testing.assert_close(value, expected)
        value.backward()
        self.assertTrue(logits.grad.isfinite().all())

    def test_cache_records_absolute_logp_and_leaves_finished_shard_in_place(self):
        class Teacher:
            def __call__(self, ids, use_cache):
                self.calls += 1
                return SimpleNamespace(logits=torch.arange(K + 8).float().expand(*ids.shape, -1))

        model = Teacher()
        model.calls = 0
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "shard.npy"
            ids = np.zeros((3, CONTEXT), dtype=np.uint16)
            path.with_suffix(".partial").touch()
            self.assertTrue(cache_shard(model, ids, path, 2, "cpu"))
            self.assertFalse(cache_shard(model, ids, path, 2, "cpu"))
            self.assertEqual(model.calls, 2)
            cache = open_teacher_shard(path, {"sequences": len(ids)})
            selected = cache["ids"][0, 0].astype(int)
            expected = torch.arange(K + 8).float().log_softmax(-1)[selected]
            np.testing.assert_allclose(cache["logp"][0, 0], expected.numpy(), atol=0.01, rtol=0)
            self.assertFalse(path.with_suffix(".partial").exists())

    def test_memory_model_preserves_initial_predictions_and_reloads(self):
        tokens = torch.tensor([[12, 34, 56, 0, 78]])
        torch.manual_seed(17)
        base = proxy("a").eval()
        torch.manual_seed(17)
        memory = proxy("c").eval()
        self.assertEqual(sum(p.numel() for p in base.parameters()), 30_234_240)
        self.assertEqual(sum(p.numel() for p in memory.parameters()), 33_453_696)
        with torch.inference_mode():
            initial = base(tokens).logits
            torch.testing.assert_close(initial, memory(tokens).logits)
            memory.memory_out.weight.fill_(0.01)
            expected = memory(tokens).logits
        with tempfile.TemporaryDirectory() as directory:
            memory.save_pretrained(directory)
            register_memory_model()
            loaded = AutoModelForCausalLM.from_pretrained(directory)
            with torch.inference_mode():
                torch.testing.assert_close(expected, loaded(tokens).logits)
                torch.testing.assert_close(expected[:, :3], loaded(tokens[:, :3]).logits)

    def test_shared_order_and_bootstrap(self):
        manifest = {"shards": [{"sequences": 12}, {"sequences": 13}]}
        self.assertEqual([rows.tolist() for _, rows in order(manifest)],
                         [rows.tolist() for _, rows in order(manifest)])
        hits = {"arc_easy": {"0": 1, "1": 0}, "piqa": {"0": 0, "1": 1}}
        estimates, draws = compare([hits, hits], replicates=32)
        self.assertEqual(estimates[0], estimates[1])
        np.testing.assert_array_equal(draws[:, 0], draws[:, 1])
        with self.assertRaisesRegex(ValueError, "paired samples"):
            compare([hits, dict(hits, piqa={"0": 1})], replicates=32)
