import json
import unittest
from pathlib import Path

import numpy as np
import torch

from parth.train.chat import TARGET
from scripts import train_anchored_mix as mix
from scripts.manual_chat import PROMPTS


class AnchoredMixTests(unittest.TestCase):
    def test_probes_are_distinct_from_fixed_chat_prompts(self):
        path = Path(__file__).resolve().parents[1] / "docs/choice/anchored-probes.json"
        probes = json.loads(path.read_text())
        self.assertEqual(len(probes), 20)
        self.assertEqual(len({key for key, _ in probes}), 20)
        self.assertFalse(any(mix.probe_filter(probes)(prompt) for prompt in PROMPTS))

    def test_probe_filter_checks_whole_short_probes_and_long_spans(self):
        overlaps = mix.probe_filter([
            ("short", "Who is there?"),
            ("long", "One two three four five six seven eight nine ten eleven twelve thirteen fourteen."),
        ])
        self.assertTrue(overlaps("I asked: WHO is there!"))
        self.assertTrue(overlaps("Two three four five six seven eight nine ten eleven twelve thirteen fourteen extra"))
        self.assertFalse(overlaps("Who is speaking?"))

    def test_packed_filter_strips_target_bits_and_padding(self):
        class Tokenizer:
            def decode_batch(self, ids, *, skip_special_tokens):
                self.ids = ids
                return ["Keep this", "Who is there?"]

        tokens = Tokenizer()
        rows = np.array([[1, TARGET | 2, 3], [4, TARGET | 5, 3]], dtype=np.uint16)
        kept = mix.keep_rows(rows, tokens, 3, mix.probe_filter([("probe", "Who is there?")]))
        self.assertEqual(tokens.ids, [[1, 2], [4, 5]])
        np.testing.assert_array_equal(kept, rows[:1])

    def test_anchor_is_zero_at_parent_and_does_not_backprop_through_teacher(self):
        class Body(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.embedding = torch.nn.Embedding(7, 4)

            def forward(self, ids, *, use_cache):
                return type("Output", (), {"last_hidden_state": self.embedding(ids)})

        class Model(torch.nn.Module):
            device = "cpu"

            def __init__(self):
                super().__init__()
                self.model = Body()
                self.lm_head = torch.nn.Linear(4, 7)

        student, teacher = Model(), Model()
        teacher.load_state_dict(student.state_dict())
        rows = np.array([[1, TARGET | 2, 0]], dtype=np.uint16)
        _, same = mix.assistant_terms(student, teacher, rows, 0)
        self.assertAlmostEqual(same.item(), 0, places=6)
        with torch.no_grad():
            student.lm_head.bias[1] += 3
        ce, different = mix.assistant_terms(student, teacher, rows, 0)
        self.assertGreater(different.item(), 0)
        (ce + different).backward()
        self.assertIsNotNone(student.lm_head.weight.grad)
        self.assertIsNone(teacher.lm_head.weight.grad)


if __name__ == "__main__":
    unittest.main()
