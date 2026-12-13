import unittest
from collections import Counter
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from parth.train.chat import TARGET
from scripts import train_chat_transfer as sft


class ChatTransferTest(unittest.TestCase):
    def test_prepare_requires_npz_suffix_before_reading_data(self):
        with self.assertRaisesRegex(ValueError, r"\.npz suffix"):
            sft.prepare(SimpleNamespace(output=Path("out/chat")))

    def test_assistant_batch_shifts_mask_and_excludes_prompt_and_padding(self):
        rows = np.array([[1, 4, 5, TARGET | 8, TARGET | 2, 0],
                         [1, 4, TARGET | 9, TARGET | 2, 0, 0]], dtype=np.uint16)
        inputs, mask, labels = sft.assistant_batch(rows, 0, "cpu")
        self.assertEqual(inputs.tolist(), [[1, 4, 5, 8], [1, 4, 9, 2]])
        self.assertEqual(mask.tolist(), [[False, False, True, True], [False, True, True, False]])
        self.assertEqual(labels.tolist(), [8, 2, 9, 2])

    def test_filter_holds_out_chat_probes_and_does_not_count_rejected_rows(self):
        probe = sft.PROMPTS[0]
        source = [("chat", [("user", prompt), ("assistant", "Answer")])
                  for prompt in (probe, "Overlap", "Fresh", "Fresh")]
        counts = Counter()
        seen = {" ".join(sft.words(probe))}
        with patch.object(sft, "training_row", side_effect=[(None, "overlap"), ([1], "kept")]) as encode:
            self.assertEqual(sft.filter_rows(None, None, source, seen, counts, 20), [[1]])
        self.assertEqual(encode.call_args.args[1][0], sft.SYSTEM)
        self.assertEqual(counts, {"duplicate_or_probe": 2, "overlap": 1, "chat": 1})
