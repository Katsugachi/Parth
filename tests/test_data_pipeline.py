import tempfile
import unittest
from pathlib import Path

import numpy as np

from parth.data.decontam import benchmark_texts, build_matcher, contains_overlap
from parth.data.shards import DTYPE, ShardWriter, read_shard
from parth.data.sources import render_document
from parth.data.tokenizer import train_bpe


class DataPipelineTest(unittest.TestCase):
    def test_13_word_contamination_and_word_boundaries(self):
        text = "one two three four five six seven eight nine ten eleven twelve thirteen"
        matcher = build_matcher([text])
        self.assertTrue(contains_overlap(matcher, "Outside: " + text.upper().replace(" ", ", ") + "!"))
        self.assertFalse(contains_overlap(matcher, text.replace("one ", "someone ")))
        self.assertFalse(contains_overlap(matcher, text.rsplit(" ", 1)[0]))

    def test_benchmark_checks_context_and_continuation_together(self):
        context = "one two three four five six seven eight nine ten eleven twelve"
        matcher = build_matcher(benchmark_texts("arc", {"question": context, "choices": {"text": ["thirteen"]}}))
        self.assertTrue(contains_overlap(matcher, context + " thirteen more words"))

    def test_digit_split_byte_roundtrip_and_role_tokens(self):
        chat = render_document([{"role": "user", "content": "Café ☕ 1023456789"}], "messages")
        tokenizer = train_bpe([chat, "Other text for training"] * 4, vocab_size=300)
        self.assertEqual(tokenizer.encode("1023456789").tokens, list("1023456789"))
        self.assertEqual(tokenizer.encode(chat).tokens[0], "<|user|>")
        self.assertEqual(tokenizer.decode(tokenizer.encode(chat).ids, skip_special_tokens=False), chat)

    def test_shard_roundtrip_with_small_final_shard_and_checksum(self):
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory)
            with ShardWriter(folder, sequence_length=3, shard_sequences=2) as writer:
                writer.append(np.arange(4, dtype=DTYPE))
                writer.append(np.arange(4, 9, dtype=DTYPE))
            self.assertEqual([x["sequences"] for x in writer.shards], [2, 1])
            data = [read_shard(folder / s["file"], s, 3, 32768) for s in writer.shards]
            self.assertEqual(np.concatenate(data).tolist(), [[0, 1, 2], [3, 4, 5], [6, 7, 8]])
            shard = writer.shards[-1]
            (folder / shard["file"]).write_bytes(b"\0" * shard["bytes"])
            with self.assertRaisesRegex(ValueError, "checksum"):
                read_shard(folder / shard["file"], shard, 3, 32768)
