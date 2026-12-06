import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pyarrow as pa
import pyarrow.parquet as pq
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace

from parth.data.decontam import build_matcher
from parth.data.sources import SPECIAL_TOKENS
from parth.train.data import resolve_mounted
from scripts import build_distillation_data as distill


class DistillationDataTest(unittest.TestCase):
    def test_scaled_pack_deduplicates_across_sources_and_keeps_exact_proportions(self):
        vocab = {word: i for i, word in enumerate([*SPECIAL_TOKENS, "[UNK]", "teacher", "web", "math", "same"])}
        tokenizer = Tokenizer(WordLevel(vocab, unk_token="[UNK]"))
        tokenizer.pre_tokenizer = Whitespace()
        teacher = distill.SYNTHETIC[0]
        plan = {source: [f"{source.name}.parquet"] for source in (teacher, distill.WEB, distill.MATH)}
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            path = root / "tokenizer.json"
            tokenizer.save(str(path))
            for (spec, (name,)), word in zip(plan.items(), ("teacher", "web", "math")):
                docs = ["same"] if word == "teacher" else ["  same  "]
                docs += [" ".join([word] * count) for count in range(8, 90)]
                pq.write_table(pa.table({spec.column: docs}), root / name)
            with (patch.object(distill, "scaled_plan", return_value=(plan, (teacher,))),
                  patch.object(distill, "Decoder", return_value=SimpleNamespace(vocab=len(vocab))),
                  patch.object(distill, "hf_hub_download", side_effect=lambda repo, file, **kw: root / file),
                  patch.object(distill, "load_matcher", return_value=(build_matcher([]), []))):
                manifest = distill.build(root / "out", path, "scaled-test", 80, 2, scaled=True)
            self.assertEqual([row["tokens"] for row in manifest["sources"]], [44, 28, 8])
            self.assertEqual([row["documents"].get("duplicates", 0) for row in manifest["sources"]], [0, 1, 1])

    def test_packs_only_filtered_prose_and_records_teacher_and_replay(self):
        benchmark = "one two three four five six seven eight nine ten eleven twelve thirteen"
        clean = "An ordinary article describes a quiet neighborhood"
        quiz = "Multiple choice\nA) one\nB) two\nAnswer: B"
        vocabulary = {word: i for i, word in enumerate([*SPECIAL_TOKENS, "[UNK]", *clean.split()])}
        tokenizer = Tokenizer(WordLevel(vocabulary, unk_token="[UNK]"))
        tokenizer.pre_tokenizer = Whitespace()
        files = {source: (f"{source.name}.parquet",) for source in distill.FILES}
        per_source = len(clean.split()) + 1
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            path = root / "tokenizer.json"
            tokenizer.save(str(path))
            for spec, (name,) in files.items():
                pq.write_table(pa.table({spec.column: [clean, benchmark, quiz, "<|eos|>"]}), root / name)
            with (patch.object(distill, "FILES", files),
                  patch.object(distill, "Decoder", return_value=SimpleNamespace(vocab=len(vocabulary))),
                  patch.object(distill, "hf_hub_download", side_effect=lambda repo, file, **kw: root / file),
                  patch.object(distill, "load_matcher", return_value=(build_matcher([benchmark]), []))):
                manifest = distill.build(root / "out", path, "teacher-test", per_source * len(files), per_source)
            runs, _, _ = resolve_mounted(root, ["teacher-test"])
            self.assertEqual(runs[0].load_shard(0, root).tolist(),
                             [[vocabulary[word] for word in clean.split()] + [vocabulary["<|eos|>"]]] * len(files))
            self.assertEqual([row["teacher"] for row in manifest["sources"]],
                             [distill.TEACHER, distill.TEACHER, None, None])
            self.assertTrue(all(row["documents"] == dict(seen=4, kept=1, overlap=1, quiz=1, invalid=1)
                                for row in manifest["sources"]))
