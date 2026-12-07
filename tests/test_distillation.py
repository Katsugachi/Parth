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
        plan = {source: [f"{source.name}.parquet"] for source in (distill.PROSE, distill.WEB, distill.MATH)}
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            path = root / "tokenizer.json"
            tokenizer.save(str(path))
            for (spec, (name,)), word in zip(plan.items(), ("teacher", "web", "math")):
                docs = ["same"] if word == "teacher" else ["  same  "]
                docs += [" ".join([word] * count) for count in range(8, 90)]
                pq.write_table(pa.table({spec.column: docs}), root / name)
            with (patch.object(distill, "source_plan", return_value=plan),
                  patch.object(distill, "Decoder", return_value=SimpleNamespace(vocab=len(vocab))),
                  patch.object(distill, "hf_hub_download", side_effect=lambda repo, file, **kw: root / file),
                  patch.object(distill, "load_matcher", return_value=(build_matcher([]), []))):
                manifest = distill.build(root / "out", path, "scaled-test", 80, 2, scaled=True)
            self.assertEqual([row["tokens"] for row in manifest["sources"]], [44, 28, 8])
            self.assertEqual([row["documents"].get("duplicates", 0) for row in manifest["sources"]], [0, 1, 1])

    def test_cross_source_overlap_rejects_later_document_in_either_order(self):
        article = "Ocean tides rise and fall regularly under forces exerted by the moon and the sun on Earth"
        rewrite = f"An introduction: {article.upper()}. They shape coastal ecosystems."
        unrelated = "This report describes how a school library can select new books and organize public workshops."
        for loaded, later in ((distill.PROSE, distill.WEB), (distill.WEB, distill.PROSE)):
            with self.subTest(loaded=loaded.name):
                index = distill.ReplayOverlap()
                self.assertFalse(index.duplicate(loaded, article))
                self.assertTrue(index.duplicate(later, rewrite))
                self.assertFalse(index.duplicate(later, unrelated))

    def test_packs_only_filtered_prose_and_records_teacher_and_replay(self):
        benchmark = "one two three four five six seven eight nine ten eleven twelve thirteen"
        clean = "An ordinary article describes a quiet neighborhood"
        quiz = "Multiple choice\nA) one\nB) two\nAnswer: B"
        vocabulary = {word: i for i, word in enumerate([*SPECIAL_TOKENS, "[UNK]", *clean.split()])}
        tokenizer = Tokenizer(WordLevel(vocabulary, unk_token="[UNK]"))
        tokenizer.pre_tokenizer = Whitespace()
        files = {source: (f"{source.name}.parquet",) for source in (distill.PROSE, distill.WEB, distill.MATH)}
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            path = root / "tokenizer.json"
            tokenizer.save(str(path))
            for index, (spec, (name,)) in enumerate(files.items()):
                docs = [f"{clean} {index}-{row}" for row in range(8)]
                pq.write_table(pa.table({spec.column: [*docs, benchmark, quiz, "<|eos|>"]}), root / name)
            with (patch.object(distill, "source_plan", return_value=files),
                  patch.object(distill, "Decoder", return_value=SimpleNamespace(vocab=len(vocabulary))),
                  patch.object(distill, "hf_hub_download", side_effect=lambda repo, file, **kw: root / file),
                  patch.object(distill, "load_matcher", return_value=(build_matcher([benchmark]), []))):
                manifest = distill.build(root / "out", path, "teacher-test", 40, 1)
            runs, _, _ = resolve_mounted(root, ["teacher-test"])
            self.assertEqual(runs[0].load_shard(0, root).shape, (40, 1))
            self.assertEqual([row["teachers"] for row in manifest["sources"]], [distill.TEACHERS, (), ()])
            attr = manifest["attribution"][distill.PROSE.name]
            self.assertIn("English Wikipedia contributors", attr["creators"])
            self.assertIn(distill.PROSE.revision, attr["source_url"])
            self.assertTrue(attr["source_url"].endswith("/Nemotron-Pretraining-Wiki-Rewrite"))
            self.assertEqual(set(attr["licenses"]), {"CC BY-SA 4.0", "GFDL 1.3"})
            self.assertTrue(all(row["documents"] == dict(seen=11, kept=8, overlap=1, quiz=1, invalid=1)
                                for row in manifest["sources"]))
