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
from parth.data.shards import sha256_file
from parth.data.sources import EOS, SPECIAL_TOKENS
from parth.train.data import resolve_mounted
from scripts import build_distillation_data as distill


class DistillationDataTest(unittest.TestCase):
    def test_replayed_matched_parts_are_byte_identical_to_the_global_filtered_stream(self):
        vocab = {word: i for i, word in enumerate([*SPECIAL_TOKENS, "[UNK]", "prose", "web", "math", "code"])}
        tokenizer = Tokenizer(WordLevel(vocab, unk_token="[UNK]"))
        tokenizer.pre_tokenizer = Whitespace()
        plan = {source: [f"{source.name}.parquet"] for source in distill.MATCHED_SOURCES}
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            path = root / "tokenizer.json"
            tokenizer.save(str(path))
            for (source, (file,)), word in zip(plan.items(), ("prose", "web", "math", "code"), strict=True):
                docs = [" ".join([word] * n) for n in range(22, 54)]
                if word == "web":
                    docs.insert(4, "prose " * 22)
                columns = {source.column: docs}
                if word == "code":
                    columns["license"] = ["mit"] * len(docs)
                pq.write_table(pa.table(columns), root / file)
            with (patch.object(distill, "source_plan", return_value=plan),
                  patch.object(distill, "TOKENIZER_SHA", sha256_file(path)),
                  patch.object(distill, "Decoder", return_value=SimpleNamespace(vocab=len(vocab))),
                  patch.object(distill, "try_to_load_from_cache", side_effect=lambda repo, file, **kw: str(root / file)),
                  patch.object(distill, "load_matcher", return_value=(build_matcher([]), []))):
                distill.build(root / "whole", path, "matched-10b", 560, 1, matched=True)
                manifests = [distill.build(root / str(i), path, "matched-10b", 560, 1, matched=True,
                                           part=i, build_sha="a" * 40) for i in range(7)]
            self.assertEqual([(m["matched_part"]["start"], m["matched_part"]["end"]) for m in manifests],
                             [(n, n + 80) for n in range(0, 560, 80)])
            self.assertEqual(manifests[-1]["sources"][1]["documents"]["duplicates"], 1)
            self.assertEqual((root / "whole/shard-00000.bin").read_bytes(),
                             b"".join((root / str(i) / "shard-00000.bin").read_bytes() for i in range(7)))

    def test_matched_mix_includes_only_permissively_licensed_filtered_code(self):
        vocab = {word: i for i, word in enumerate([*SPECIAL_TOKENS, "[UNK]", "prose", "web", "math", "code"])}
        tokenizer = Tokenizer(WordLevel(vocab, unk_token="[UNK]"))
        tokenizer.pre_tokenizer = Whitespace()
        plan = {source: [f"{source.name}.parquet"] for source in distill.MATCHED_SOURCES}
        benchmark = "one two three four five six seven eight nine ten eleven twelve thirteen"
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            path = root / "tokenizer.json"
            tokenizer.save(str(path))
            for (source, (file,)), word in zip(plan.items(), ("prose", "web", "math", "code"), strict=True):
                docs = [" ".join([word] * n) for n in range(36, 40)]
                columns = {source.column: docs}
                if source == distill.CODE:
                    columns = {"code": ["not allowed", benchmark, "Answer: three", *docs],
                               "license": ["gpl-3.0", "mit", "bsd-3-clause", *(["apache-2.0"] * len(docs))]}
                pq.write_table(pa.table(columns), root / file)
            with (patch.object(distill, "source_plan", return_value=plan),
                  patch.object(distill, "Decoder", return_value=SimpleNamespace(vocab=len(vocab))),
                  patch.object(distill, "try_to_load_from_cache", side_effect=lambda repo, file, **kw: str(root / file)),
                  patch.object(distill, "load_matcher", return_value=(build_matcher([benchmark]), []))):
                manifest = distill.build(root / "out", path, "matched-test", 40, 1, matched=True)
            self.assertEqual(manifest["distillation"], "matched-token-next-token")
            self.assertEqual([row["tokens"] for row in manifest["sources"]], [14, 20, 4, 2])
            self.assertEqual(manifest["sources"][-1]["documents"],
                             dict(license_excluded=1, seen=6, kept=4, overlap=1, quiz=1))

    def test_source_cutoff_ends_the_document_and_does_not_replay_its_tail(self):
        vocab = {word: i for i, word in enumerate([EOS, "[UNK]", "first", "next", "web", "math"])}
        tokenizer = Tokenizer(WordLevel(vocab, unk_token="[UNK]"))
        tokenizer.pre_tokenizer = Whitespace()
        streams = {
            distill.PROSE: iter(["first " * 23, "next " * 21]),
            distill.WEB: iter(["web " * 13] * 2),
            distill.MATH: iter(["math " * 3] * 2),
        }
        rows = []
        used, total = distill.pack_mix(tokenizer, streams, SimpleNamespace(append=rows.append), 80, 40)
        self.assertEqual((total, list(used.values())), (80, [44, 28, 8]))
        self.assertEqual(rows[0][:22].tolist(), [vocab["first"]] * 21 + [vocab[EOS]])
        self.assertEqual(rows[1][:22].tolist(), [vocab["next"]] * 21 + [vocab[EOS]])
        self.assertEqual(rows[1][22:].tolist(), rows[0][22:].tolist())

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

    def test_cross_source_overlap_survives_one_word_at_sampling_boundary(self):
        tokens = "an ordinary passage about rivers and small boats".split() * 8
        for first, second in ((tokens[:-1], tokens), (tokens, tokens[:-1])):
            with self.subTest(first_words=len(first)):
                index = distill.ReplayOverlap()
                self.assertFalse(index.duplicate(distill.PROSE, " ".join(first)))
                self.assertTrue(index.duplicate(distill.WEB, " ".join(second)))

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
            self.assertTrue(all(row["documents"] == dict(seen=11, kept=8, overlap=1, quiz=1, invalid=1)
                                for row in manifest["sources"]))
