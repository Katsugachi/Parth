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
