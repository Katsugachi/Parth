import gzip
import json
import re
import tempfile
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace

from parth.train.chat import chat_tokens
from scripts import manual_chat, train_numerical_transfer as pilot
from scripts import train_choice_curriculum as curriculum


class NumericalTransferTest(unittest.TestCase):
    def test_replay_builders_reject_input_aliases_before_writing(self):
        with tempfile.TemporaryDirectory() as directory:
            replay = Path(directory) / "input.json"
            replay.write_text("original")
            alias = replay.with_name("alias.json")
            alias.symlink_to(replay)
            for build in (curriculum.prepare_followup, curriculum.prepare_reading,
                          curriculum.prepare_procedure, curriculum.prepare_combined):
                with self.subTest(builder=build.__name__), self.assertRaisesRegex(ValueError, "input curriculum"):
                    build(SimpleNamespace(output=alias, replay=replay,
                                          curricula=[replay.with_name("another.json"), replay]))
            self.assertEqual(replay.read_text(), "original")

    def test_combined_deduplicates_replay_and_only_supervises_clean_assistant_targets(self):
        def pair(prefix):
            return [[prefix, 4], [prefix, 5]], 1, [1, 2], 1

        base = dict(excluded=["pinned"], dev={"probe": [pair(2)]})
        first = dict(base, train=[pair(1), pair(2)])
        second = dict(base, train=[pair(1), pair(3)])
        assistant = [(False, pair(1)), (False, pair(2)), (True, pair(6)), (False, pair(1))]
        result = curriculum.combine_curricula([first, second], assistant, curriculum.random.Random(0), 1)
        self.assertCountEqual(result["train"], [pair(1), pair(3), ([[1, 5]], 1, [2], 0)])
        self.assertEqual(result["dev"], base["dev"])

    def test_wiqa_holds_out_normalized_passages_across_graphs_and_uses_labeled_choice(self):
        rows = [{"question_para_step": ["First step.", "", "Second step."], "metadata_graph_id": "144",
                 "question_stem": "What changes?", "choices": {"text": ["more", "less", "no effect"],
                                                                "label": ["A", "B", "C"]},
                 "answer_label_as_choice": "B"}]
        rows.append(dict(rows[0], question_para_step=[" first step ", "SECOND STEP!"],
                         metadata_graph_id="145", question_stem="What happens?"))
        parquet = SimpleNamespace(iter_batches=lambda: [SimpleNamespace(to_pylist=lambda: rows)])
        first, second = curriculum.wiqa_examples(parquet)
        self.assertEqual(first, ("First step.\nSecond step.", "First step.\nSecond step.\nQuestion: What changes?\nAnswer:",
                                 ["more", "less", "no effect"], 1))
        self.assertEqual(curriculum.group_key(first[0]), curriculum.group_key(second[0]))
        with (patch.object(curriculum, "contains_overlap", return_value=False),
              patch.object(curriculum, "encode", side_effect=lambda _, prompt, *args: prompt)):
            accepted = list(curriculum.accepted(None, None, [first, second], set()))
        self.assertEqual(len(accepted), 2)
        self.assertEqual(accepted[0][0], accepted[1][0])

    def test_race_uses_article_as_the_holdout_group_and_decodes_answer_letters(self):
        rows = [{"article": "Shared article.", "question": "What happened?", "options": ["a", "b", "c", "d"],
                 "answer": "D"}]
        parquet = SimpleNamespace(iter_batches=lambda: [SimpleNamespace(to_pylist=lambda: rows)])
        self.assertEqual(list(curriculum.race_examples(parquet)),
                         [("Shared article.", "Shared article.\nQuestion: What happened?\nAnswer:",
                           ["a", "b", "c", "d"], 3)])

    def test_helpful_pairs_use_native_assistant_targets_and_exclude_chat_probes(self):
        specials = ["<|bos|>", "<|eos|>", "<|pad|>", "<|system|>", "<|user|>", "<|assistant|>", "[UNK]"]
        tokens = [*specials, "hello", "answer", "other"]
        tokenizer = Tokenizer(WordLevel({token: i for i, token in enumerate(tokens)}, unk_token="[UNK]"))
        tokenizer.pre_tokenizer = Whitespace()
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "helpful.jsonl.gz"
            with gzip.open(path, "wt", encoding="utf-8") as stream:
                for prompt in ("hello", manual_chat.PROMPTS[0]):
                    prefix = f"\n\nHuman: {prompt}\n\nAssistant: "
                    print(json.dumps(dict(chosen=prefix + "answer", rejected=prefix + "other")), file=stream)
            with (patch.object(curriculum, "hf_hub_download", return_value=path),
                  patch.object(curriculum, "contains_overlap", return_value=False)):
                (_, (rows, start, _, label)), = list(curriculum.helpful_examples(tokenizer, None, curriculum.random.Random(1)))
        messages = [("system", "You are Parth, a helpful chat assistant."), ("user", "hello")]
        prefix, _ = chat_tokens(tokenizer, messages, generate=True)
        gold, _ = chat_tokens(tokenizer, [*messages, ("assistant", "answer")])
        self.assertEqual(start, len(prefix))
        self.assertEqual(rows[label], gold)
        self.assertTrue(all(row[:start] == prefix for row in rows))

    def test_choice_curriculum_keeps_shared_contexts_on_one_side_of_holdout(self):
        contexts = ["Shared story.", "Different setting.", "A third passage."]
        source = [(context, f"{context} Question {i}", ["yes", "no"], 0)
                  for context in contexts for i in range(2)]
        candidates = [*source, source[0], ("OTHER", "blocked prompt", ["yes", "no"], 0)]
        with (patch.object(curriculum, "contains_overlap", side_effect=lambda _, text: "blocked" in text),
              patch.object(curriculum, "encode", side_effect=lambda _, prompt, *args: prompt)):
            rows = list(curriculum.accepted(None, object(), candidates, set()))
        self.assertEqual(len(rows), len(source))
        for i, context in enumerate(contexts):
            held_out = curriculum.holdout(curriculum.group_key(context))
            self.assertEqual([item[0] for item in rows[2 * i:2 * i + 2]], [held_out] * 2)
        with patch.object(curriculum, "DEV", 2):
            self.assertEqual(curriculum.split_fresh([(False, "a"), (True, "x"), (False, "b"), (True, "y")], 1),
                             (["a"], ["b"], ["x", "y"]))

    def test_splits_are_disjoint_filtered_and_use_answer_token_lengths(self):
        prompts = []

        def encode(tokenizer, prompt, choices, label, max_length):
            a, op, b = re.search(r"(\d+) ([+*-]) (\d+)", prompt).groups()
            self.assertNotEqual(a, "123")
            self.assertEqual(int(choices[label]), pilot.OPS[op](int(a), int(b)))
            prompts.append((int(a), op, int(b), prompt))
            return [[1, *map(int, str(abs(int(choice))))] for choice in choices], 1, [0] * 4, label

        with (patch.object(pilot, "encode", side_effect=encode),
              patch.object(pilot, "contains_overlap", side_effect=lambda _, text: "123 " in text)):
            splits = pilot.prepare(None, object())
            original = prompts.copy()
            prompts.clear()
            self.assertEqual(pilot.prepare(None, object()), splits)
            self.assertEqual(prompts, original)

        self.assertEqual(len({row[:3] for row in prompts}), 1536)
        self.assertEqual([len(examples) for examples in splits.values()], [1024, 128, 128, 128, 128])
        self.assertTrue(all(op != "*" and a < 500 and not text.startswith("Give the integer")
                            for a, op, _, text in prompts[:1024]))
        self.assertTrue(all(op == "*" for _, op, _, _ in prompts[1152:1280]))
        self.assertTrue(all(a >= 600 for a, _, _, _ in prompts[1280:1408]))
        self.assertTrue(all(text.startswith("Give the integer") for _, _, _, text in prompts[1408:]))
        for examples in splits.values():
            for rows, start, lengths, _ in examples:
                self.assertEqual(lengths, [len(row) - start for row in rows])

    def test_hf_chat_uses_same_fixed_prompts_and_decoding_settings(self):
        output = StringIO()
        with (patch("sys.argv", ["manual_chat", "--hf-checkpoint", "export", "--prompts"]),
              patch.object(manual_chat, "load_hf_export", return_value=("tokenizer", 2048, "logits")),
              patch.object(manual_chat, "reply", return_value="answer") as reply,
              redirect_stdout(output)):
            manual_chat.main()

        self.assertEqual([json.loads(line)["prompt"] for line in output.getvalue().splitlines()],
                         list(manual_chat.PROMPTS))
        for prompt, greedy, sampled in zip(manual_chat.PROMPTS, reply.call_args_list[::2],
                                           reply.call_args_list[1::2], strict=True):
            for call, temperature in ((greedy, 0), (sampled, 0.8)):
                messages = [("system", "You are Parth, a helpful chat assistant."), ("user", prompt)]
                self.assertEqual(call.args[:-1], ("tokenizer", "logits", messages, 2048, 96, temperature, 40))
