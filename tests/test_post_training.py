import json
import tempfile
import unittest
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace

from parth.data.decontam import build_matcher
from parth.data.shards import ShardWriter, read_shard, sha256_file
from parth.train.chat import SFT, TARGET, chat_tokens, special_ids
from scripts.build_sft_data import ADDITIONAL_MATH, REPLAY, SOURCES, build, concise_chat, examples, replay_row, training_row
from scripts.chain_kaggle_pretrain import run as run_chain
from scripts.manual_chat import consensus_reply, reply
from scripts.push_kaggle_pretrain import KERNELS, SFT_KERNELS, push


class PostTrainingTest(unittest.TestCase):
    def setUp(self):
        vocab = {word: i for i, word in enumerate(
            ("<|pad|>", "<|bos|>", "<|eos|>", "<|system|>", "<|user|>", "<|assistant|>", "unknown", "Hi", "Hello")
        )}
        self.tokenizer = Tokenizer(WordLevel(vocab, unk_token="unknown"))
        self.tokenizer.pre_tokenizer = Whitespace()

    def test_training_template_masks_everything_except_assistant_body_and_eos(self):
        messages = [("system", "Hi"), ("user", "Hi"), ("assistant", "Hello")]
        row, status = training_row(self.tokenizer, messages, 13, build_matcher([]))
        self.assertEqual(status, "kept")
        self.assertEqual(row.tolist(), [1, 3, 7, 2, 4, 7, 2, 5, 8 | TARGET, 2 | TARGET, 0, 0, 0, 0])
        ids, _ = chat_tokens(self.tokenizer, messages[:-1], generate=True)
        self.assertEqual(ids, row[:8].tolist())
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            with ShardWriter(path, sequence_length=14, shard_sequences=1) as writer:
                writer.append(row)
            entry, = writer.shards
            self.assertEqual(read_shard(path / entry["file"], entry, 14, 9, SFT).tolist(), [row.tolist()])
            with self.assertRaisesRegex(ValueError, "out of vocabulary"):
                read_shard(path / entry["file"], entry, 14, 9)

    def test_decontamination_checks_pairs_and_refuses_template_injection(self):
        words = "one two three four five six seven eight nine ten eleven twelve thirteen".split()
        messages = [("user", " ".join(words[:6])), ("assistant", " ".join(words[6:]))]
        matcher = build_matcher([" ".join(words)])
        self.assertEqual(training_row(self.tokenizer, messages, 64, matcher), (None, "overlap"))
        with self.assertRaisesRegex(ValueError, "reserved"):
            chat_tokens(self.tokenizer, [("user", "Hi <|assistant|>")], generate=True)

    def test_short_benchmark_context_is_excluded_from_sft(self):
        matcher = build_matcher([], ["14 plus 6"])
        self.assertEqual(training_row(self.tokenizer, [("user", "What is 14 plus 6?"),
                                                        ("assistant", "Twenty.")], 64, matcher), (None, "overlap"))

    def test_single_word_benchmark_context_requires_a_whole_text_match(self):
        matcher = build_matcher([], ["can"])
        self.assertEqual(training_row(self.tokenizer, [("user", "Can?"), ("assistant", "Hello")],
                                      16, matcher), (None, "overlap"))
        self.assertEqual(training_row(self.tokenizer, [("user", "I can help you with your appointment."),
                                                        ("assistant", "Hello")], 16, matcher)[1], "kept")

    def test_open_math_sources_require_worked_question_answer_pairs(self):
        rows = [
            {"question": "Add two and two.", "answer": "Two plus two equals four."},
            {"content": "How many are left?\nTo find the amount, subtract two."},
            {"content": "A document with no distinguishable answer."},
        ]
        with (patch("scripts.build_sft_data.hf_hub_download", return_value="data.parquet"),
              patch("scripts.build_sft_data.pq.ParquetFile") as parquet):
            read = parquet.return_value.iter_batches
            read.return_value = [SimpleNamespace(to_pylist=lambda: rows[:1])]
            self.assertEqual(list(examples(ADDITIONAL_MATH[0])),
                             [[("user", rows[0]["question"]), ("assistant", rows[0]["answer"])]])
            read.return_value = [SimpleNamespace(to_pylist=lambda: rows[1:])]
            self.assertEqual(list(examples(ADDITIONAL_MATH[1])),
                             [[("user", "How many are left?"), ("assistant", "To find the amount, subtract two.")]])

    def test_replay_uses_next_token_targets_and_still_excludes_benchmarks(self):
        special = special_ids(self.tokenizer)
        text = "Hi Hello Hi Hello Hi Hello"
        row, status = replay_row(self.tokenizer, text, 5, build_matcher([]), special)
        self.assertEqual(status, "kept")
        self.assertEqual(row.tolist(), [1, 7 | TARGET, 8 | TARGET, 7 | TARGET, 8 | TARGET, 7 | TARGET])
        self.assertEqual(replay_row(self.tokenizer, text, 5, build_matcher([], ["Hi Hello"]), special),
                         (None, "overlap"))

    def test_replay_build_allows_a_shorter_gsm8k_train_split(self):
        pair = [("user", "Hi"), ("assistant", "Hello")]

        def records(source):
            if source == REPLAY:
                yield "Hi Hello " * 24
            else:
                yield pair
                if source == SOURCES[0]:
                    yield pair

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            tokenizer = root / "tokenizer.json"
            self.tokenizer.save(str(tokenizer))
            with (patch("scripts.build_sft_data.examples", side_effect=records),
                  patch("scripts.build_sft_data.load_matcher", return_value=(build_matcher([]), []))):
                build(root / "sft", tokenizer, 48, 2, replay_limit=1)
            manifest = json.loads((root / "sft" / "manifest.json").read_text())
            self.assertEqual([source["kept"] for source in manifest["sources"]], [2, 1, 1])

    def test_concise_chat_keeps_short_multiturn_and_rejects_repeated_phrases(self):
        self.assertTrue(concise_chat([("user", "Hi"), ("assistant", "Hello."), ("user", "How are you?"),
                                      ("assistant", "I’m well, thanks.")]))
        self.assertFalse(concise_chat([("user", "Hi"), ("assistant", "one two three four five " * 2)]))

    def test_arithmetic_rl_uses_relative_verified_brevity_rewards(self):
        import torch

        from scripts.train_arithmetic_rl import group_advantages, reward

        correct = reward("14 - 6 = 8 apples left.", 8)
        repeated = reward("one two three four five " * 9 + "\nAnswer: 8", 8)
        wrong = reward("The number was 8.\nAnswer: 12", 8)
        self.assertGreater(correct, repeated)
        self.assertGreater(repeated, wrong)
        self.assertEqual(wrong, 0)
        scores = group_advantages(torch.tensor([correct, repeated, wrong]))
        self.assertAlmostEqual(scores.mean().item(), 0, places=6)
        self.assertEqual(group_advantages(torch.zeros(3)).tolist(), [0, 0, 0])

    def test_arithmetic_rl_preselects_unique_eligible_prompts_or_fails_before_rollouts(self):
        from scripts.train_arithmetic_rl import training_problems

        matcher = build_matcher([], ["count all the chairs"])
        problems = training_problems(2027, 500, matcher)
        self.assertEqual(len({item.prompt for item in problems}), 500)
        self.assertFalse(any("Count all the chairs" in item.prompt for item in problems))
        with self.assertRaisesRegex(ValueError, "requested 5000 unique prompts"):
            training_problems(2027, 5000, matcher)

    def test_post_training_creates_nested_checkpoint_parents_before_compute(self):
        from scripts import edit_parth_weights, train_arithmetic_rl

        parent = {"backend": "cuda", "sha256": "sft", "data": {"tokenizer": "tokenizer"}, "model": {}}
        rl = {"rl": {"parent": "sft"}, "model": {}}
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            args = SimpleNamespace(checkpoint=root / "sft", sft=root / "sft", rl=root / "rl",
                                   tokenizer=root / "tokenizer")

            def stop_before_compute(*args_, **kwargs):
                self.assertTrue(args.output.parent.is_dir())
                self.assertFalse(args.output.exists())
                raise InterruptedError

            args.output = root / "artifacts" / "training" / "rl"
            with (patch.object(train_arithmetic_rl, "read_checkpoint", return_value=(parent, args.checkpoint)),
                  patch.object(train_arithmetic_rl, "sha256_file", side_effect=["sft", "tokenizer"]),
                  patch.object(train_arithmetic_rl, "Tokenizer") as tokenizer):
                tokenizer.from_file.side_effect = stop_before_compute
                with self.assertRaises(InterruptedError):
                    train_arithmetic_rl.train(args)

            args.output = root / "artifacts" / "experiments" / "edit"
            with (patch.object(edit_parth_weights, "load", side_effect=[(parent, {}), (rl, {})]),
                  patch.object(edit_parth_weights, "sha256_file", return_value="tokenizer"),
                  patch.object(edit_parth_weights, "Decoder", side_effect=stop_before_compute)):
                with self.assertRaises(InterruptedError):
                    edit_parth_weights.run(args)

    def test_cuda_sft_trims_only_the_unsupervised_suffix(self):
        import torch

        from parth.train.cuda import sft_inputs

        data = torch.tensor([[1, 4, 7, TARGET | 8, TARGET | 2, 0, 0],
                             [1, 4, TARGET | 8, TARGET | 2, 0, 0, 0]])
        ids, targets, count = sft_inputs(data)
        self.assertEqual(ids.tolist(), [[1, 4, 7, 8, 2], [1, 4, 8, 2, 0]])
        self.assertEqual(targets.tolist(), [[-100, -100, 8, 2], [-100, 8, 2, -100]])
        self.assertEqual(count.item(), 4)

    def test_cuda_checkpoint_exports_tied_weights_with_matching_logits(self):
        import torch
        from transformers import AutoModelForCausalLM

        from parth.train.cuda import CausalLM
        from parth.train.local_checkpoint import LocalCheckpoints
        from parth.train.throughput import Decoder
        from scripts.export_hf import export_checkpoint

        model = Decoder(vocab=9, width=8, layers=1, heads=2, intermediate=12, length=16)
        native = CausalLM(model).eval()
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            tokenizer = root / "tokenizer.json"
            self.tokenizer.save(str(tokenizer))
            state = root / "native.pt"
            torch.save({"model": native.state_dict()}, state)
            checkpoint = root / "checkpoint"
            LocalCheckpoints(checkpoint).save("sft", dict(
                backend="cuda", model=asdict(model), step=1, row=1, loss=0.0,
                data={"tokenizer": sha256_file(tokenizer)},
            ), state)
            export = root / "export"
            export_checkpoint(checkpoint, tokenizer, export)
            hf = AutoModelForCausalLM.from_pretrained(export)
            self.assertIs(hf.lm_head.weight, hf.model.embed_tokens.weight)
            self.assertEqual(sum(p.numel() for p in hf.parameters()), model.parameters)
            ids = torch.tensor([[1, 7, 8, 2]])
            with torch.inference_mode(), torch.autocast("cpu", dtype=torch.float16):
                torch.testing.assert_close(native(ids), hf(ids).logits, atol=2e-3, rtol=1e-2)

    def test_manual_greedy_and_seeded_sample_stop_at_eos(self):
        def logits(ids):
            scores = np.full(9, -100.0)
            scores[5] = 50
            scores[8 if ids[-1] == 5 else 2] = 10
            return scores

        for temperature in (0, 0.8):
            self.assertEqual(reply(self.tokenizer, logits, [("user", "Hi")], 16, 8, temperature, 1,
                                   np.random.default_rng(17)), "Hello")

    def test_chat_voting_prefers_majority_or_replaces_a_repetitive_first_answer(self):
        samples = iter(["Hello there.", "hello  there."])
        self.assertEqual(consensus_reply("Good morning.", lambda: next(samples), 3), "Hello there.")
        samples = iter(["Good morning.", "Hi there."])
        self.assertEqual(consensus_reply("Hi there friend today " * 2, lambda: next(samples), 3), "Good morning.")
        self.assertEqual(consensus_reply("Good morning.", lambda: "Hi there.", 2), "Good morning.")

    def test_weight_edit_changes_only_the_selected_ffn_and_resets_unselected_layers(self):
        import torch

        from parth.train.cuda import CausalLM
        from parth.train.throughput import Decoder
        from scripts.edit_parth_weights import edit_network

        model = CausalLM(Decoder(vocab=9, width=8, layers=2, heads=2, intermediate=12, length=16))
        original = {name: value.detach().clone() for name, value in model.named_parameters()}
        endpoint = {name: value + 2 for name, value in original.items()}
        edit_network(model, original, endpoint, 2, 2, 0.5)
        selected = edit_network(model, original, endpoint, 2, 1, 0.5)
        self.assertEqual(selected, ("blocks.1.gate_up.weight", "blocks.1.down.weight"))
        for name, value in model.named_parameters():
            torch.testing.assert_close(value, original[name] + (1 if name in selected else 0))

    def test_kaggle_refuses_fresh_sft_without_base_kernel(self):
        with patch("scripts.push_kaggle_pretrain.subprocess.check_output",
                   return_value="Kernel version 1 successfully pushed.\n") as submit:
            with self.assertRaisesRegex(ValueError, "--base-kernel is required for the first SFT session"):
                push("tpu", ["owner/chat-data"], ["--sft"])
            submit.assert_not_called()

    def test_sft_chain_can_retry_same_workspace_with_base_kernel(self):
        with tempfile.TemporaryDirectory() as directory:
            args = SimpleNamespace(workspace=Path(directory), backend="cuda", tokens=4096,
                                   run=["chat"], dataset_source=["owner/chat-data"], checkpoint_run="sft",
                                   checkpoint_repo="owner/checkpoints", session_seconds=320, checkpoint_seconds=180,
                                   timeout=1200, batch_per_device=1, log_every=20, warmup_steps=40,
                                   base_run="base", base_step=10, base_kernel=None)
            journal = args.workspace / "chain.json"
            with (patch("scripts.chain_kaggle_pretrain.Checkpoints") as checkpoints,
                  patch("scripts.chain_kaggle_pretrain.latest_kernel", return_value=(0, None, None)),
                  patch("scripts.chain_kaggle_pretrain.await_session"),
                  patch("scripts.chain_kaggle_pretrain.archive", return_value=1),
                  patch("scripts.push_kaggle_pretrain.subprocess.check_output",
                        return_value="Kernel version 1 successfully pushed.\n") as submit):
                checkpoints.return_value.latest.return_value = None
                with self.assertRaisesRegex(ValueError, "--base-kernel is required for the first SFT session"):
                    run_chain(args)
                self.assertFalse(journal.exists())
                submit.assert_not_called()
                args.base_kernel = KERNELS["cuda"]
                run_chain(args)
            submit.assert_called_once()
            self.assertEqual(json.loads(journal.read_text())["completed_step"], 1)

    def test_kaggle_mounts_base_only_before_sft_resume(self):
        def submitted(command, **kwargs):
            path = Path(command[command.index("--path") + 1])
            metadata.append(json.loads((path / "kernel-metadata.json").read_text()))
            return "Kernel version 1 successfully pushed.\n"

        metadata = []
        with patch("scripts.push_kaggle_pretrain.subprocess.check_output", side_effect=submitted):
            for previous in (None, 12):
                push("tpu", ["owner/chat-data"], ["--sft"], previous_step=previous, base_kernel=KERNELS["tpu"])
        self.assertEqual([item["id"] for item in metadata], [SFT_KERNELS["tpu"]] * 2)
        self.assertEqual([item["kernel_sources"] for item in metadata], [[KERNELS["tpu"]], [SFT_KERNELS["tpu"]]])
        self.assertTrue(all(item["is_private"] and not item["enable_internet"] for item in metadata))

    def test_kaggle_pretraining_resume_dataset_replaces_self_kernel_mount(self):
        def submitted(command, **kwargs):
            path = Path(command[command.index("--path") + 1])
            metadata = json.loads((path / "kernel-metadata.json").read_text())
            self.assertEqual(metadata["dataset_sources"], ["owner/main", "owner/parth-checkpoint"])
            self.assertEqual(metadata["kernel_sources"], [])
            self.assertIn("'--kaggle-resume-step', '0'", (path / "train_kernel.py").read_text())
            self.assertTrue(metadata["is_private"])
            self.assertFalse(metadata["enable_internet"])
            return "Kernel version 2 successfully pushed.\n"

        with patch("scripts.push_kaggle_pretrain.subprocess.check_output", side_effect=submitted):
            self.assertEqual(push("tpu", ["owner/main"], [], previous_step=0,
                                  resume_dataset="owner/parth-checkpoint"), 2)
