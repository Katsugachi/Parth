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
from parth.train.chat import SFT, TARGET, chat_tokens
from scripts.build_sft_data import ADDITIONAL_MATH, examples, training_row
from scripts.chain_kaggle_pretrain import run as run_chain
from scripts.manual_chat import reply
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
