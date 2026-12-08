import unittest
from pathlib import Path

from scripts.run_leaderboard_eval import default_output_dir


class EvalOutputDirTest(unittest.TestCase):
    def test_full_and_limited_runs_have_separate_paths(self):
        checkpoint = "HuggingFaceTB/SmolLM2-135M"
        full = default_output_dir(checkpoint, None)
        self.assertEqual(full.name, "full")
        self.assertEqual(default_output_dir(checkpoint, 8), full.with_name("limit-8"))
        self.assertEqual(default_output_dir(checkpoint, 16), full.with_name("limit-16"))
        self.assertEqual(full.parent.parent, Path("results/open-slm"))

    def test_checkpoint_slug_is_safe_and_similar_names_do_not_collide(self):
        with_slash = default_output_dir("org/model", None)
        self.assertNotEqual(with_slash, default_output_dir("org-model", None))
        self.assertEqual(default_output_dir("../../model", None).parent.parent, with_slash.parent.parent)

    def test_precision_runs_have_separate_paths(self):
        for limit, scope in ((None, "full"), (8, "limit-8")):
            with self.subTest(limit=limit):
                fp32 = default_output_dir("org/model", limit, "float32")
                fp16 = default_output_dir("org/model", limit, "float16")
                self.assertEqual(fp32.name, scope)
                self.assertEqual(fp16, fp32.with_name(f"{scope}-float16"))
