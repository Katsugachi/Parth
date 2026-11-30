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
