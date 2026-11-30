import unittest

from parth.eval.scoring import leaderboard_scores


class LeaderboardScoresTest(unittest.TestCase):
    def test_published_smollm2_scores(self):
        scores = leaderboard_scores({
            "arc_easy": 68.48, "arc_challenge": 38.31, "hellaswag": 56.3,
            "piqa": 71.6, "arithmark3": 59.6, "arithmark2": 100,
        })
        self.assertAlmostEqual(scores["intelligence_index"], 41.85753424657534)
        self.assertAlmostEqual(scores["avg"], 60.22375)

    def test_missing_scores_and_below_chance(self):
        scores = leaderboard_scores({"arc_challenge": 10, "piqa": 40, "arithmark3": None})
        self.assertEqual(scores, {"intelligence_index": -20, "avg": 25})
        self.assertEqual(leaderboard_scores({"arithmark3": 0, "arithmark2": 100}),
                         {"intelligence_index": None, "avg": None})
