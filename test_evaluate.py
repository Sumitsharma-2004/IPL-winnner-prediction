import unittest

import numpy as np
import pandas as pd

from evaluate import (FEATURES, backtest, compare, completed_matches, load_standings,
                      season_splits, validate)


class EvaluationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.teams = load_standings()

    def test_years_are_strictly_separated(self):
        splits = list(season_splits(self.teams))
        self.assertEqual([test.season.iloc[0] for _, test in splits], list(range(2012, 2024)))
        self.assertFalse(set(FEATURES) & {"winner_flag", "name", "season", "rank"})
        for train, test in splits:
            self.assertLess(train.season.max(), test.season.min())
            self.assertEqual(test.season.nunique(), 1)
            self.assertEqual(len(test), (self.teams.season == test.season.iloc[0]).sum())

    def test_invalid_inputs(self):
        for column, bad in [("winner_flag", 0), ("rank", 2), ("matcheswon", -1),
                            ("matchesplayed", 999), ("nrr", np.inf)]:
            frame = self.teams.copy()
            frame.loc[0, column] = bad  # First row is the 2008 champion.
            with self.subTest(column=column), self.assertRaises(ValueError):
                validate(frame)
        with self.assertRaises(ValueError):
            validate(pd.concat([self.teams, self.teams.iloc[[0]]]))
        with self.assertRaises(ValueError):
            backtest(self.teams[self.teams.season < 2012])

    def test_picks_are_reproducible(self):
        results = backtest(self.teams)
        pd.testing.assert_frame_equal(results, backtest(self.teams.sample(frac=1, random_state=9)))
        pd.testing.assert_frame_equal(results, pd.read_csv("backtest.csv"))
        for pick, rank in [("model_pick", "model_rank"), ("league_leader", "league_rank")]:
            self.assertTrue((results[pick].eq(results.champion) == results[rank].eq(1)).all())

    def test_metrics_count_seasons(self):
        scores = compare(pd.DataFrame({"model_rank": [1, 2, 4], "league_rank": [3, 1, 1]}))
        self.assertEqual(scores["Random forest"].tolist(), [1, 2])
        self.assertEqual(scores["League order"].tolist(), [2, 3])

    def test_abandoned_matches_are_excluded(self):
        matches = completed_matches()
        self.assertEqual(len(matches), 71)
        self.assertFalse(matches.winner.eq("Abandoned").any())
        self.assertFalse(matches.toss_winner.eq("No Toss").any())


if __name__ == "__main__":
    unittest.main()
