"""Tests for Role D (RQ3) features and evaluation in src/prediction_model.py.

Run with the team command:  python -m unittest discover -s tests -v
"""
import random
import unittest
from datetime import datetime, timedelta

import numpy as np
import pandas as pd

from src import prediction_model as pm
from src import prediction_setup as ps
from src.pattern_counts import brute_force_counts


def make(rows):
    """Encoded edge table from (src, dst, timestamp, sign) rows."""
    df = pd.DataFrame(rows, columns=["src", "dst", "ts", "sign"])
    df["ts"] = pd.to_datetime(df["ts"])
    return ps.encode(df.sort_values("ts", kind="stable").reset_index(drop=True))


class PatternFlagTests(unittest.TestCase):
    def test_flag_totals_equal_brute_force_distinct_followups(self):
        rng = random.Random(7)
        nodes = "ABCDEF"
        start = datetime(2014, 1, 1)
        for _ in range(5):
            rows = []
            for _ in range(60):
                u, v = rng.sample(nodes, 2)
                t = start + timedelta(hours=rng.randrange(0, 24 * 20))  # ties happen
                rows.append((u, v, t, -1 if rng.random() < 0.7 else 1))
            e = make(rows)
            flags = pm.pattern_flags(e)
            neg = [(s, d, t) for s, d, t, g in rows if g == -1]
            expected = brute_force_counts(neg, [7])[7]
            for p in pm.PATTERNS:
                self.assertEqual(int(flags[p].sum()), expected[p]["distinct_followups"], p)

    def test_equal_timestamps_are_not_follow_ups(self):
        e = make([("a", "b", "2014-01-01", -1), ("b", "a", "2014-01-01", -1)])
        self.assertFalse(pm.pattern_flags(e)["reciprocal"].any())

    def test_window_lower_bound_is_inclusive(self):
        e = make([("a", "b", "2014-01-01", -1), ("a", "b", "2014-01-08", -1),
                  ("a", "b", "2014-01-16", -1)])  # 7 days: follow-up; 8 days: not
        self.assertEqual(list(pm.pattern_flags(e)["repeated"]), [False, True, False])


class WeekFeatureTests(unittest.TestCase):
    def setUp(self):
        rows = [("a", "b", "2014-03-01", 1), ("a", "c", "2014-03-02", 1), ("c", "b", "2014-03-03", -1),
                ("b", "a", "2014-03-28", -1), ("a", "b", "2014-03-30", -1),
                ("a", "b", "2014-04-02", -1),   # label for (a, b) at T = 2014-04-01
                ("d", "a", "2014-04-03", 1)]    # future: must not create a candidate
        self.e = make(rows)
        self.T = pd.Timestamp("2014-04-01")
        flags = pm.pattern_flags(self.e)
        self.x, self.y, cand = pm.week_features(self.e, flags, self.T, self.e.attrs["n_nodes"])
        names = pd.unique(np.concatenate([self.e["src"].to_numpy(), self.e["dst"].to_numpy()]))
        n = self.e.attrs["n_nodes"]
        self.pairs = [(names[k // n], names[k % n]) for k in cand]

    def row(self, u, v):
        return self.x.iloc[self.pairs.index((u, v))]

    def test_candidates_and_label(self):
        self.assertNotIn(("d", "a"), self.pairs)
        self.assertTrue(self.y[self.pairs.index(("a", "b"))])
        self.assertEqual(int(self.y.sum()), 1)

    def test_pair_counts_and_neighbourhood_scores(self):
        r = self.row("a", "b")
        self.assertEqual((r["past_uv"], r["past_vu"], r["neg_uv"], r["neg_vu"]), (2, 1, 1, 1))
        self.assertEqual(r["common_neighbours"], 1)            # c is linked to both
        self.assertAlmostEqual(r["jaccard"], 1 / 3, places=5)  # {b,c} | {a,c} minus each other
        self.assertEqual(r["pref_attachment"], 4)              # degree 2 x degree 2
        self.assertAlmostEqual(r["adamic_adar"], 1 / np.log(2), places=5)

    def test_activity_windows(self):
        r = self.row("a", "b")
        self.assertEqual(r["u_out_7d"], 1)       # a->b on 03-30
        self.assertEqual(r["u_out_90d"], 3)
        self.assertEqual(r["v_neg_out_7d"], 1)   # b->a on 03-28

    def test_pattern_features(self):
        # a->b on 03-30 is a reciprocal follow-up of b->a on 03-28, sent by a, received by b
        self.assertEqual(self.row("a", "b")["u_reciprocal_sent"], 1)
        self.assertEqual(self.row("a", "b")["v_reciprocal_recv"], 1)
        self.assertEqual(self.row("b", "a")["u_reciprocal_recv"], 1)


class EvaluationTests(unittest.TestCase):
    def test_precision_at_k_is_averaged_over_weeks(self):
        df = pd.DataFrame({"week": [0, 0, 0, 1, 1, 1], "y": [1, 0, 0, 0, 0, 1]})
        score = np.array([3, 2, 1, 3, 2, 1], dtype=float)
        self.assertAlmostEqual(pm.precision_at_k(df, score, k=1), 0.5)
        self.assertAlmostEqual(pm.precision_at_k(df, score, k=3), 1 / 3)

    def test_transform_is_log1p(self):
        x = pd.DataFrame({"a": [0.0, np.e - 1]})
        np.testing.assert_allclose(pm.transform(x).ravel(), [0.0, 1.0])


if __name__ == "__main__":
    unittest.main()
