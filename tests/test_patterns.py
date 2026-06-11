"""Tests for pattern discovery."""
import sys, os, unittest
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from tests.conftest import make_df
from src.patterns import compute_trend, compute_routine, discover_patterns, MIN_POINTS_FOR_TREND
from src.loader import load_data


class TestComputeTrend(unittest.TestCase):

    def test_declining_trend_detected(self):
        values = list(range(10000, 2000, -250))[:30]
        r = compute_trend("U1", "steps", values)
        self.assertEqual(r.direction, "declining")
        self.assertLess(r.slope, 0)
        self.assertGreater(r.confidence, 0.95)

    def test_improving_trend_detected(self):
        values = [5.0 + i * 0.117 for i in range(30)]
        r = compute_trend("U1", "sleep_hours", values)
        self.assertEqual(r.direction, "increasing")
        self.assertGreater(r.slope, 0)
        self.assertGreater(r.confidence, 0.95)

    def test_flat_series_low_confidence(self):
        r = compute_trend("U1", "steps", [8000.0] * 30)
        # Flat series → slope=0, no valid p-value → confidence should be 0
        self.assertEqual(r.confidence, 0.0)

    def test_insufficient_data(self):
        r = compute_trend("U1", "steps", [8000.0] * 3)
        self.assertTrue(r.insufficient_data)
        self.assertIsNone(r.slope)
        self.assertEqual(r.confidence, 0.0)
        self.assertIsNotNone(r.abstain_reason)

    def test_at_min_threshold_not_insufficient(self):
        r = compute_trend("U1", "steps", list(range(MIN_POINTS_FOR_TREND)))
        self.assertFalse(r.insufficient_data)

    def test_delta_pct_negative_for_decline(self):
        values = list(range(10000, 2000, -250))[:30]
        r = compute_trend("U1", "steps", values)
        self.assertLess(r.delta_pct, 0)

    def test_user_id_preserved(self):
        r = compute_trend("U3", "steps", [5000.0] * 20)
        self.assertEqual(r.user_id, "U3")


class TestComputeRoutine(unittest.TestCase):

    def test_flat_is_consistent(self):
        r = compute_routine("U1", "steps", [8000.0] * 30)
        self.assertEqual(r.cv, 0.0)
        self.assertTrue(r.is_consistent)

    def test_variable_not_consistent(self):
        values = [1000 if i % 2 == 0 else 10000 for i in range(30)]
        r = compute_routine("U1", "steps", values)
        self.assertFalse(r.is_consistent)

    def test_cv_non_negative(self):
        r = compute_routine("U1", "steps", list(range(1, 31)))
        self.assertGreaterEqual(r.cv, 0)


class TestDiscoverPatterns(unittest.TestCase):

    def setUp(self):
        self.real_df = load_data("data/behavioral_data.csv")

    def test_returns_correct_keys(self):
        out = discover_patterns(self.real_df)
        self.assertIn("trends", out)
        self.assertIn("routines", out)

    def test_count_25_each(self):
        out = discover_patterns(self.real_df)
        self.assertEqual(len(out["trends"]), 25)
        self.assertEqual(len(out["routines"]), 25)

    def test_all_users_present(self):
        out = discover_patterns(self.real_df)
        users = {t.user_id for t in out["trends"]}
        self.assertEqual(users, {"U1", "U2", "U3", "U4", "U5"})


if __name__ == "__main__":
    unittest.main()
