"""Tests for insight generation and abstention logic."""
import sys, os, unittest
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from tests.conftest import make_df
from src.patterns import discover_patterns
from src.anomalies import detect_anomalies
from src.insights import (
    generate_insights, insights_from_anomaly_clusters,
    MIN_CONFIDENCE, MIN_DELTA_PCT,
)
from src.loader import load_data


def _run(df):
    p = discover_patterns(df)
    a = detect_anomalies(df)
    return generate_insights(p["trends"], p["routines"], a)


class TestAbstention(unittest.TestCase):

    def test_abstains_short_data(self):
        df = make_df("U1", n=3)
        insights = _run(df)
        trend_insights = [i for i in insights if i.insight_type == "trend"]
        self.assertEqual(len(trend_insights), 0)

    def test_abstain_has_reason(self):
        df = make_df("U1", n=3)
        insights = _run(df)
        abstentions = [i for i in insights if i.insight_type == "abstain"]
        self.assertGreater(len(abstentions), 0)
        for a in abstentions:
            self.assertIsNotNone(a.abstain_reason)
            self.assertGreater(len(a.abstain_reason), 0)

    def test_flat_series_no_trend_insight(self):
        df = make_df("U1")   # flat → p≈1 → confidence≈0 → abstain
        insights = _run(df)
        trend_claims = [i for i in insights if i.insight_type == "trend"]
        self.assertEqual(len(trend_claims), 0)


class TestRealInsights(unittest.TestCase):

    def test_declining_steps_insight(self):
        steps = list(range(10000, 2000, -250))[:30]
        df = make_df("U1", steps=steps)
        insights = _run(df)
        step_trends = [i for i in insights if i.insight_type == "trend" and i.metric == "steps"]
        self.assertEqual(len(step_trends), 1)
        self.assertEqual(step_trends[0].direction, "declining")
        self.assertGreaterEqual(step_trends[0].confidence, MIN_CONFIDENCE)

    def test_improving_sleep_insight(self):
        sleep = [5.0 + i * 0.117 for i in range(30)]
        df = make_df("U1", sleep=sleep)
        insights = _run(df)
        sleep_trends = [i for i in insights if i.insight_type == "trend" and i.metric == "sleep_hours"]
        self.assertEqual(len(sleep_trends), 1)
        self.assertEqual(sleep_trends[0].direction, "increasing")


class TestInsightStructure(unittest.TestCase):

    def setUp(self):
        self.real_df = load_data("data/behavioral_data.csv")
        self.insights = _run(self.real_df)

    def test_real_insights_have_evidence(self):
        real = [i for i in self.insights if i.insight_type != "abstain"]
        for ins in real:
            self.assertGreater(len(ins.evidence), 10, f"Missing evidence: {ins}")

    def test_confidence_in_range(self):
        real = [i for i in self.insights if i.insight_type != "abstain"]
        for ins in real:
            self.assertGreaterEqual(ins.confidence, 0.0)
            self.assertLessEqual(ins.confidence, 1.0)

    def test_sorted_by_confidence_desc(self):
        real = [i for i in self.insights if i.insight_type != "abstain"]
        confidences = [i.confidence for i in real]
        self.assertEqual(confidences, sorted(confidences, reverse=True))

    def test_abstentions_come_last(self):
        types = [i.insight_type for i in self.insights]
        seen_abstain = False
        for t in types:
            if t == "abstain":
                seen_abstain = True
            elif seen_abstain:
                self.fail(f"Non-abstain insight '{t}' after abstention")

    def test_all_users_covered(self):
        users = {i.user_id for i in self.insights}
        self.assertEqual(users, {"U1", "U2", "U3", "U4", "U5"})

    def test_end_to_end_no_error(self):
        self.assertIsInstance(self.insights, list)
        self.assertGreater(len(self.insights), 0)


class TestAnomalyCluster(unittest.TestCase):

    def test_cluster_detected_multiple_anomalies(self):
        steps = [8000] * 30
        steps[5] = 100; steps[15] = 25000; steps[25] = 200
        df = make_df("U1", steps=steps)
        anomalies = detect_anomalies(df)
        clusters = insights_from_anomaly_clusters(anomalies)
        step_clusters = [c for c in clusters if c.metric == "steps"]
        self.assertGreaterEqual(len(step_clusters), 1)

    def test_no_cluster_single_anomaly(self):
        steps = [8000] * 29 + [100]
        df = make_df("U1", steps=steps)
        anomalies = detect_anomalies(df)
        step_anomalies = [a for a in anomalies if a.metric == "steps"]
        self.assertEqual(len(step_anomalies), 1)
        clusters = insights_from_anomaly_clusters(anomalies)
        step_clusters = [c for c in clusters if c.metric == "steps"]
        self.assertEqual(len(step_clusters), 0)


if __name__ == "__main__":
    unittest.main()
