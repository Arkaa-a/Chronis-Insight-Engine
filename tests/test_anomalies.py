"""Tests for anomaly detection."""
import sys, os, unittest
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

import pandas as pd
from tests.conftest import make_df
from src.anomalies import detect_anomalies
from src.loader import load_data


class TestAnomalies(unittest.TestCase):

    def test_flags_single_low_outlier(self):
        steps = [8000] * 29 + [500]
        df = make_df("U1", steps=steps)
        anomalies = detect_anomalies(df)
        step_a = [a for a in anomalies if a.metric == "steps"]
        self.assertEqual(len(step_a), 1)
        self.assertEqual(step_a[0].direction, "unusually_low")

    def test_no_anomaly_flat_data(self):
        df = make_df("U1")   # std=0, should be skipped
        anomalies = detect_anomalies(df)
        self.assertEqual(len(anomalies), 0)

    def test_high_outlier_flagged(self):
        steps = [8000] * 29 + [30000]
        df = make_df("U1", steps=steps)
        anomalies = detect_anomalies(df)
        self.assertTrue(any(a.direction == "unusually_high" for a in anomalies if a.metric == "steps"))

    def test_sorted_by_z_magnitude(self):
        steps = [8000] * 30
        steps[5] = 100; steps[15] = 25000; steps[25] = 200
        df = make_df("U1", steps=steps)
        anomalies = detect_anomalies(df)
        zs = [abs(a.z_score) for a in anomalies]
        self.assertEqual(zs, sorted(zs, reverse=True))

    def test_per_user_baseline(self):
        df_low  = make_df("U_low",  steps=[3000]  * 29 + [100])
        df_high = make_df("U_high", steps=[12000] * 29 + [100])
        combined = pd.concat([df_low, df_high], ignore_index=True)
        anomalies = detect_anomalies(combined)
        users = {a.user_id for a in anomalies if a.metric == "steps"}
        self.assertIn("U_low", users)
        self.assertIn("U_high", users)

    def test_reason_populated(self):
        steps = [8000] * 29 + [100]
        df = make_df("U1", steps=steps)
        anomalies = detect_anomalies(df)
        for a in anomalies:
            self.assertGreater(len(a.reason), 10)

    def test_custom_threshold_stricter_yields_fewer(self):
        steps = [5000] * 25 + [100, 200, 300, 400, 500]
        df = make_df("U1", steps=steps)
        loose  = detect_anomalies(df, z_threshold=1.5)
        strict = detect_anomalies(df, z_threshold=3.5)
        self.assertLessEqual(len(strict), len(loose))

    def test_real_data_runs(self):
        df = load_data("data/behavioral_data.csv")
        anomalies = detect_anomalies(df)
        self.assertIsInstance(anomalies, list)

    def test_real_data_produces_anomalies(self):
        df = load_data("data/behavioral_data.csv")
        anomalies = detect_anomalies(df)
        self.assertGreater(len(anomalies), 0)


if __name__ == "__main__":
    unittest.main()
