"""Tests for data loading and validation."""

import unittest
import pandas as pd
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from src.loader import load_data, DataValidationError


class TestLoader(unittest.TestCase):

    def test_load_real_data_succeeds(self):
        df = load_data("data/behavioral_data.csv")
        self.assertEqual(len(df), 150)
        self.assertEqual(set(df["user_id"].unique()), {"U1", "U2", "U3", "U4", "U5"})

    def test_load_sorted_by_user_then_date(self):
        df = load_data("data/behavioral_data.csv")
        for uid, group in df.groupby("user_id"):
            dates = group["date"].tolist()
            self.assertEqual(dates, sorted(dates))

    def test_rejects_negative_steps(self):
        import tempfile
        with tempfile.NamedTemporaryFile(mode='w', suffix='.csv', delete=False) as f:
            f.write("user_id,date,steps,sleep_hours,screen_time_hours,deep_work_hours,exercise_minutes\n")
            f.write("U1,2026-01-01,-100,7.0,4.0,3.0,30\n")
            fname = f.name
        with self.assertRaises(DataValidationError):
            load_data(fname)
        os.unlink(fname)

    def test_rejects_missing_columns(self):
        import tempfile
        with tempfile.NamedTemporaryFile(mode='w', suffix='.csv', delete=False) as f:
            f.write("user_id,date,steps\nU1,2026-01-01,8000\n")
            fname = f.name
        with self.assertRaises(DataValidationError):
            load_data(fname)
        os.unlink(fname)

    def test_rejects_duplicate_rows(self):
        import tempfile
        with tempfile.NamedTemporaryFile(mode='w', suffix='.csv', delete=False) as f:
            f.write("user_id,date,steps,sleep_hours,screen_time_hours,deep_work_hours,exercise_minutes\n")
            f.write("U1,2026-01-01,8000,7.0,4.0,3.0,30\n")
            f.write("U1,2026-01-01,9000,7.0,4.0,3.0,30\n")
            fname = f.name
        with self.assertRaises(DataValidationError):
            load_data(fname)
        os.unlink(fname)

    def test_missing_file(self):
        with self.assertRaises(FileNotFoundError):
            load_data("nonexistent_file.csv")


if __name__ == "__main__":
    unittest.main()
