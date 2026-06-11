"""Shared test helpers (no pytest dependency)."""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

import pandas as pd

def make_df(user_id, steps=None, sleep=None, screen=None, work=None, exercise=None, n=30):
    dates = pd.date_range("2026-01-01", periods=n)
    return pd.DataFrame({
        "user_id": user_id,
        "date": dates,
        "steps":             steps    if steps    is not None else [8000] * n,
        "sleep_hours":       sleep    if sleep    is not None else [7.5]  * n,
        "screen_time_hours": screen   if screen   is not None else [4.0]  * n,
        "deep_work_hours":   work     if work     is not None else [3.0]  * n,
        "exercise_minutes":  exercise if exercise is not None else [30]   * n,
    })
