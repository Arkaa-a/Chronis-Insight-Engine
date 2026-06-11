"""
loader.py — Data loading, validation, and basic preprocessing.

Design decisions:
- Fail loudly on bad data: better to raise early than produce silent garbage insights.
- Per-user normalization happens here to give downstream components clean inputs.
"""

import pandas as pd
from pathlib import Path

REQUIRED_COLUMNS = {
    "user_id", "date", "steps", "sleep_hours",
    "screen_time_hours", "deep_work_hours", "exercise_minutes"
}

METRIC_COLUMNS = [
    "steps", "sleep_hours", "screen_time_hours",
    "deep_work_hours", "exercise_minutes"
]

METRIC_LABELS = {
    "steps": "Daily Steps",
    "sleep_hours": "Sleep (hours)",
    "screen_time_hours": "Screen Time (hours)",
    "deep_work_hours": "Deep Work (hours)",
    "exercise_minutes": "Exercise (minutes)",
}


class DataValidationError(Exception):
    pass


def load_data(path: str) -> pd.DataFrame:
    """
    Load and validate the behavioral dataset.

    Returns a clean DataFrame sorted by user_id and date.
    Raises DataValidationError on schema or quality problems.
    """
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Data file not found: {path}")

    df = pd.read_csv(path, parse_dates=["date"])

    # Schema check
    missing_cols = REQUIRED_COLUMNS - set(df.columns)
    if missing_cols:
        raise DataValidationError(f"Missing required columns: {missing_cols}")

    # Type check: numeric metrics
    for col in METRIC_COLUMNS:
        if not pd.api.types.is_numeric_dtype(df[col]):
            raise DataValidationError(f"Column '{col}' must be numeric, got {df[col].dtype}")

    # No negative values
    for col in METRIC_COLUMNS:
        if (df[col] < 0).any():
            bad = df[df[col] < 0][["user_id", "date", col]]
            raise DataValidationError(f"Negative values found in '{col}':\n{bad}")

    # No duplicate (user_id, date) pairs
    dupes = df.duplicated(subset=["user_id", "date"])
    if dupes.any():
        raise DataValidationError(
            f"Duplicate (user_id, date) rows found:\n{df[dupes][['user_id','date']]}"
        )

    df = df.sort_values(["user_id", "date"]).reset_index(drop=True)
    return df


def get_user_series(df: pd.DataFrame, user_id: str, metric: str) -> pd.Series:
    """Return the time-ordered series of a metric for a single user."""
    user_df = df[df["user_id"] == user_id].sort_values("date")
    return user_df[metric].reset_index(drop=True)


def get_user_ids(df: pd.DataFrame) -> list[str]:
    return sorted(df["user_id"].unique().tolist())
