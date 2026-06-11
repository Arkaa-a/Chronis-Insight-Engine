"""
engine.py — BehavioralInsightEngine: orchestrates all four components.

Single entry point for the entire analysis pipeline.
"""

from dataclasses import asdict
from typing import Optional

import pandas as pd

from .loader import load_data, get_user_ids
from .patterns import discover_patterns
from .anomalies import detect_anomalies
from .insights import generate_insights


class BehavioralInsightEngine:
    """
    Loads behavioral data and runs the full analysis pipeline:
      1. Pattern Discovery   (trends + routines)
      2. Anomaly Detection
      3. Insight Generation  (with evidence sufficiency / abstention)
    """

    def __init__(self, data_path: str):
        self.df: pd.DataFrame = load_data(data_path)
        self._patterns: Optional[dict] = None
        self._anomalies: Optional[list] = None
        self._insights: Optional[list] = None

    # ── Analysis ─────────────────────────────────────────────────────────────

    def run(self) -> dict:
        """Run the full pipeline and return all results."""
        patterns = discover_patterns(self.df)
        anomalies = detect_anomalies(self.df)
        insights = generate_insights(
            trends=patterns["trends"],
            routines=patterns["routines"],
            anomalies=anomalies,
        )

        self._patterns = patterns
        self._anomalies = anomalies
        self._insights = insights

        return {
            "summary": self._summary(patterns, anomalies, insights),
            "insights": insights,
            "anomalies": anomalies,
            "patterns": patterns,
        }

    def run_for_user(self, user_id: str) -> dict:
        """Run the full pipeline filtered to a single user."""
        if user_id not in get_user_ids(self.df):
            raise ValueError(f"Unknown user_id: {user_id!r}")
        user_df = self.df[self.df["user_id"] == user_id].copy()

        patterns = discover_patterns(user_df)
        anomalies = detect_anomalies(user_df)
        insights = generate_insights(
            trends=patterns["trends"],
            routines=patterns["routines"],
            anomalies=anomalies,
        )
        return {
            "summary": self._summary(patterns, anomalies, insights),
            "insights": insights,
            "anomalies": anomalies,
            "patterns": patterns,
        }

    # ── Serialisation ────────────────────────────────────────────────────────

    def to_dict(self, results: dict) -> dict:
        """Convert dataclass-based results to plain dicts for JSON serialisation."""
        def _conv(obj):
            if hasattr(obj, "__dataclass_fields__"):
                return asdict(obj)
            if isinstance(obj, list):
                return [_conv(i) for i in obj]
            if isinstance(obj, dict):
                return {k: _conv(v) for k, v in obj.items()}
            return obj
        return _conv(results)

    # ── Internal helpers ─────────────────────────────────────────────────────

    @staticmethod
    def _summary(patterns: dict, anomalies: list, insights: list) -> dict:
        real_insights = [i for i in insights if i.insight_type != "abstain"]
        abstentions = [i for i in insights if i.insight_type == "abstain"]
        return {
            "total_users": len(set(t.user_id for t in patterns["trends"])),
            "total_records": sum(1 for _ in patterns["trends"]),  # one per user/metric
            "trends_detected": sum(
                1 for t in patterns["trends"]
                if not t.insufficient_data and t.p_value is not None and t.p_value < 0.30
            ),
            "anomalies_detected": len(anomalies),
            "insights_generated": len(real_insights),
            "abstentions": len(abstentions),
        }
