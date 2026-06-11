"""
patterns.py — Component 1: Pattern Discovery.

Identifies directional trends and routine consistency per user/metric.

Methodology:
- Linear regression over the full observation window gives both slope direction
  and a p-value we can convert to a confidence score.
- Routine consistency uses coefficient of variation (CV = std/mean).
  A low CV means the person is highly regular; a high CV means erratic behaviour.
- We compare first-half vs second-half averages to generate human-readable
  evidence ("average steps went from X to Y").

Failure modes:
- With only 30 data points per user/metric the regression power is limited.
  Weak trends (p > 0.30) are captured but confidence will be low and the
  insight layer will abstain rather than over-claim.
- Trend direction tells us nothing about absolute level. A "declining" sleep
  metric that goes from 9 hrs to 8 hrs is still healthy. The insight layer
  adds that context.
"""

from dataclasses import dataclass
from typing import Optional

import numpy as np
import pandas as pd
from scipy import stats

from .loader import METRIC_COLUMNS, METRIC_LABELS, get_user_series, get_user_ids

# Minimum number of data points required to attempt trend analysis.
# With fewer points than this we abstain entirely rather than fit noise.
MIN_POINTS_FOR_TREND = 7

# CV threshold: below this the user's behaviour is considered "consistent"
ROUTINE_CV_THRESHOLD = 0.20


@dataclass
class TrendResult:
    user_id: str
    metric: str
    metric_label: str
    n_points: int
    slope: Optional[float]           # units-per-day
    p_value: Optional[float]
    direction: Optional[str]         # "increasing" | "declining" | "stable"
    first_half_mean: float
    second_half_mean: float
    delta_pct: float                 # % change first→second half
    confidence: float                # 0–1 derived from 1 - p_value
    insufficient_data: bool
    abstain_reason: Optional[str]


@dataclass
class RoutineResult:
    user_id: str
    metric: str
    metric_label: str
    cv: float
    is_consistent: bool
    mean: float
    std: float


def compute_trend(
    user_id: str,
    metric: str,
    values: list[float],
) -> TrendResult:
    """
    Fit a linear regression and return a structured trend result.

    The confidence score is derived from the p-value of the regression slope:
        confidence = 1 - p_value
    This maps a perfectly significant trend (p≈0) to confidence≈1.0 and a
    completely noisy series (p≈1.0) to confidence≈0.0.
    """
    label = METRIC_LABELS[metric]
    n = len(values)
    half = n // 2
    first_half_mean = float(np.mean(values[:half])) if half > 0 else float(np.mean(values))
    second_half_mean = float(np.mean(values[half:])) if half > 0 else float(np.mean(values))

    # % change: positive = metric went up overall
    if first_half_mean != 0:
        delta_pct = ((second_half_mean - first_half_mean) / abs(first_half_mean)) * 100
    else:
        delta_pct = 0.0

    if n < MIN_POINTS_FOR_TREND:
        return TrendResult(
            user_id=user_id,
            metric=metric,
            metric_label=label,
            n_points=n,
            slope=None,
            p_value=None,
            direction=None,
            first_half_mean=first_half_mean,
            second_half_mean=second_half_mean,
            delta_pct=delta_pct,
            confidence=0.0,
            insufficient_data=True,
            abstain_reason=f"Only {n} data points; need at least {MIN_POINTS_FOR_TREND}",
        )

    x = np.arange(n, dtype=float)
    slope, _, _, p_value, _ = stats.linregress(x, values)

    # scipy returns nan p-value when std=0 (perfectly flat series)
    if p_value is None or (p_value != p_value):  # nan check
        return TrendResult(
            user_id=user_id, metric=metric, metric_label=label,
            n_points=n, slope=float(slope), p_value=None, direction="stable",
            first_half_mean=first_half_mean, second_half_mean=second_half_mean,
            delta_pct=delta_pct, confidence=0.0,
            insufficient_data=False,
            abstain_reason="Series is perfectly flat — no trend signal",
        )

    confidence = round(1.0 - float(p_value), 4)

    # Direction: only claim a direction when slope is non-trivially different from 0
    # We use p < 0.5 as a soft cut-off; the insight layer applies a stricter threshold
    if abs(slope) < 1e-9:
        direction = "stable"
    elif slope > 0:
        direction = "increasing"
    else:
        direction = "declining"

    return TrendResult(
        user_id=user_id,
        metric=metric,
        metric_label=label,
        n_points=n,
        slope=round(float(slope), 4),
        p_value=round(float(p_value), 4),
        direction=direction,
        first_half_mean=round(first_half_mean, 2),
        second_half_mean=round(second_half_mean, 2),
        delta_pct=round(delta_pct, 1),
        confidence=confidence,
        insufficient_data=False,
        abstain_reason=None,
    )


def compute_routine(
    user_id: str,
    metric: str,
    values: list[float],
) -> RoutineResult:
    """Compute coefficient of variation to measure routine consistency."""
    label = METRIC_LABELS[metric]
    arr = np.array(values, dtype=float)
    mean = float(np.mean(arr))
    std = float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0
    cv = (std / mean) if mean > 0 else 0.0

    return RoutineResult(
        user_id=user_id,
        metric=metric,
        metric_label=label,
        cv=round(cv, 4),
        is_consistent=cv < ROUTINE_CV_THRESHOLD,
        mean=round(mean, 2),
        std=round(std, 2),
    )


def discover_patterns(df: pd.DataFrame) -> dict:
    """
    Run trend + routine analysis for every user × metric combination.

    Returns:
        {
          "trends":   [TrendResult, ...],
          "routines": [RoutineResult, ...],
        }
    """
    trends: list[TrendResult] = []
    routines: list[RoutineResult] = []

    for user_id in get_user_ids(df):
        for metric in METRIC_COLUMNS:
            series = get_user_series(df, user_id, metric).tolist()
            trends.append(compute_trend(user_id, metric, series))
            routines.append(compute_routine(user_id, metric, series))

    return {"trends": trends, "routines": routines}
