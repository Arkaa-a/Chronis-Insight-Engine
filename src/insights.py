"""
insights.py — Components 3 & 4: Insight Generation + Evidence Sufficiency.

Every insight must:
  1. Make a single falsifiable claim.
  2. Cite concrete evidence from the data (start/end averages, counts, etc.).
  3. Carry a confidence score (0–1).
  4. ABSTAIN when evidence is too weak — this is non-negotiable.

Abstention policy:
  - Insufficient data: < MIN_DAYS_FOR_INSIGHT data points → abstain.
  - Weak signal: confidence < MIN_CONFIDENCE → abstain.
  - Trivially small change: |delta_pct| < MIN_DELTA_PCT → abstain (noise, not signal).

Confidence score derivation:
  confidence = 1 - p_value  (from linear regression slope test)
  This is intentionally simple and interpretable. A p-value of 0.05 yields
  confidence 0.95; a p-value of 0.40 yields confidence 0.60.

Insight types generated:
  - TREND: directional change in a metric over the observation window.
  - ROUTINE: notable consistency (or lack thereof) in a metric.
  - ANOMALY_CLUSTER: a user with multiple anomalies on the same metric,
    suggesting a structural change rather than a one-off event.

Human-readable language conventions:
  - Positive metrics (steps, sleep, exercise, deep_work): increasing = good, declining = concerning.
  - Neutral/ambiguous metrics (screen_time): increasing = potentially concerning, declining = potentially positive.
  - We do NOT pass value judgments on the absolute level (we don't know the user's goals).
    We only describe direction and magnitude.
"""

from dataclasses import dataclass, field
from typing import Optional

from .loader import METRIC_LABELS
from .patterns import TrendResult, RoutineResult
from .anomalies import AnomalyRecord

# ── Abstention thresholds ────────────────────────────────────────────────────
MIN_DAYS_FOR_INSIGHT = 7        # at least a week of data required
MIN_CONFIDENCE = 0.70           # p-value must be ≤ 0.30 to make a trend claim
MIN_DELTA_PCT = 5.0             # ignore sub-5% changes as noise
ANOMALY_CLUSTER_MIN = 2         # flag a cluster if ≥ N anomalies on same metric


# ── Positive-direction framing per metric ───────────────────────────────────
# True  → increasing is "improving"
# False → increasing is "worsening"
POSITIVE_DIRECTION = {
    "steps": True,
    "sleep_hours": True,
    "screen_time_hours": False,
    "deep_work_hours": True,
    "exercise_minutes": True,
}


@dataclass
class Insight:
    user_id: str
    insight_type: str           # "trend" | "routine" | "anomaly_cluster" | "abstain"
    metric: str
    metric_label: str
    claim: str                  # The human-readable statement
    evidence: str               # Data-backed justification
    confidence: float           # 0–1; 0.0 for abstentions
    direction: Optional[str] = None     # "increasing" | "declining" | "stable" | None
    abstain_reason: Optional[str] = None


def _trend_claim(trend: TrendResult) -> tuple[str, str]:
    """Return (claim, evidence) strings for a significant trend."""
    label = trend.metric_label
    start = trend.first_half_mean
    end = trend.second_half_mean
    pct = abs(trend.delta_pct)

    # Units suffix for nicer prose
    unit_suffix = {
        "steps": " steps/day",
        "sleep_hours": " hrs/night",
        "screen_time_hours": " hrs/day",
        "deep_work_hours": " hrs/day",
        "exercise_minutes": " min/day",
    }.get(trend.metric, "")

    direction_word = trend.direction  # "increasing" or "declining"
    claim = f"{label} has been {direction_word} over the past {trend.n_points} days."

    evidence = (
        f"First-half average: {start:.1f}{unit_suffix}. "
        f"Second-half average: {end:.1f}{unit_suffix}. "
        f"Change: {pct:.0f}% {'increase' if trend.delta_pct > 0 else 'decrease'}. "
        f"Regression p-value: {trend.p_value:.3f}."
    )
    return claim, evidence


def insights_from_trends(trends: list[TrendResult]) -> list[Insight]:
    """Convert TrendResult objects into Insight objects, with abstentions."""
    results: list[Insight] = []

    for trend in trends:
        label = trend.metric_label

        # --- Abstain: not enough data ---
        if trend.insufficient_data:
            results.append(Insight(
                user_id=trend.user_id,
                insight_type="abstain",
                metric=trend.metric,
                metric_label=label,
                claim=f"Cannot assess {label} trend for {trend.user_id}.",
                evidence="",
                confidence=0.0,
                abstain_reason=trend.abstain_reason,
            ))
            continue

        # --- Abstain: confidence too low ---
        if trend.confidence < MIN_CONFIDENCE:
            results.append(Insight(
                user_id=trend.user_id,
                insight_type="abstain",
                metric=trend.metric,
                metric_label=label,
                claim=f"No reliable {label} trend detected for {trend.user_id}.",
                evidence=(
                    f"Regression p-value was {trend.p_value if trend.p_value is not None else 'N/A'}, yielding confidence "
                    f"{trend.confidence:.2f} — below the {MIN_CONFIDENCE} threshold required "
                    f"to make a directional claim."
                ),
                confidence=0.0,
                abstain_reason=f"Confidence {trend.confidence:.2f} < threshold {MIN_CONFIDENCE}",
            ))
            continue

        # --- Abstain: change too small to matter ---
        if abs(trend.delta_pct) < MIN_DELTA_PCT:
            results.append(Insight(
                user_id=trend.user_id,
                insight_type="abstain",
                metric=trend.metric,
                metric_label=label,
                claim=f"{label} is essentially stable for {trend.user_id}.",
                evidence=(
                    f"First-half mean {trend.first_half_mean:.1f} vs. "
                    f"second-half mean {trend.second_half_mean:.1f} "
                    f"({abs(trend.delta_pct):.1f}% change) — below the "
                    f"{MIN_DELTA_PCT}% minimum to claim a meaningful change."
                ),
                confidence=trend.confidence,
                abstain_reason=f"|delta_pct| {abs(trend.delta_pct):.1f}% < {MIN_DELTA_PCT}% minimum",
            ))
            continue

        # --- Emit a real insight ---
        claim, evidence = _trend_claim(trend)
        results.append(Insight(
            user_id=trend.user_id,
            insight_type="trend",
            metric=trend.metric,
            metric_label=label,
            claim=claim,
            evidence=evidence,
            confidence=trend.confidence,
            direction=trend.direction,
        ))

    return results


def insights_from_routines(routines: list[RoutineResult]) -> list[Insight]:
    """Flag highly consistent or notably erratic behavioural metrics."""
    results: list[Insight] = []
    # Only emit a routine insight when consistency is truly notable (CV ≤ 0.10)
    # or truly erratic (CV ≥ 0.50). Mid-range CV is not interesting enough to surface.
    VERY_CONSISTENT_CV = 0.10
    VERY_ERRATIC_CV = 0.50

    for r in routines:
        if r.cv <= VERY_CONSISTENT_CV:
            results.append(Insight(
                user_id=r.user_id,
                insight_type="routine",
                metric=r.metric,
                metric_label=r.metric_label,
                claim=f"{r.user_id} shows strong routine consistency in {r.metric_label}.",
                evidence=(
                    f"30-day mean: {r.mean:.1f}, std: {r.std:.1f}, "
                    f"coefficient of variation: {r.cv:.3f} (threshold ≤ {VERY_CONSISTENT_CV})."
                ),
                confidence=0.90,  # high CV-based confidence; not regression-derived
            ))
        elif r.cv >= VERY_ERRATIC_CV:
            results.append(Insight(
                user_id=r.user_id,
                insight_type="routine",
                metric=r.metric,
                metric_label=r.metric_label,
                claim=f"{r.user_id} shows high variability in {r.metric_label} — no consistent routine.",
                evidence=(
                    f"30-day mean: {r.mean:.1f}, std: {r.std:.1f}, "
                    f"coefficient of variation: {r.cv:.3f} (threshold ≥ {VERY_ERRATIC_CV})."
                ),
                confidence=0.85,
            ))

    return results


def insights_from_anomaly_clusters(anomalies: list[AnomalyRecord]) -> list[Insight]:
    """
    If a user has multiple anomalies on the same metric, that's a pattern —
    not just a one-off event. Surface it as a cluster insight.
    """
    from collections import Counter
    counts: Counter = Counter((a.user_id, a.metric) for a in anomalies)
    results: list[Insight] = []
    seen: set = set()

    for (user_id, metric), count in counts.items():
        if count < ANOMALY_CLUSTER_MIN:
            continue
        if (user_id, metric) in seen:
            continue
        seen.add((user_id, metric))

        label = METRIC_LABELS[metric]
        cluster_anomalies = [
            a for a in anomalies if a.user_id == user_id and a.metric == metric
        ]
        dates = ", ".join(a.date for a in cluster_anomalies)
        directions = set(a.direction for a in cluster_anomalies)
        direction_str = " and ".join(directions).replace("_", " ")

        results.append(Insight(
            user_id=user_id,
            insight_type="anomaly_cluster",
            metric=metric,
            metric_label=label,
            claim=(
                f"{user_id} had {count} anomalous {label} readings "
                f"({direction_str}) across the 30-day period."
            ),
            evidence=(
                f"Anomaly dates: {dates}. "
                f"Each was >{2.5}σ from this user's personal mean. "
                f"Multiple anomalies on the same metric suggest structural variability."
            ),
            confidence=min(0.70 + 0.05 * (count - ANOMALY_CLUSTER_MIN), 0.95),
        ))

    return results


def generate_insights(
    trends: list[TrendResult],
    routines: list[RoutineResult],
    anomalies: list[AnomalyRecord],
) -> list[Insight]:
    """
    Combine all insight sources into a single ordered list.
    Order: real insights first (by confidence desc), then abstentions.
    """
    all_insights = (
        insights_from_trends(trends)
        + insights_from_routines(routines)
        + insights_from_anomaly_clusters(anomalies)
    )

    real = [i for i in all_insights if i.insight_type != "abstain"]
    abstentions = [i for i in all_insights if i.insight_type == "abstain"]

    real.sort(key=lambda i: i.confidence, reverse=True)
    return real + abstentions
