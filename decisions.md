# decisions.md — Chronis Behavioral Insight Engine

## Overview

This document explains every significant methodological choice, assumption, and known failure mode in the system. It is intended for reviewers evaluating engineering judgment, not just correctness.

---

## Component 1 — Pattern Discovery

### Method: Linear Regression Slope Test

For each (user, metric) pair we fit an OLS regression of the metric values against a day index (0, 1, 2, …, N-1). This gives us:

- **Slope**: direction and rate of change (units/day).
- **p-value**: the probability of observing this slope under the null hypothesis of no trend. We use `scipy.stats.linregress` which gives an exact p-value for the slope coefficient.
- **Confidence score**: `1 - p_value`. Maps p≈0 (very significant trend) to confidence≈1, and p≈1 (noise) to confidence≈0.

**Why regression instead of rolling averages?**  
Rolling windows require a window-size choice (arbitrary) and cannot quantify statistical significance. Regression gives us a test statistic we can convert directly into a confidence score, which is central to Component 4.

**Why not a fancier model (ARIMA, Prophet)?**  
With 30 data points per user/metric there is insufficient data to reliably fit seasonal or autoregressive models. The added complexity would increase risk of overfitting without improving interpretability. The brief explicitly values "clarity and reasoning over model complexity."

### Routine Consistency: Coefficient of Variation (CV)

`CV = std / mean`. A low CV means the person has a stable daily pattern; a high CV means erratic behaviour.

Thresholds chosen empirically:
- `CV ≤ 0.10` → "strong routine" (very consistent)
- `CV ≥ 0.50` → "no routine" (very erratic)
- Middle range is not surfaced — it is not interesting enough to act on.

---

## Component 2 — Anomaly Detection

### Method: Per-User Z-Score

`Z = (value − user_mean) / user_std`

A value is flagged as anomalous if `|Z| ≥ 2.5`.

**Why per-user baselines?**  
User U1 walks ~8,000 steps/day; U3 walks ~7,800 steps/day. These are different people with different fitness levels. Using a population mean would incorrectly flag days that are perfectly normal for a low-activity user. Every comparison is made against the individual's own 30-day baseline.

**Why Z-score rather than IQR or Isolation Forest?**  
- IQR (interquartile range) is robust but loses power at 30 points and cannot produce a meaningful "severity" score.
- Isolation Forest is designed for multivariate anomaly detection with hundreds+ samples. With 30 per user/metric it will overfit.
- Z-score is interpretable: the score itself becomes part of the human-readable explanation ("2.8 standard deviations below your average").

**Threshold: 2.5σ (not 3σ)**  
The classic 3σ threshold assumes a large sample. With only 30 observations the expected number of values beyond 3σ is < 0.1 (too low for useful detection). At 2.5σ the expected false positive rate per series is approximately 1.2% per observation, or roughly 0.36 anomalies per 30-day user/metric series — acceptable for a first-pass alerting system.

**Known limitation**: If a user has std ≈ 0 on a metric (perfectly consistent behaviour), we skip that metric rather than divide by near-zero. This is the correct behaviour: a perfectly consistent metric cannot have outliers.

---

## Component 3 — Insight Generation

### Insight types

| Type | Description |
|---|---|
| `trend` | Directional change in a metric detected by regression |
| `routine` | Notable consistency or inconsistency in a metric (CV-based) |
| `anomaly_cluster` | ≥ 2 anomalies on the same metric for the same user |

### Evidence format

Every non-abstained insight includes:
- A plain-English claim (one sentence).
- A concrete evidence string with first/second-half means, percentage change, and the p-value.
- A confidence score (0–1).

---

## Component 4 — Evidence Sufficiency / Abstention Policy

**This is the most important design decision in the system.**

A system that makes claims without sufficient evidence is worse than one that abstains. We abstain in three conditions:

| Condition | Threshold | Rationale |
|---|---|---|
| Insufficient data | `n < 7` | You cannot fit a meaningful trend on fewer than a week of observations. |
| Low confidence | `confidence < 0.70` (p > 0.30) | The regression slope is not distinguishable from noise at any reasonable significance level. |
| Trivial change | `|delta_pct| < 5%` | Even a statistically significant trend is practically meaningless if the metric barely moved. |

Abstentions are **surfaced explicitly** — they appear in the output labelled `[ABSTAIN]` with the reason. This is intentional: hiding abstentions would give a false impression of coverage.

**Trade-off**: Tighter thresholds increase precision but reduce recall. With only 30 days of data, many real-world users will see abstentions on most metrics. This is honest — it reflects the limits of the data, not a bug in the system.

---

## Assumptions

1. **One row = one day**. The dataset is treated as daily observations with no intra-day resolution.
2. **All metrics are independent**. We analyse each metric in isolation. Cross-metric interactions (e.g. "poor sleep → low steps next day") are not modelled.
3. **No seasonality**. 30 days is too short to model weekly seasonality reliably. Weekday/weekend patterns, if present, are treated as noise by the regression.
4. **Users are independent**. No cross-user normalisation or peer comparison is performed.
5. **Missing dates**: The data is assumed complete. If a date is missing for a user, the time index becomes incorrect for regression. A production version should check for and handle gaps.

---

## Known Failure Modes

| Failure | Impact | Mitigation |
|---|---|---|
| 30 days is very short | Low statistical power; many abstentions | Abstention policy communicates this honestly |
| All-flat series (std ≈ 0) | Z-score division by zero | Skipped with a guard clause |
| Step changes (regime shift) | Regression misses a sudden jump mid-period | Out of scope; would need changepoint detection (e.g. PELT) |
| Correlated metrics | Redundant insights | Future: deduplicate correlated insights |
| Outlier-dominated means | User mean pulled by own anomalies | With 30 pts a single outlier shifts mean ~3%. Acceptable for now. |
| No weekday/weekend segmentation | Weekend spikes treated as noise | Future: add `is_weekend` flag and run separate analyses |

---

## What Would Be Added With More Time

1. **Rolling window trends** — compare last 7 days vs prior 7 days for more timely detection.
2. **Changepoint detection** — identify when a metric structurally shifted mid-period.
3. **Cross-metric correlation** — "on days with poor sleep, deep work hours are also lower".
4. **User clustering** — group users by behavioural profile to enable peer comparison.
5. **Insight deduplication** — if declining steps and declining exercise are both flagged, they may be the same root cause.
6. **Weekday vs weekend segmentation** — many behavioural metrics differ structurally between work days and rest days.
7. **Streaming / incremental updates** — recalculate insights as each new day arrives.
