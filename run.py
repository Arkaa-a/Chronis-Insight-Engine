#!/usr/bin/env python3
"""
run.py — Single-command entry point for the Chronis Behavioral Insight Engine.

Usage:
    python run.py                                  # uses data/behavioral_data.csv
    python run.py path/to/custom_data.csv          # custom data path
    python run.py --user U3                        # single-user analysis
    python run.py --no-save                        # print only, no file output
"""

import argparse
import json
import sys
from pathlib import Path

from src.engine import BehavioralInsightEngine


# ── ANSI colour helpers ───────────────────────────────────────────────────────
def _c(text: str, code: str) -> str:
    return f"\033[{code}m{text}\033[0m"

BOLD    = lambda t: _c(t, "1")
GREEN   = lambda t: _c(t, "32")
YELLOW  = lambda t: _c(t, "33")
RED     = lambda t: _c(t, "31")
CYAN    = lambda t: _c(t, "36")
DIM     = lambda t: _c(t, "2")


def print_divider(char="─", width=72):
    print(DIM(char * width))


def print_summary(summary: dict):
    print()
    print(BOLD("═" * 72))
    print(BOLD("  CHRONIS — BEHAVIORAL INSIGHT ENGINE"))
    print(BOLD("═" * 72))
    print(f"  Users analysed  : {summary['total_users']}")
    print(f"  Trends detected : {summary['trends_detected']}")
    print(f"  Anomalies found : {summary['anomalies_detected']}")
    print(f"  Insights emitted: {GREEN(str(summary['insights_generated']))}")
    print(f"  Abstentions     : {YELLOW(str(summary['abstentions']))}  (evidence too weak)")
    print(BOLD("═" * 72))
    print()


def print_insights(insights):
    real = [i for i in insights if i.insight_type != "abstain"]
    abstentions = [i for i in insights if i.insight_type == "abstain"]

    if real:
        print(BOLD(f"INSIGHTS  ({len(real)} findings)"))
        print_divider()
        for ins in real:
            tag = {
                "trend":           CYAN("TREND"),
                "routine":         GREEN("ROUTINE"),
                "anomaly_cluster": YELLOW("CLUSTER"),
            }.get(ins.insight_type, ins.insight_type.upper())

            print(f"[{tag}]  {BOLD(ins.user_id)} — {ins.metric_label}")
            print(f"  Insight   : {ins.claim}")
            print(f"  Evidence  : {ins.evidence}")
            print(f"  Confidence: {ins.confidence:.2f}")
            print()

    if abstentions:
        print(BOLD(f"ABSTENTIONS  ({len(abstentions)} — insufficient evidence)"))
        print_divider()
        for ins in abstentions:
            print(
                f"  {DIM(ins.user_id)} / {DIM(ins.metric_label)}: "
                f"{YELLOW(ins.abstain_reason or 'no reason given')}"
            )
        print()


def print_anomalies(anomalies):
    if not anomalies:
        print(DIM("No anomalies detected.\n"))
        return

    print(BOLD(f"ANOMALIES  ({len(anomalies)} flagged, sorted by |Z-score|)"))
    print_divider()
    for a in anomalies:
        symbol = RED("▲") if a.direction == "unusually_high" else RED("▼")
        print(
            f"  {symbol} {BOLD(a.user_id)}  {a.date}  {a.metric_label}: "
            f"{a.value}  (z={a.z_score:+.2f})"
        )
        print(f"     {DIM(a.reason)}")
    print()


def main():
    parser = argparse.ArgumentParser(description="Chronis Behavioral Insight Engine")
    parser.add_argument(
        "data_path",
        nargs="?",
        default="data/behavioral_data.csv",
        help="Path to behavioral CSV (default: data/behavioral_data.csv)",
    )
    parser.add_argument("--user", default=None, help="Analyse a single user (e.g. U3)")
    parser.add_argument("--no-save", action="store_true", help="Skip saving output files")
    args = parser.parse_args()

    # Load & run
    try:
        engine = BehavioralInsightEngine(args.data_path)
    except FileNotFoundError as e:
        print(RED(f"ERROR: {e}"), file=sys.stderr)
        sys.exit(1)
    except Exception as e:
        print(RED(f"ERROR loading data: {e}"), file=sys.stderr)
        sys.exit(1)

    if args.user:
        try:
            results = engine.run_for_user(args.user)
        except ValueError as e:
            print(RED(f"ERROR: {e}"), file=sys.stderr)
            sys.exit(1)
    else:
        results = engine.run()

    # Print to console
    print_summary(results["summary"])
    print_insights(results["insights"])
    print_anomalies(results["anomalies"])

    # Save JSON output
    if not args.no_save:
        out_dir = Path("examples")
        out_dir.mkdir(exist_ok=True)
        suffix = f"_{args.user}" if args.user else ""
        out_path = out_dir / f"output{suffix}.json"

        serialisable = engine.to_dict(results)
        with open(out_path, "w") as f:
            json.dump(serialisable, f, indent=2, default=str)

        print(DIM(f"Full output saved → {out_path}"))


if __name__ == "__main__":
    main()
