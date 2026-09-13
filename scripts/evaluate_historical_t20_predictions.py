"""Evaluate archived T20 holdout predictions without generating future forecasts."""

from __future__ import annotations

import json
from argparse import ArgumentParser
from pathlib import Path

import pandas as pd

from cricket_predictor.modeling.evaluate import (
    checkpoint_metrics,
    interval_metrics,
    regression_metrics,
    stage_metrics,
)

REQUIRED_COLUMNS = {
    "match_id",
    "date",
    "legal_balls",
    "final_score",
    "point_prediction",
    "q05",
    "q10",
    "q25",
    "q50",
    "q75",
    "q90",
    "q95",
}


def main() -> None:
    parser = ArgumentParser()
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("reports/t20_historical_holdout.json"),
    )
    args = parser.parse_args()

    if args.predictions.suffix.lower() == ".parquet":
        frame = pd.read_parquet(args.predictions)
    else:
        frame = pd.read_csv(args.predictions)

    missing = sorted(REQUIRED_COLUMNS - set(frame.columns))
    if missing:
        raise ValueError(f"prediction file is missing columns: {missing}")
    if frame.empty:
        raise ValueError("prediction file is empty")

    frame["date"] = pd.to_datetime(frame["date"], errors="raise")
    truth = frame["final_score"].to_numpy(dtype=float)
    point = frame["point_prediction"].to_numpy(dtype=float)

    report: dict[str, object] = {
        "scope": "archived historical holdout only",
        "rows": int(len(frame)),
        "matches": int(frame["match_id"].nunique()),
        "date_start": str(frame["date"].min().date()),
        "date_end": str(frame["date"].max().date()),
        "point": regression_metrics(truth, point),
        "by_stage": stage_metrics(frame, point),
        "at_fixed_checkpoints": checkpoint_metrics(frame, point),
        "interval_50": interval_metrics(
            truth,
            frame["q25"].to_numpy(dtype=float),
            frame["q75"].to_numpy(dtype=float),
        ),
        "interval_80": interval_metrics(
            truth,
            frame["q10"].to_numpy(dtype=float),
            frame["q90"].to_numpy(dtype=float),
        ),
        "interval_90": interval_metrics(
            truth,
            frame["q05"].to_numpy(dtype=float),
            frame["q95"].to_numpy(dtype=float),
        ),
    }

    point_report = report["point"]
    interval_report = report["interval_90"]
    if not isinstance(point_report, dict) or not isinstance(interval_report, dict):
        raise TypeError("historical report has an unexpected structure")

    point_goal = float(point_report["within_20_runs"])
    coverage_90 = float(interval_report["coverage"])
    report["fixed_targets"] = {
        "within_20_runs_target": 0.90,
        "within_20_runs_value": point_goal,
        "within_20_runs_met": point_goal >= 0.90,
        "interval_90_target_range": [0.88, 0.92],
        "interval_90_coverage": coverage_90,
        "interval_90_met": 0.88 <= coverage_90 <= 0.92,
        "generic_90_percent_claim_allowed": False,
        "claim_rule": (
            "Always name the metric and time checkpoint; never describe one aggregate "
            "holdout percentage as generic model accuracy."
        ),
    }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(report, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
