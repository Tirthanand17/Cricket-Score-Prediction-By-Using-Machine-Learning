"""Evaluate archived T20 holdout predictions without generating future forecasts."""

from __future__ import annotations

import json
from argparse import ArgumentParser
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, median_absolute_error, r2_score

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


def point_metrics(frame: pd.DataFrame) -> dict[str, float]:
    truth = frame["final_score"].to_numpy(dtype=float)
    pred = frame["point_prediction"].to_numpy(dtype=float)
    error = np.abs(truth - pred)
    return {
        "mae": float(mean_absolute_error(truth, pred)),
        "rmse": float(mean_squared_error(truth, pred) ** 0.5),
        "r2": float(r2_score(truth, pred)),
        "median_absolute_error": float(median_absolute_error(truth, pred)),
        "within_5_runs": float(np.mean(error <= 5)),
        "within_10_runs": float(np.mean(error <= 10)),
        "within_15_runs": float(np.mean(error <= 15)),
        "within_20_runs": float(np.mean(error <= 20)),
        "within_25_runs": float(np.mean(error <= 25)),
        "within_30_runs": float(np.mean(error <= 30)),
        "p90_absolute_error": float(np.quantile(error, 0.90)),
        "p95_absolute_error": float(np.quantile(error, 0.95)),
    }


def interval_metrics(frame: pd.DataFrame, lower: str, upper: str) -> dict[str, float]:
    truth = frame["final_score"].to_numpy(dtype=float)
    low = frame[lower].to_numpy(dtype=float)
    high = frame[upper].to_numpy(dtype=float)
    if np.any(low > high):
        raise ValueError(f"invalid interval: {lower} exceeds {upper}")
    return {
        "coverage": float(np.mean((truth >= low) & (truth <= high))),
        "mean_width": float(np.mean(high - low)),
        "median_width": float(np.median(high - low)),
    }


def stage_report(frame: pd.DataFrame) -> dict[str, dict[str, float]]:
    staged = frame.copy()
    staged["stage"] = pd.cut(
        staged["legal_balls"],
        bins=[0, 36, 90, 120],
        labels=["powerplay", "middle", "death"],
        include_lowest=True,
    )
    return {
        str(stage): point_metrics(group)
        for stage, group in staged.groupby("stage", observed=True)
        if not group.empty
    }


def main() -> None:
    parser = ArgumentParser()
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("reports/t20_historical_holdout.json"))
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
    report = {
        "scope": "archived historical holdout only",
        "rows": int(len(frame)),
        "matches": int(frame["match_id"].nunique()),
        "date_start": str(frame["date"].min().date()),
        "date_end": str(frame["date"].max().date()),
        "point": point_metrics(frame),
        "interval_50": interval_metrics(frame, "q25", "q75"),
        "interval_80": interval_metrics(frame, "q10", "q90"),
        "interval_90": interval_metrics(frame, "q05", "q95"),
        "by_stage": stage_report(frame),
    }

    point_goal = float(report["point"]["within_20_runs"])
    coverage_90 = float(report["interval_90"]["coverage"])
    report["fixed_targets"] = {
        "within_20_runs_target": 0.90,
        "within_20_runs_value": point_goal,
        "within_20_runs_met": point_goal >= 0.90,
        "interval_90_target_range": [0.88, 0.92],
        "interval_90_coverage": coverage_90,
        "interval_90_met": 0.88 <= coverage_90 <= 0.92,
    }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, sort_keys=True), encoding="utf-8")
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
