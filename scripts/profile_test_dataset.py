"""Profile Test-match metadata and propose label-blind chronological splits.

This script intentionally reads only matches.parquet and excludes winner/result
fields from the research decisions. No innings totals, declarations, delivery
labels, or match-outcome targets are inspected before the source and split locks
are created.
"""

from __future__ import annotations

import json
from argparse import ArgumentParser
from pathlib import Path

import pandas as pd

SPLIT_FRACTIONS = {
    "train": 0.65,
    "tuning": 0.15,
    "calibration": 0.10,
    "final_holdout": 0.10,
}


def _value_counts(series: pd.Series) -> dict[str, int]:
    counts = series.fillna("<missing>").astype(str).value_counts(dropna=False)
    return {str(key): int(value) for key, value in counts.items()}


def _boundary_date(date_counts: pd.Series, cumulative_fraction: float) -> pd.Timestamp:
    total = int(date_counts.sum())
    threshold = total * cumulative_fraction
    cumulative = date_counts.cumsum()
    candidates = cumulative[cumulative >= threshold]
    if candidates.empty:
        return pd.Timestamp(date_counts.index[-1])
    return pd.Timestamp(candidates.index[0])


def build_profile(matches: pd.DataFrame) -> dict[str, object]:
    if matches.empty:
        raise ValueError("Test matches dataset is empty")
    required = {
        "match_id",
        "date",
        "date_end",
        "match_days_recorded",
        "format",
        "scheduled_overs",
        "scheduled_balls",
        "balls_per_over",
        "gender",
        "team_type",
    }
    missing = sorted(required.difference(matches.columns))
    if missing:
        raise ValueError(f"matches dataset missing required columns: {missing}")

    formats = set(matches["format"].dropna().astype(str).unique())
    if formats != {"Test"}:
        raise ValueError(f"expected only Test rows, found formats={sorted(formats)}")

    work = matches[list(required)].copy()
    work["date"] = pd.to_datetime(work["date"], errors="raise").dt.normalize()
    work["date_end"] = pd.to_datetime(work["date_end"], errors="raise").dt.normalize()
    work = work.sort_values(["date", "match_id"]).reset_index(drop=True)

    if work["match_id"].duplicated().any():
        raise ValueError("match_id must be unique in matches.parquet")
    if (work["date_end"] < work["date"]).any():
        raise ValueError("Test match date_end cannot precede date")

    days_recorded = pd.to_numeric(work["match_days_recorded"], errors="raise")
    if (days_recorded < 1).any():
        raise ValueError("Test match_days_recorded must be positive")
    calendar_span_days = (work["date_end"] - work["date"]).dt.days + 1

    date_counts = work.groupby("date", sort=True)["match_id"].size()
    train_end = _boundary_date(date_counts, SPLIT_FRACTIONS["train"])
    tuning_end = _boundary_date(
        date_counts,
        SPLIT_FRACTIONS["train"] + SPLIT_FRACTIONS["tuning"],
    )
    calibration_end = _boundary_date(
        date_counts,
        SPLIT_FRACTIONS["train"]
        + SPLIT_FRACTIONS["tuning"]
        + SPLIT_FRACTIONS["calibration"],
    )
    masks = {
        "train": work["date"] <= train_end,
        "tuning": (work["date"] > train_end) & (work["date"] <= tuning_end),
        "calibration": (work["date"] > tuning_end)
        & (work["date"] <= calibration_end),
        "final_holdout": work["date"] > calibration_end,
    }

    splits: dict[str, object] = {}
    for name, mask in masks.items():
        subset = work.loc[mask]
        if subset.empty:
            raise ValueError(f"chronological split {name} is empty")
        splits[name] = {
            "matches": int(len(subset)),
            "date_start": subset["date"].min().date().isoformat(),
            "date_end": subset["date"].max().date().isoformat(),
        }

    scheduled_overs = pd.to_numeric(work["scheduled_overs"], errors="coerce")
    scheduled_balls = pd.to_numeric(work["scheduled_balls"], errors="coerce")

    return {
        "scope": (
            "historical Test metadata only; no innings totals, declarations, "
            "delivery targets, winner, or result labels inspected"
        ),
        "format": "Test",
        "matches": int(len(work)),
        "unique_start_dates": int(work["date"].nunique()),
        "date_start": work["date"].min().date().isoformat(),
        "date_end": work["date_end"].max().date().isoformat(),
        "gender_counts": _value_counts(work["gender"]),
        "team_type_counts": _value_counts(work["team_type"]),
        "balls_per_over_counts": _value_counts(work["balls_per_over"]),
        "match_days_recorded_counts": _value_counts(days_recorded.astype(int)),
        "calendar_span_days_counts": _value_counts(calendar_span_days.astype(int)),
        "missing_scheduled_overs": int(scheduled_overs.isna().sum()),
        "missing_scheduled_balls": int(scheduled_balls.isna().sum()),
        "split_policy": {
            "method": "chronological whole-match split with same-start-date grouping",
            "fractions": SPLIT_FRACTIONS,
            "labels_used_to_choose_boundaries": False,
        },
        "proposed_splits": splits,
        "research_constraints": {
            "multi_innings_format": True,
            "declaration_aware_target_required": True,
            "precise_delivery_day_or_session_available_from_current_parser": False,
            "generic_accuracy_claim_allowed": False,
            "score_target_locked": False,
            "model_training_allowed_before_target_lock": False,
        },
    }


def main() -> None:
    parser = ArgumentParser()
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    matches = pd.read_parquet(args.data_dir / "matches.parquet")
    profile = build_profile(matches)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(profile, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    print(json.dumps(profile, indent=2, sort_keys=True))
    print(f"profile={args.output}")


if __name__ == "__main__":
    main()
