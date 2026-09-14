"""Profile ODI match metadata and propose label-blind chronological research splits.

This script intentionally reads only matches.parquet. It does not inspect innings
final scores or delivery-level targets, so the future final holdout can be locked
before any score-model evaluation is performed.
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
        raise ValueError("ODI matches dataset is empty")
    required = {
        "match_id",
        "date",
        "format",
        "scheduled_overs",
        "balls_per_over",
        "gender",
        "team_type",
    }
    missing = sorted(required.difference(matches.columns))
    if missing:
        raise ValueError(f"matches dataset missing required columns: {missing}")

    formats = set(matches["format"].dropna().astype(str).unique())
    if formats != {"ODI"}:
        raise ValueError(f"expected only ODI rows, found formats={sorted(formats)}")

    work = matches.copy()
    work["date"] = pd.to_datetime(work["date"], errors="raise")
    work = work.sort_values(["date", "match_id"]).reset_index(drop=True)

    if work["match_id"].duplicated().any():
        raise ValueError("match_id must be unique in matches.parquet")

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

    scheduled = pd.to_numeric(work["scheduled_overs"], errors="coerce")
    reduced = scheduled.notna() & (scheduled < 50)
    standard = scheduled == 50

    return {
        "scope": "historical ODI metadata only; no innings-total labels inspected",
        "format": "ODI",
        "matches": int(len(work)),
        "unique_dates": int(work["date"].nunique()),
        "date_start": work["date"].min().date().isoformat(),
        "date_end": work["date"].max().date().isoformat(),
        "gender_counts": _value_counts(work["gender"]),
        "team_type_counts": _value_counts(work["team_type"]),
        "balls_per_over_counts": _value_counts(work["balls_per_over"]),
        "scheduled_overs_counts": _value_counts(work["scheduled_overs"]),
        "standard_50_over_matches": int(standard.sum()),
        "reduced_overs_matches": int(reduced.sum()),
        "missing_scheduled_overs": int(scheduled.isna().sum()),
        "split_policy": {
            "method": "chronological whole-match split with same-date grouping",
            "fractions": SPLIT_FRACTIONS,
            "labels_used_to_choose_boundaries": False,
        },
        "proposed_splits": splits,
        "future_model_scope": {
            "innings": "first innings only for initial ODI score model",
            "rain_reduced_matches": "retain with match-specific scheduled overs",
            "checkpoints_overs": [10, 20, 30, 40, 45],
            "generic_accuracy_claim_allowed": False,
        },
    }


def main() -> None:
    parser = ArgumentParser()
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    matches_path = args.data_dir / "matches.parquet"
    matches = pd.read_parquet(matches_path)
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
