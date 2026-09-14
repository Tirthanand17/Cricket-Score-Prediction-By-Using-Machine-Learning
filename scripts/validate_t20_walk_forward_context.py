"""Validate walk-forward serving player priors against offline validation features."""

from __future__ import annotations

import json
from argparse import ArgumentParser
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd

from cricket_predictor.features.player_history import PLAYER_NUMERIC_FEATURES
from cricket_predictor.features.player_walk_forward import T20PlayerWalkForwardContext
from cricket_predictor.features.t20 import build_t20_first_innings_features
from cricket_predictor.modeling.split import chronological_split, split_tuning_calibration
from cricket_predictor.validation.data_quality import validate_normalized_frames


def _optional_id(value: object) -> str | None:
    if value is None or pd.isna(value):
        return None
    return str(value)


def main() -> None:
    parser = ArgumentParser()
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("reports/t20_walk_forward_context_parity.json"),
    )
    args = parser.parse_args()

    matches = pd.read_parquet(args.data_dir / "matches.parquet")
    innings = pd.read_parquet(args.data_dir / "innings.parquet")
    deliveries = pd.read_parquet(args.data_dir / "deliveries.parquet")
    validate_normalized_frames(matches=matches, innings=innings, deliveries=deliveries)

    frame = build_t20_first_innings_features(
        matches=matches,
        innings=innings,
        deliveries=deliveries,
        include_player_priors=True,
    )
    split = chronological_split(frame)
    validation_parts = split_tuning_calibration(split.validation)

    identity = deliveries.loc[
        deliveries["innings_no"] == 1,
        [
            "match_id",
            "delivery_index",
            "batter_id",
            "non_striker_id",
            "bowler_id",
        ],
    ].copy()
    validation = split.validation.merge(
        identity,
        on=["match_id", "delivery_index"],
        how="left",
        validate="one_to_one",
    )
    validation["date"] = pd.to_datetime(validation["date"], errors="raise").dt.normalize()
    validation = validation.sort_values(["date", "match_id", "delivery_index"])

    cursor = T20PlayerWalkForwardContext.from_frames(
        matches=matches,
        deliveries=deliveries,
    )

    rows_checked = 0
    dates_checked = 0
    max_absolute_delta = 0.0
    first_date: str | None = None
    last_date: str | None = None

    for prediction_date, group in validation.groupby("date", sort=True):
        date = pd.Timestamp(prediction_date).normalize()
        context = cursor.context_for(date)
        if context.before_date != str(date.date()):
            raise AssertionError("walk-forward context cutoff does not match prediction date")
        latest = cursor.latest_applied_date
        if latest is not None and pd.Timestamp(latest) >= date:
            raise AssertionError("same-day or future player history entered serving context")

        date_text = str(date.date())
        first_date = first_date or date_text
        last_date = date_text
        dates_checked += 1

        for row in group.itertuples(index=False):
            actual = context.features(
                batter_id=_optional_id(row.batter_id),
                non_striker_id=_optional_id(row.non_striker_id),
                bowler_id=_optional_id(row.bowler_id),
            )
            for feature in PLAYER_NUMERIC_FEATURES:
                expected_value = float(getattr(row, feature))
                actual_value = float(actual[feature])
                delta = abs(expected_value - actual_value)
                max_absolute_delta = max(max_absolute_delta, delta)
                if not np.isclose(
                    actual_value,
                    expected_value,
                    rtol=1e-12,
                    atol=1e-12,
                ):
                    raise AssertionError(
                        "walk-forward serving parity failure: "
                        f"date={date_text} match={row.match_id} "
                        f"delivery={row.delivery_index} feature={feature} "
                        f"expected={expected_value} actual={actual_value}"
                    )
            rows_checked += 1

    report = {
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "scope": (
            "validation player-context serving parity only; no final-holdout model "
            "predictions or final-holdout metrics"
        ),
        "parity": "passed",
        "rows_checked": rows_checked,
        "dates_checked": dates_checked,
        "validation_matches": int(split.validation["match_id"].nunique()),
        "tuning_matches": int(validation_parts.tuning["match_id"].nunique()),
        "calibration_matches": int(validation_parts.calibration["match_id"].nunique()),
        "hidden_final_test_matches": int(split.test["match_id"].nunique()),
        "first_validation_date": first_date,
        "last_validation_date": last_date,
        "max_absolute_feature_delta": max_absolute_delta,
        "same_day_history_excluded": True,
        "future_archive_rows_inert_until_eligible": True,
        "final_holdout_predictions_generated": False,
        "final_holdout_metrics_generated": False,
    }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, sort_keys=True), encoding="utf-8")
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
