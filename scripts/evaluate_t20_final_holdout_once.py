"""One-shot evaluation of the frozen T20 model on the final chronological holdout.

This script performs no model fitting, model selection, hyperparameter search, or
calibration. It consumes an already frozen portable model package, verifies exact
walk-forward player-feature parity on the final dates, then predicts the final
holdout once and writes an immutable historical evaluation report.
"""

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
from cricket_predictor.modeling.evaluate import (
    checkpoint_metrics,
    interval_metrics,
    regression_metrics,
    stage_metrics,
)
from cricket_predictor.modeling.portable import (
    predict_t20_portable_streaming,
    verify_t20_portable_bundle,
)
from cricket_predictor.modeling.split import chronological_split
from cricket_predictor.validation.data_quality import validate_normalized_frames

EXPECTED_FINAL_MATCHES = 1142


def _optional_id(value: object) -> str | None:
    if value is None or pd.isna(value):
        return None
    return str(value)


def _verify_final_player_parity(
    *,
    test_frame: pd.DataFrame,
    matches: pd.DataFrame,
    deliveries: pd.DataFrame,
) -> dict[str, object]:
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
    with_ids = test_frame.merge(
        identity,
        on=["match_id", "delivery_index"],
        how="left",
        validate="one_to_one",
    )
    with_ids["date"] = pd.to_datetime(with_ids["date"], errors="raise").dt.normalize()
    with_ids = with_ids.sort_values(["date", "match_id", "delivery_index"])

    cursor = T20PlayerWalkForwardContext.from_frames(
        matches=matches,
        deliveries=deliveries,
    )
    rows_checked = 0
    dates_checked = 0
    max_absolute_delta = 0.0

    for prediction_date, group in with_ids.groupby("date", sort=True):
        date = pd.Timestamp(prediction_date).normalize()
        context = cursor.context_for(date)
        if context.before_date != str(date.date()):
            raise AssertionError("final walk-forward context cutoff does not match date")
        latest = cursor.latest_applied_date
        if latest is not None and pd.Timestamp(latest) >= date:
            raise AssertionError("same-day/future player history entered final context")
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
                        "final walk-forward serving parity failure: "
                        f"date={date.date()} match={row.match_id} "
                        f"delivery={row.delivery_index} feature={feature} "
                        f"expected={expected_value} actual={actual_value}"
                    )
            rows_checked += 1

    return {
        "status": "passed",
        "rows_checked": rows_checked,
        "dates_checked": dates_checked,
        "max_absolute_feature_delta": max_absolute_delta,
        "same_day_history_excluded": True,
        "future_history_excluded": True,
    }


def _fixed_targets(
    *,
    point: dict[str, float],
    checkpoints: dict[str, dict[str, float]],
    coverage_90: float,
) -> dict[str, object]:
    after_10 = checkpoints["after_10_overs"]
    after_15 = checkpoints["after_15_overs"]
    after_18 = checkpoints["after_18_overs"]
    return {
        "preregistered_before_final_predictions": True,
        "overall_within_20_runs": {
            "target": 0.90,
            "value": float(point["within_20_runs"]),
            "met": float(point["within_20_runs"]) >= 0.90,
        },
        "after_10_overs_within_30_runs": {
            "target": 0.90,
            "value": float(after_10["within_30_runs"]),
            "met": float(after_10["within_30_runs"]) >= 0.90,
        },
        "after_15_overs_within_20_runs": {
            "target": 0.90,
            "value": float(after_15["within_20_runs"]),
            "met": float(after_15["within_20_runs"]) >= 0.90,
        },
        "after_18_overs_within_20_runs": {
            "target": 0.90,
            "value": float(after_18["within_20_runs"]),
            "met": float(after_18["within_20_runs"]) >= 0.90,
        },
        "interval_90_coverage": {
            "target_range": [0.88, 0.92],
            "value": coverage_90,
            "met": 0.88 <= coverage_90 <= 0.92,
        },
        "generic_90_percent_accuracy_claim_allowed": False,
        "claim_rule": (
            "Always name the error tolerance, interval coverage, and innings checkpoint. "
            "Never describe a tolerance hit rate or interval coverage as generic accuracy."
        ),
    }


def main() -> None:
    parser = ArgumentParser()
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--portable-model-dir", type=Path, required=True)
    parser.add_argument(
        "--predictions-output",
        type=Path,
        default=Path("reports/t20_final_holdout_predictions.parquet"),
    )
    parser.add_argument(
        "--report-output",
        type=Path,
        default=Path("reports/t20_final_holdout_report.json"),
    )
    parser.add_argument(
        "--confirmation",
        required=True,
        help="Must equal OPEN-1142-FINAL to make final-holdout predictions.",
    )
    args = parser.parse_args()

    if args.confirmation != "OPEN-1142-FINAL":
        raise SystemExit("final holdout is locked; confirmation token did not match")

    manifest = verify_t20_portable_bundle(args.portable_model_dir)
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
    test = split.test.sort_values(["date", "match_id", "delivery_index"]).reset_index(drop=True)
    final_matches = int(test["match_id"].nunique())
    if final_matches != EXPECTED_FINAL_MATCHES:
        raise SystemExit(
            f"final holdout match count drifted: expected={EXPECTED_FINAL_MATCHES} "
            f"observed={final_matches}"
        )
    if list(manifest["features"]) != list(
        feature for feature in manifest["features"] if feature in test.columns
    ):
        raise SystemExit("final feature frame does not satisfy frozen model contract")

    # This is the last fail-closed gate before the irreversible final predictions.
    parity = _verify_final_player_parity(
        test_frame=test,
        matches=matches,
        deliveries=deliveries,
    )
    if float(parity["max_absolute_feature_delta"]) != 0.0:
        raise SystemExit("final serving parity was not exact")

    # FINAL HOLDOUT EXPOSURE STARTS HERE. No model choices may change after this call.
    prediction = predict_t20_portable_streaming(
        args.portable_model_dir,
        test,
        verify=False,
    )

    truth = test["final_score"].to_numpy(dtype=float)
    point_values = prediction["point_prediction"].to_numpy(dtype=float)
    point_report = regression_metrics(truth, point_values)
    stage_report = stage_metrics(test, point_values)
    checkpoint_report = checkpoint_metrics(test, point_values)
    interval_50 = interval_metrics(
        truth,
        prediction["q25"].to_numpy(dtype=float),
        prediction["q75"].to_numpy(dtype=float),
    )
    interval_80 = interval_metrics(
        truth,
        prediction["q10"].to_numpy(dtype=float),
        prediction["q90"].to_numpy(dtype=float),
    )
    interval_90 = interval_metrics(
        truth,
        prediction["q05"].to_numpy(dtype=float),
        prediction["q95"].to_numpy(dtype=float),
    )

    archive_columns = [
        "match_id",
        "date",
        "delivery_index",
        "legal_balls",
        "current_runs",
        "current_wickets",
        "final_score",
    ]
    archived = pd.concat(
        [
            test[archive_columns].reset_index(drop=True),
            prediction.reset_index(drop=True).drop(columns=["current_runs"]),
        ],
        axis=1,
    )

    args.predictions_output.parent.mkdir(parents=True, exist_ok=True)
    archived.to_parquet(args.predictions_output, index=False)

    coverage_90 = float(interval_90["coverage"])
    report: dict[str, object] = {
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "scope": "one-shot frozen historical T20 final chronological holdout",
        "final_holdout_opened": True,
        "post_holdout_model_selection_allowed": False,
        "model_version": str(manifest["model_version"]),
        "portable_format_version": int(manifest["format_version"]),
        "feature_count": len(manifest["features"]),
        "rows": int(len(test)),
        "matches": final_matches,
        "date_start": str(pd.to_datetime(test["date"]).min().date()),
        "date_end": str(pd.to_datetime(test["date"]).max().date()),
        "validation_end_date": str(split.validation_end_date.date()),
        "player_serving_parity": parity,
        "point": point_report,
        "by_stage": stage_report,
        "at_fixed_checkpoints": checkpoint_report,
        "interval_50": interval_50,
        "interval_80": interval_80,
        "interval_90": interval_90,
        "fixed_targets": _fixed_targets(
            point=point_report,
            checkpoints=checkpoint_report,
            coverage_90=coverage_90,
        ),
    }
    args.report_output.parent.mkdir(parents=True, exist_ok=True)
    args.report_output.write_text(
        json.dumps(report, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    print(json.dumps(report, indent=2, sort_keys=True))
    print(f"predictions={args.predictions_output}")
    print(f"report={args.report_output}")


if __name__ == "__main__":
    main()
