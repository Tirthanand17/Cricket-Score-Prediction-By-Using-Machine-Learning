"""One-shot evaluation of the frozen T20 model on the final chronological holdout.

This script performs no model fitting, model selection, hyperparameter search, or
calibration. It consumes an already frozen portable model package, verifies exact
walk-forward player-feature parity on the final dates, then predicts the final
holdout once and writes an immutable historical evaluation report.
"""

from __future__ import annotations

import hashlib
import json
from argparse import ArgumentParser
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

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
EXPECTED_PROTOCOL = "t20-final-holdout-one-shot-v1"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _optional_id(value: object) -> str | None:
    if value is None or pd.isna(value):
        return None
    return str(value)


def _load_evaluation_lock(path: Path) -> dict[str, Any]:
    lock = json.loads(path.read_text(encoding="utf-8"))
    if lock.get("protocol") != EXPECTED_PROTOCOL:
        raise SystemExit("final evaluation protocol lock is not recognized")
    if lock.get("created_before_final_holdout_open") is not True:
        raise SystemExit("final evaluation lock is not marked as preregistered")
    if int(lock.get("final_holdout_expected_matches", -1)) != EXPECTED_FINAL_MATCHES:
        raise SystemExit("final evaluation lock match count drifted")
    if lock.get("post_holdout_model_selection_allowed") is not False:
        raise SystemExit("final evaluation lock must forbid post-holdout model selection")
    if lock.get("generic_90_percent_accuracy_claim_allowed") is not False:
        raise SystemExit("final evaluation lock must forbid generic 90% accuracy claims")
    return lock


def _verify_locked_artifact(
    *,
    manifest: dict[str, Any],
    evaluation_lock: dict[str, Any],
) -> None:
    frozen = evaluation_lock["frozen_artifact"]
    checks = {
        "model_version": str(manifest["model_version"]) == str(frozen["model_version"]),
        "package_bytes": int(manifest["package_bytes"]) == int(frozen["package_bytes"]),
        "feature_count": len(manifest["features"]) == int(frozen["feature_count"]),
    }
    failed = [name for name, passed in checks.items() if not passed]
    if failed:
        raise SystemExit(f"frozen artifact does not match preregistration lock: {failed}")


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


def _evaluate_preregistered_targets(
    *,
    evaluation_lock: dict[str, Any],
    checkpoints: dict[str, dict[str, float]],
    coverage_90: float,
) -> dict[str, object]:
    targets = evaluation_lock["preregistered_targets"]
    after_10 = checkpoints["after_10_overs"]
    after_15 = checkpoints["after_15_overs"]
    after_18 = checkpoints["after_18_overs"]

    target_10 = float(targets["after_10_overs_within_30_runs"]["minimum"])
    target_15 = float(targets["after_15_overs_within_20_runs"]["minimum"])
    target_18 = float(targets["after_18_overs_within_20_runs"]["minimum"])
    coverage_min = float(targets["interval_90_coverage"]["minimum"])
    coverage_max = float(targets["interval_90_coverage"]["maximum"])

    value_10 = float(after_10["within_30_runs"])
    value_15 = float(after_15["within_20_runs"])
    value_18 = float(after_18["within_20_runs"])
    return {
        "preregistered_before_final_predictions": True,
        "after_10_overs_within_30_runs": {
            "minimum": target_10,
            "value": value_10,
            "met": value_10 >= target_10,
        },
        "after_15_overs_within_20_runs": {
            "minimum": target_15,
            "value": value_15,
            "met": value_15 >= target_15,
        },
        "after_18_overs_within_20_runs": {
            "minimum": target_18,
            "value": value_18,
            "met": value_18 >= target_18,
        },
        "interval_90_coverage": {
            "target_range": [coverage_min, coverage_max],
            "value": coverage_90,
            "met": coverage_min <= coverage_90 <= coverage_max,
        },
        "generic_90_percent_accuracy_claim_allowed": False,
        "claim_rule": str(evaluation_lock["claim_rule"]),
    }


def main() -> None:
    parser = ArgumentParser()
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--portable-model-dir", type=Path, required=True)
    parser.add_argument(
        "--evaluation-lock",
        type=Path,
        default=Path("config/t20_final_holdout_evaluation_lock.json"),
    )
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

    evaluation_lock = _load_evaluation_lock(args.evaluation_lock)
    manifest = verify_t20_portable_bundle(args.portable_model_dir)
    _verify_locked_artifact(manifest=manifest, evaluation_lock=evaluation_lock)

    matches = pd.read_parquet(args.data_dir / "matches.parquet")
    innings = pd.read_parquet(args.data_dir / "innings.parquet")
    deliveries = pd.read_parquet(args.data_dir / "deliveries.parquet")
    validate_normalized_frames(matches=matches, innings=innings, deliveries=deliveries)

    expected_source_matches = int(evaluation_lock["dataset"]["normalized_source_matches"])
    observed_source_matches = int(matches["match_id"].nunique())
    if observed_source_matches != expected_source_matches:
        raise SystemExit(
            "normalized source match count drifted: "
            f"expected={expected_source_matches} observed={observed_source_matches}"
        )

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
    missing_features = sorted(set(manifest["features"]) - set(test.columns))
    if missing_features:
        raise SystemExit(f"final feature frame is missing frozen features: {missing_features}")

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

    dataset_manifest_path = args.data_dir / "dataset_manifest.json"
    portable_manifest_path = args.portable_model_dir / "manifest.json"
    coverage_90 = float(interval_90["coverage"])
    report: dict[str, object] = {
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "scope": "one-shot frozen historical T20 final chronological holdout",
        "final_holdout_opened": True,
        "post_holdout_model_selection_allowed": False,
        "evaluation_protocol": str(evaluation_lock["protocol"]),
        "evaluation_lock_sha256": _sha256(args.evaluation_lock),
        "model_version": str(manifest["model_version"]),
        "portable_format_version": int(manifest["format_version"]),
        "portable_manifest_sha256": _sha256(portable_manifest_path),
        "portable_package_bytes": int(manifest["package_bytes"]),
        "feature_count": len(manifest["features"]),
        "dataset_manifest_sha256": (
            _sha256(dataset_manifest_path) if dataset_manifest_path.is_file() else None
        ),
        "predictions_sha256": _sha256(args.predictions_output),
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
        "fixed_targets": _evaluate_preregistered_targets(
            evaluation_lock=evaluation_lock,
            checkpoints=checkpoint_report,
            coverage_90=coverage_90,
        ),
        "preregistration": evaluation_lock,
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
