"""Train, tune, calibrate, and evaluate the T20 second-innings model family."""

from __future__ import annotations

import gc
import json
from argparse import ArgumentParser
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd

from cricket_predictor.features.t20_chase import build_t20_second_innings_features
from cricket_predictor.modeling.evaluate import (
    checkpoint_metrics,
    interval_metrics,
    regression_metrics,
    stage_metrics,
)
from cricket_predictor.modeling.split import chronological_split, split_tuning_calibration
from cricket_predictor.modeling.t20_chase import (
    calibrate_t20_chase_intervals,
    predict_t20_chase,
    save_t20_chase_bundle,
    train_t20_chase_models,
    tune_t20_chase_ensemble,
)
from cricket_predictor.validation.data_quality import validate_normalized_frames


def _evaluate(frame: pd.DataFrame, prediction_frame: pd.DataFrame) -> dict[str, object]:
    truth = frame["final_score"].to_numpy(dtype=float)
    point = prediction_frame["point_prediction"].to_numpy(dtype=float)
    return {
        "point": regression_metrics(truth, point),
        "by_stage": stage_metrics(frame, point),
        "at_fixed_checkpoints": checkpoint_metrics(frame, point),
        "interval_50": interval_metrics(
            truth,
            prediction_frame["q25"].to_numpy(dtype=float),
            prediction_frame["q75"].to_numpy(dtype=float),
        ),
        "interval_80": interval_metrics(
            truth,
            prediction_frame["q10"].to_numpy(dtype=float),
            prediction_frame["q90"].to_numpy(dtype=float),
        ),
        "interval_90": interval_metrics(
            truth,
            prediction_frame["q05"].to_numpy(dtype=float),
            prediction_frame["q95"].to_numpy(dtype=float),
        ),
    }


def _prediction_export(frame: pd.DataFrame, predictions: pd.DataFrame) -> pd.DataFrame:
    metadata = frame[
        [
            "match_id",
            "date",
            "legal_balls",
            "current_runs",
            "target_runs",
            "runs_required",
            "final_score",
            "batting_team",
            "bowling_team",
            "venue",
        ]
    ].reset_index(drop=True)
    forecast = predictions.reset_index(drop=True).drop(
        columns=["current_runs"],
        errors="ignore",
    )
    return pd.concat([metadata, forecast], axis=1)


def _split_metadata(split: object, selection: object) -> dict[str, object]:
    return {
        "train_end_date": str(split.train_end_date.date()),
        "tuning_end_date": str(selection.tuning_end_date.date()),
        "validation_end_date": str(split.validation_end_date.date()),
        "train_matches": int(split.train["match_id"].nunique()),
        "tuning_matches": int(selection.tuning["match_id"].nunique()),
        "calibration_matches": int(selection.calibration["match_id"].nunique()),
        "test_matches": int(split.test["match_id"].nunique()),
    }


def _load_frozen_selection_report(
    path: Path,
    *,
    resource_profile: str,
    standard_target_only: bool,
    feature_rows: int,
    feature_matches: int,
    split_metadata: dict[str, object],
) -> dict[str, object]:
    frozen = json.loads(path.read_text(encoding="utf-8"))
    if frozen.get("final_test_exposed"):
        raise ValueError("frozen selection report must not contain exposed final-test results")
    if frozen.get("resource_profile") != resource_profile:
        raise ValueError("frozen selection resource profile does not match this run")
    if frozen.get("standard_target_only") != standard_target_only:
        raise ValueError("frozen selection target contract does not match this run")
    if int(frozen.get("feature_rows", -1)) != feature_rows:
        raise ValueError("frozen selection feature-row count does not match this run")
    if int(frozen.get("feature_matches", -1)) != feature_matches:
        raise ValueError("frozen selection match count does not match this run")
    if frozen.get("split") != split_metadata:
        raise ValueError("frozen selection chronological split does not match this run")
    for key in ("tuning", "calibration", "ensemble_weights", "selection_model_version"):
        if key not in frozen:
            raise ValueError(f"frozen selection report is missing required key: {key}")
    return frozen


def main() -> None:
    parser = ArgumentParser()
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=Path("models/t20_chase"))
    parser.add_argument("--tuning-fraction", type=float, default=0.60)
    parser.add_argument("--ensemble-step", type=float, default=0.05)
    parser.add_argument("--half-life-days", type=float, default=730.0)
    parser.add_argument(
        "--resource-profile",
        choices=("standard", "codespace"),
        default="standard",
        help="Use the memory-bounded Codespaces profile for constrained research VMs.",
    )
    parser.add_argument(
        "--include-revised-targets",
        action="store_true",
        help=(
            "Research-only override. By default DLS/revised-target chases are excluded "
            "because the normalized archive does not timestamp target revisions."
        ),
    )
    parser.add_argument(
        "--no-save-model",
        action="store_true",
        help=(
            "Run selection/calibration research without persisting large model joblibs. "
            "Evaluation reports are still written."
        ),
    )
    parser.add_argument(
        "--final-test",
        action="store_true",
        help=(
            "Expose the untouched chronological test set once model design is frozen. "
            "This writes final_holdout_predictions.parquet and the holdout report."
        ),
    )
    parser.add_argument(
        "--frozen-selection-report",
        type=Path,
        help=(
            "Reuse previously frozen tuning/calibration evidence during a final-test run. "
            "This avoids holding a second full model bundle in constrained memory."
        ),
    )
    args = parser.parse_args()

    if args.frozen_selection_report and not args.final_test:
        parser.error("--frozen-selection-report requires --final-test")
    if args.frozen_selection_report and not args.no_save_model:
        parser.error("--frozen-selection-report currently requires --no-save-model")

    print("Loading normalized T20 data...", flush=True)
    matches = pd.read_parquet(args.data_dir / "matches.parquet")
    innings = pd.read_parquet(args.data_dir / "innings.parquet")
    deliveries = pd.read_parquet(args.data_dir / "deliveries.parquet")
    quality = validate_normalized_frames(
        matches=matches,
        innings=innings,
        deliveries=deliveries,
    )

    print("Building leakage-safe second-innings states...", flush=True)
    features = build_t20_second_innings_features(
        matches=matches,
        innings=innings,
        deliveries=deliveries,
        standard_target_only=not args.include_revised_targets,
    )
    split = chronological_split(features)
    selection = split_tuning_calibration(
        split.validation,
        tuning_fraction=args.tuning_fraction,
    )
    split_info = _split_metadata(split, selection)
    feature_rows = len(features)
    feature_matches = int(features["match_id"].nunique())
    print(
        "Feature rows: "
        f"{feature_rows:,} across {feature_matches:,} matches; "
        f"training rows: {len(split.train):,}; resource profile: {args.resource_profile}",
        flush=True,
    )

    selection_bundle = None
    if args.frozen_selection_report:
        print(
            f"Reusing frozen selection evidence: {args.frozen_selection_report}",
            flush=True,
        )
        frozen = _load_frozen_selection_report(
            args.frozen_selection_report,
            resource_profile=args.resource_profile,
            standard_target_only=not args.include_revised_targets,
            feature_rows=feature_rows,
            feature_matches=feature_matches,
            split_metadata=split_info,
        )
        tuning_report = frozen["tuning"]
        calibration_report = frozen["calibration"]
        ensemble_weights = frozen["ensemble_weights"]
        selection_model_version = frozen["selection_model_version"]
        interval_offsets = frozen.get("interval_calibration_offsets")
    else:
        selection_bundle = train_t20_chase_models(
            split.train,
            half_life_days=args.half_life_days,
            resource_profile=args.resource_profile,
        )
        print("Tuning stage-specific ensemble weights...", flush=True)
        tune_t20_chase_ensemble(
            selection_bundle,
            selection.tuning,
            step=args.ensemble_step,
        )

        tuning_predictions = predict_t20_chase(
            selection_bundle,
            selection.tuning,
            apply_calibration=False,
        )
        tuning_report = _evaluate(selection.tuning, tuning_predictions)

        print("Calibrating prediction intervals...", flush=True)
        calibrate_t20_chase_intervals(selection_bundle, selection.calibration)
        calibration_predictions = predict_t20_chase(
            selection_bundle,
            selection.calibration,
        )
        calibration_report = _evaluate(selection.calibration, calibration_predictions)
        ensemble_weights = {
            stage: dict(weights)
            for stage, weights in selection_bundle.ensemble_weights.items()
        }
        selection_model_version = selection_bundle.version
        interval_offsets = (
            selection_bundle.calibration.offsets
            if selection_bundle.calibration
            else None
        )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    report: dict[str, object] = {
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "scope": "archived historical T20 second-innings terminal-score forecasting",
        "target": "terminal second-innings total",
        "standard_target_only": not args.include_revised_targets,
        "resource_profile": args.resource_profile,
        "quality": {
            "matches": quality.match_count,
            "innings": quality.innings_count,
            "deliveries": quality.delivery_count,
        },
        "feature_rows": feature_rows,
        "feature_matches": feature_matches,
        "split": split_info,
        "selection_model_version": selection_model_version,
        "selection_model_saved": False if args.frozen_selection_report else not args.no_save_model,
        "selection_source": (
            str(args.frozen_selection_report) if args.frozen_selection_report else "trained_in_run"
        ),
        "ensemble_weights": ensemble_weights,
        "interval_calibration_offsets": interval_offsets,
        "tuning": tuning_report,
        "calibration": calibration_report,
        "final_test_exposed": bool(args.final_test),
    }

    if not args.no_save_model and selection_bundle is not None:
        save_t20_chase_bundle(
            selection_bundle,
            args.output_dir / "selection_model.joblib",
        )

    if args.final_test:
        if selection_bundle is not None:
            del selection_bundle
            gc.collect()
            print("Released selection model bundle before final training.", flush=True)

        final_training = pd.concat([split.train, selection.tuning], ignore_index=True)
        print("Training frozen final candidate once for holdout evaluation...", flush=True)
        final_bundle = train_t20_chase_models(
            final_training,
            half_life_days=args.half_life_days,
            resource_profile=args.resource_profile,
        )
        final_bundle.ensemble_weights = {
            stage: dict(weights)
            for stage, weights in ensemble_weights.items()
        }
        calibrate_t20_chase_intervals(final_bundle, selection.calibration)

        test_predictions = predict_t20_chase(final_bundle, split.test)
        report["final_model_version"] = final_bundle.version
        report["test"] = _evaluate(split.test, test_predictions)

        _prediction_export(split.test, test_predictions).to_parquet(
            args.output_dir / "final_holdout_predictions.parquet",
            index=False,
        )
        if not args.no_save_model:
            save_t20_chase_bundle(final_bundle, args.output_dir / "final_model.joblib")

    (args.output_dir / "evaluation.json").write_text(
        json.dumps(report, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
