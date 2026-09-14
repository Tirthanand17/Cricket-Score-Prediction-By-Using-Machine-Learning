"""Train and calibrate the frozen player-live T20 candidate without opening test."""

from __future__ import annotations

import json
from argparse import ArgumentParser
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd

from cricket_predictor.features.t20 import build_t20_first_innings_features
from cricket_predictor.modeling.evaluate import (
    checkpoint_metrics,
    interval_metrics,
    regression_metrics,
    stage_metrics,
)
from cricket_predictor.modeling.portable import save_t20_portable_bundle
from cricket_predictor.modeling.split import chronological_split, split_tuning_calibration
from cricket_predictor.modeling.t20 import (
    calibrate_t20_intervals,
    predict_t20,
    save_t20_bundle,
)
from cricket_predictor.modeling.t20_player_live import (
    FROZEN_HALF_LIFE_DAYS,
    train_frozen_t20_player_live_candidate,
)
from cricket_predictor.validation.data_quality import validate_normalized_frames


def main() -> None:
    parser = ArgumentParser()
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument(
        "--model-output",
        type=Path,
        default=Path("models/t20-player-live/model.joblib"),
    )
    parser.add_argument(
        "--portable-output-dir",
        type=Path,
        default=None,
        help="Optional directory for checksum-verifiable split model components.",
    )
    parser.add_argument(
        "--no-joblib",
        action="store_true",
        help="Do not write the legacy multi-gigabyte single-file joblib bundle.",
    )
    parser.add_argument(
        "--report-output",
        type=Path,
        default=Path("reports/t20_player_live_artifact.json"),
    )
    parser.add_argument("--half-life-days", type=float, default=FROZEN_HALF_LIFE_DAYS)
    args = parser.parse_args()
    if args.no_joblib and args.portable_output_dir is None:
        parser.error("--no-joblib requires --portable-output-dir")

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
    selection = split_tuning_calibration(split.validation)

    # Architecture/hyperparameters are already frozen. Tuning rows may now be
    # reused for fitting; calibration remains excluded from model fitting and
    # the final chronological test partition is never predicted here.
    fit_frame = pd.concat([split.train, selection.tuning], ignore_index=True)
    fit_frame = fit_frame.sort_values(["date", "match_id", "delivery_index"])

    bundle = train_frozen_t20_player_live_candidate(
        fit_frame,
        half_life_days=args.half_life_days,
    )
    calibration_fit = calibrate_t20_intervals(bundle, selection.calibration)
    prediction = predict_t20(bundle, selection.calibration)

    truth = selection.calibration["final_score"].to_numpy(dtype=float)
    point = prediction["point_prediction"].to_numpy(dtype=float)
    report = {
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "scope": (
            "frozen artifact fit on train+tuning; interval calibration on calibration; "
            "final holdout not predicted"
        ),
        "model_version": bundle.version,
        "features": bundle.features,
        "feature_count": len(bundle.features),
        "half_life_days": args.half_life_days,
        "fit_matches": int(fit_frame["match_id"].nunique()),
        "calibration_matches": int(selection.calibration["match_id"].nunique()),
        "hidden_test_matches": int(split.test["match_id"].nunique()),
        "fit_end_date": str(selection.tuning_end_date.date()),
        "calibration_end_date": str(split.validation_end_date.date()),
        "point_calibration_diagnostics": {
            "point": regression_metrics(truth, point),
            "by_stage": stage_metrics(selection.calibration, point),
            "at_fixed_checkpoints": checkpoint_metrics(selection.calibration, point),
        },
        "interval_calibration_fit": {
            "rows": calibration_fit.calibration_rows,
            "offsets": calibration_fit.offsets,
            "interval_50": interval_metrics(
                truth,
                prediction["q25"].to_numpy(dtype=float),
                prediction["q75"].to_numpy(dtype=float),
            ),
            "interval_80": interval_metrics(
                truth,
                prediction["q10"].to_numpy(dtype=float),
                prediction["q90"].to_numpy(dtype=float),
            ),
            "interval_90": interval_metrics(
                truth,
                prediction["q05"].to_numpy(dtype=float),
                prediction["q95"].to_numpy(dtype=float),
            ),
            "note": (
                "coverage is measured on the calibration data used to fit offsets; "
                "it is not independent test coverage"
            ),
        },
    }

    manifest_path = None
    if args.portable_output_dir is not None:
        manifest_path = save_t20_portable_bundle(bundle, args.portable_output_dir)
    if not args.no_joblib:
        save_t20_bundle(bundle, args.model_output)

    args.report_output.parent.mkdir(parents=True, exist_ok=True)
    args.report_output.write_text(
        json.dumps(report, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    print(json.dumps(report, indent=2, sort_keys=True))
    if not args.no_joblib:
        print(f"model={args.model_output}")
    if manifest_path is not None:
        print(f"portable_manifest={manifest_path}")


if __name__ == "__main__":
    main()
