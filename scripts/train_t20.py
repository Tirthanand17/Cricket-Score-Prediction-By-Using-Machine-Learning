"""Train and evaluate the first T20 innings-total model family."""

from __future__ import annotations

import json
from argparse import ArgumentParser
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd

from cricket_predictor.features.context_store import build_t20_context_store
from cricket_predictor.features.t20 import build_t20_first_innings_features
from cricket_predictor.modeling.evaluate import interval_metrics, regression_metrics, stage_metrics
from cricket_predictor.modeling.split import chronological_split
from cricket_predictor.modeling.t20 import predict_t20, save_t20_bundle, train_t20_models
from cricket_predictor.validation.data_quality import validate_normalized_frames


def _evaluate(frame: pd.DataFrame, prediction_frame: pd.DataFrame) -> dict[str, object]:
    truth = frame["final_score"].to_numpy()
    point = prediction_frame["point_prediction"].to_numpy()
    return {
        "point": regression_metrics(truth, point),
        "by_stage": stage_metrics(frame, point),
        "interval_50": interval_metrics(
            truth,
            prediction_frame["q25"].to_numpy(),
            prediction_frame["q75"].to_numpy(),
        ),
        "interval_80": interval_metrics(
            truth,
            prediction_frame["q10"].to_numpy(),
            prediction_frame["q90"].to_numpy(),
        ),
        "interval_90": interval_metrics(
            truth,
            prediction_frame["q05"].to_numpy(),
            prediction_frame["q95"].to_numpy(),
        ),
    }


def main() -> None:
    parser = ArgumentParser()
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=Path("models/t20"))
    parser.add_argument(
        "--final-test",
        action="store_true",
        help=(
            "After model choices are frozen, retrain on train+validation and evaluate "
            "once on test."
        ),
    )
    args = parser.parse_args()

    matches = pd.read_parquet(args.data_dir / "matches.parquet")
    innings = pd.read_parquet(args.data_dir / "innings.parquet")
    deliveries = pd.read_parquet(args.data_dir / "deliveries.parquet")
    quality = validate_normalized_frames(
        matches=matches,
        innings=innings,
        deliveries=deliveries,
    )

    features = build_t20_first_innings_features(
        matches=matches,
        innings=innings,
        deliveries=deliveries,
    )
    split = chronological_split(features)

    selection_context = build_t20_context_store(
        matches=matches,
        innings=innings,
        as_of_date=split.train_end_date,
    )
    selection_bundle = train_t20_models(
        split.train,
        context_store=selection_context,
    )
    validation_predictions = predict_t20(selection_bundle, split.validation)
    validation_report = _evaluate(split.validation, validation_predictions)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    report: dict[str, object] = {
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "quality": {
            "matches": quality.match_count,
            "innings": quality.innings_count,
            "deliveries": quality.delivery_count,
        },
        "feature_rows": len(features),
        "split": {
            "train_end_date": str(split.train_end_date.date()),
            "validation_end_date": str(split.validation_end_date.date()),
            "train_matches": int(split.train["match_id"].nunique()),
            "validation_matches": int(split.validation["match_id"].nunique()),
            "test_matches": int(split.test["match_id"].nunique()),
        },
        "selection_model_version": selection_bundle.version,
        "selection_context_as_of": selection_context.as_of_date,
        "validation": validation_report,
        "final_test_exposed": bool(args.final_test),
    }

    save_t20_bundle(selection_bundle, args.output_dir / "selection_model.joblib")

    if args.final_test:
        final_training = pd.concat([split.train, split.validation], ignore_index=True)
        final_context = build_t20_context_store(
            matches=matches,
            innings=innings,
            as_of_date=split.validation_end_date,
        )
        final_bundle = train_t20_models(
            final_training,
            context_store=final_context,
        )
        test_predictions = predict_t20(final_bundle, split.test)
        report["final_model_version"] = final_bundle.version
        report["final_context_as_of"] = final_context.as_of_date
        report["test"] = _evaluate(split.test, test_predictions)
        save_t20_bundle(final_bundle, args.output_dir / "final_model.joblib")

    (args.output_dir / "evaluation.json").write_text(
        json.dumps(report, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
