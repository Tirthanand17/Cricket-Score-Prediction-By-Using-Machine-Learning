"""Validate one frozen player-prior T20 candidate on the held-back calibration period."""

from __future__ import annotations

import json
from argparse import ArgumentParser
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesRegressor

from cricket_predictor.features.derived import T20_LIVE_DERIVED_FEATURES
from cricket_predictor.features.player_history import PLAYER_NUMERIC_FEATURES
from cricket_predictor.features.t20 import T20_STATE_FEATURES, build_t20_first_innings_features
from cricket_predictor.modeling.ensemble import build_training_sample_weights
from cricket_predictor.modeling.evaluate import (
    checkpoint_metrics,
    regression_metrics,
    stage_metrics,
)
from cricket_predictor.modeling.split import chronological_split, split_tuning_calibration
from cricket_predictor.validation.data_quality import validate_normalized_frames

CANDIDATES = {
    "player": [*T20_STATE_FEATURES, *PLAYER_NUMERIC_FEATURES],
    "player_live": [
        *T20_STATE_FEATURES,
        *T20_LIVE_DERIVED_FEATURES,
        *PLAYER_NUMERIC_FEATURES,
    ],
}


def _model() -> ExtraTreesRegressor:
    return ExtraTreesRegressor(
        n_estimators=400,
        min_samples_leaf=2,
        max_features=0.85,
        bootstrap=False,
        random_state=43,
        n_jobs=-1,
    )


def _remaining_target(frame: pd.DataFrame) -> np.ndarray:
    target = (
        frame["final_score"].to_numpy(dtype=float)
        - frame["current_runs"].to_numpy(dtype=float)
    )
    if np.any(target < 0):
        raise ValueError("final score cannot be below current score")
    return target


def _predict(
    model: ExtraTreesRegressor,
    frame: pd.DataFrame,
    features: list[str],
) -> np.ndarray:
    remaining = np.maximum(model.predict(frame[features]), 0.0)
    return frame["current_runs"].to_numpy(dtype=float) + remaining


def _evaluate(frame: pd.DataFrame, prediction: np.ndarray) -> dict[str, object]:
    return {
        "point": regression_metrics(
            frame["final_score"].to_numpy(dtype=float),
            prediction,
        ),
        "by_stage": stage_metrics(frame, prediction),
        "at_fixed_checkpoints": checkpoint_metrics(frame, prediction),
    }


def main() -> None:
    parser = ArgumentParser()
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--candidate", choices=sorted(CANDIDATES), required=True)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("reports/t20_player_calibration.json"),
    )
    parser.add_argument("--half-life-days", type=float, default=730.0)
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
    selection = split_tuning_calibration(split.validation)
    features = list(CANDIDATES[args.candidate])

    model = _model()
    model.fit(
        split.train[features],
        _remaining_target(split.train),
        sample_weight=build_training_sample_weights(
            split.train,
            half_life_days=args.half_life_days,
        ),
    )

    tuning_prediction = _predict(model, selection.tuning, features)
    calibration_prediction = _predict(model, selection.calibration, features)

    report = {
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "scope": "frozen candidate confirmation; final holdout untouched",
        "candidate": args.candidate,
        "feature_count": len(features),
        "features": features,
        "half_life_days": args.half_life_days,
        "train_matches": int(split.train["match_id"].nunique()),
        "tuning_matches": int(selection.tuning["match_id"].nunique()),
        "calibration_matches": int(selection.calibration["match_id"].nunique()),
        "hidden_test_matches": int(split.test["match_id"].nunique()),
        "train_end_date": str(split.train_end_date.date()),
        "tuning_end_date": str(selection.tuning_end_date.date()),
        "calibration_end_date": str(split.validation_end_date.date()),
        "tuning": _evaluate(selection.tuning, tuning_prediction),
        "calibration": _evaluate(selection.calibration, calibration_prediction),
    }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, sort_keys=True), encoding="utf-8")
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
