"""Compare the final global player-prior T20 feature variants on tuning data only."""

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


def _fit_predict(
    train: pd.DataFrame,
    evaluation: pd.DataFrame,
    features: list[str],
    *,
    half_life_days: float,
) -> np.ndarray:
    model = _model()
    model.fit(
        train[features],
        _remaining_target(train),
        sample_weight=build_training_sample_weights(
            train,
            half_life_days=half_life_days,
        ),
    )
    remaining = np.maximum(model.predict(evaluation[features]), 0.0)
    return evaluation["current_runs"].to_numpy(dtype=float) + remaining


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
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("reports/t20_player_variant_comparison.json"),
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

    player_features = [*T20_STATE_FEATURES, *PLAYER_NUMERIC_FEATURES]
    player_live_features = [
        *T20_STATE_FEATURES,
        *T20_LIVE_DERIVED_FEATURES,
        *PLAYER_NUMERIC_FEATURES,
    ]
    candidates = {
        "global_state_plus_player_extra_trees": player_features,
        "global_state_plus_live_plus_player_extra_trees": player_live_features,
    }

    results: dict[str, object] = {}
    for name, features in candidates.items():
        prediction = _fit_predict(
            split.train,
            selection.tuning,
            features,
            half_life_days=args.half_life_days,
        )
        results[name] = {
            "feature_count": len(features),
            "features": features,
            **_evaluate(selection.tuning, prediction),
        }

    ranking_by_mae = sorted(
        results,
        key=lambda name: float(results[name]["point"]["mae"]),
    )
    ranking_by_within_20 = sorted(
        results,
        key=lambda name: float(results[name]["point"]["within_20_runs"]),
        reverse=True,
    )
    ranking_after_6_overs = sorted(
        results,
        key=lambda name: float(
            results[name]["at_fixed_checkpoints"]["after_6_overs"]["mae"]
        ),
    )
    ranking_after_10_overs = sorted(
        results,
        key=lambda name: float(
            results[name]["at_fixed_checkpoints"]["after_10_overs"]["mae"]
        ),
    )

    report = {
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "scope": "archived historical tuning data only; calibration and final holdout untouched",
        "train_matches": int(split.train["match_id"].nunique()),
        "tuning_matches": int(selection.tuning["match_id"].nunique()),
        "calibration_matches": int(selection.calibration["match_id"].nunique()),
        "hidden_test_matches": int(split.test["match_id"].nunique()),
        "half_life_days": args.half_life_days,
        "ranking_by_mae": ranking_by_mae,
        "ranking_by_within_20": ranking_by_within_20,
        "ranking_after_6_overs_by_mae": ranking_after_6_overs,
        "ranking_after_10_overs_by_mae": ranking_after_10_overs,
        "results": results,
    }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, sort_keys=True), encoding="utf-8")
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
