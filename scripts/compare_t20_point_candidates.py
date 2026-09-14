"""Compare focused T20 point-model candidates on chronological tuning data only."""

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
from cricket_predictor.modeling.ensemble import (
    STAGES,
    build_training_sample_weights,
    stage_labels,
)
from cricket_predictor.modeling.evaluate import (
    checkpoint_metrics,
    regression_metrics,
    stage_metrics,
)
from cricket_predictor.modeling.split import chronological_split, split_tuning_calibration
from cricket_predictor.validation.data_quality import validate_normalized_frames


def _new_model(*, random_state: int) -> ExtraTreesRegressor:
    return ExtraTreesRegressor(
        n_estimators=400,
        min_samples_leaf=2,
        max_features=0.85,
        bootstrap=False,
        random_state=random_state,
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


def _fit_global(
    train: pd.DataFrame,
    tuning: pd.DataFrame,
    features: list[str],
    *,
    half_life_days: float,
) -> np.ndarray:
    model = _new_model(random_state=43)
    model.fit(
        train[features],
        _remaining_target(train),
        sample_weight=build_training_sample_weights(
            train,
            half_life_days=half_life_days,
        ),
    )
    remaining = np.maximum(model.predict(tuning[features]), 0.0)
    return tuning["current_runs"].to_numpy(dtype=float) + remaining


def _fit_stage_specialists(
    train: pd.DataFrame,
    tuning: pd.DataFrame,
    features: list[str],
    *,
    half_life_days: float,
) -> np.ndarray:
    train_stage = stage_labels(train["legal_balls"])
    tuning_stage = stage_labels(tuning["legal_balls"])
    output = np.zeros(len(tuning), dtype=float)

    for index, stage in enumerate(STAGES):
        train_mask = train_stage == stage
        tuning_mask = tuning_stage == stage
        stage_train = train.loc[train_mask]
        if stage_train.empty or not int(tuning_mask.sum()):
            continue

        model = _new_model(random_state=100 + index)
        model.fit(
            stage_train[features],
            _remaining_target(stage_train),
            sample_weight=build_training_sample_weights(
                stage_train,
                half_life_days=half_life_days,
            ),
        )
        remaining = np.maximum(model.predict(tuning.loc[tuning_mask, features]), 0.0)
        output[tuning_mask] = (
            tuning.loc[tuning_mask, "current_runs"].to_numpy(dtype=float) + remaining
        )

    if np.any(output <= 0):
        raise RuntimeError("stage-specialist prediction coverage is incomplete")
    return output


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
        default=Path("reports/t20_point_candidate_comparison.json"),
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

    state_features = list(T20_STATE_FEATURES)
    live_features = [*T20_STATE_FEATURES, *T20_LIVE_DERIVED_FEATURES]
    player_features = [*T20_STATE_FEATURES, *PLAYER_NUMERIC_FEATURES]
    candidates = {
        "global_state_extra_trees": (
            "global",
            state_features,
        ),
        "global_state_plus_live_extra_trees": (
            "global",
            live_features,
        ),
        "global_state_plus_player_extra_trees": (
            "global",
            player_features,
        ),
        "stage_state_extra_trees": (
            "stage_specialists",
            state_features,
        ),
        "stage_state_plus_live_extra_trees": (
            "stage_specialists",
            live_features,
        ),
        "stage_state_plus_player_extra_trees": (
            "stage_specialists",
            player_features,
        ),
    }

    results: dict[str, object] = {}
    for name, (scope, features) in candidates.items():
        if scope == "global":
            prediction = _fit_global(
                split.train,
                selection.tuning,
                features,
                half_life_days=args.half_life_days,
            )
        else:
            prediction = _fit_stage_specialists(
                split.train,
                selection.tuning,
                features,
                half_life_days=args.half_life_days,
            )
        results[name] = {
            "model_scope": scope,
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
        "scope": "archived historical tuning data only; final holdout untouched",
        "train_matches": int(split.train["match_id"].nunique()),
        "tuning_matches": int(selection.tuning["match_id"].nunique()),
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
