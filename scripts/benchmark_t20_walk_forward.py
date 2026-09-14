"""Run holdout-safe T20 next-generation walk-forward candidate screening."""

from __future__ import annotations

import json
from argparse import ArgumentParser
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesRegressor, HistGradientBoostingRegressor

from cricket_predictor.features.t20 import (
    T20_PLAYER_LIVE_FEATURES,
    build_t20_first_innings_features,
)
from cricket_predictor.modeling.ensemble import build_training_sample_weights
from cricket_predictor.modeling.evaluate import checkpoint_metrics, regression_metrics
from cricket_predictor.modeling.walk_forward import (
    assert_no_spent_holdout_dates,
    expanding_walk_forward_folds,
    rank_walk_forward_candidates,
)
from cricket_predictor.validation.data_quality import validate_normalized_frames


def _load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _historical_normalized_cut(
    *,
    matches: pd.DataFrame,
    innings: pd.DataFrame,
    deliveries: pd.DataFrame,
    development_end: str,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Remove every post-development match before any target features are built."""
    if "date" not in matches or "match_id" not in matches:
        raise ValueError("matches frame must contain date and match_id")
    dates = pd.to_datetime(matches["date"], errors="raise").dt.normalize()
    cutoff = pd.Timestamp(development_end).normalize()
    safe_matches = matches.loc[dates <= cutoff].copy()
    if safe_matches.empty:
        raise ValueError("T20 development cutoff removed every match")
    allowed_ids = set(safe_matches["match_id"].astype(str))
    safe_innings = innings.loc[innings["match_id"].astype(str).isin(allowed_ids)].copy()
    safe_deliveries = deliveries.loc[
        deliveries["match_id"].astype(str).isin(allowed_ids)
    ].copy()
    if safe_innings.empty or safe_deliveries.empty:
        raise ValueError("T20 development cut produced empty innings or deliveries")
    return safe_matches, safe_innings, safe_deliveries


def _training_stride(frame: pd.DataFrame, *, stride_balls: int) -> pd.DataFrame:
    """Deterministically keep periodic legal-ball states for screening fits."""
    if stride_balls <= 0:
        raise ValueError("stride_balls must be positive")
    if "legal_balls" not in frame:
        raise ValueError("training frame must contain legal_balls")
    balls = frame["legal_balls"].to_numpy(dtype=float)
    if not np.all(np.isclose(balls, np.round(balls))):
        raise ValueError("legal_balls must be integer-valued")
    selected = frame.loc[(np.round(balls).astype(int) % stride_balls) == 0].copy()
    if selected.empty:
        raise ValueError("T20 training stride produced no rows")
    return selected.reset_index(drop=True)


def _remaining_target(frame: pd.DataFrame) -> np.ndarray:
    target = (
        frame["final_score"].to_numpy(dtype=float)
        - frame["current_runs"].to_numpy(dtype=float)
    )
    if np.any(target < 0):
        raise ValueError("T20 final score cannot be below current score")
    return target


def _candidate_specs() -> dict[str, dict[str, Any]]:
    baseline_params = {
        "n_estimators": 400,
        "min_samples_leaf": 2,
        "max_features": 0.85,
        "bootstrap": False,
        "random_state": 43,
        "n_jobs": -1,
    }
    return {
        "extra_trees_frozen_like_730d": {
            "family": "extra_trees",
            "half_life_days": 730.0,
            "params": dict(baseline_params),
        },
        "extra_trees_recent_365d": {
            "family": "extra_trees",
            "half_life_days": 365.0,
            "params": dict(baseline_params),
        },
        "extra_trees_long_1095d": {
            "family": "extra_trees",
            "half_life_days": 1095.0,
            "params": dict(baseline_params),
        },
        "extra_trees_smoother_730d": {
            "family": "extra_trees",
            "half_life_days": 730.0,
            "params": {
                "n_estimators": 500,
                "min_samples_leaf": 3,
                "max_features": 0.90,
                "bootstrap": False,
                "random_state": 47,
                "n_jobs": -1,
            },
        },
        "hist_gradient_boosting_730d": {
            "family": "hist_gradient_boosting",
            "half_life_days": 730.0,
            "params": {
                "learning_rate": 0.04,
                "max_iter": 400,
                "max_leaf_nodes": 31,
                "min_samples_leaf": 25,
                "l2_regularization": 1.5,
                "random_state": 44,
            },
        },
    }


def _make_model(spec: dict[str, Any]) -> object:
    family = spec["family"]
    params = spec["params"]
    if family == "extra_trees":
        return ExtraTreesRegressor(**params)
    if family == "hist_gradient_boosting":
        return HistGradientBoostingRegressor(**params)
    raise ValueError(f"unsupported candidate family: {family}")


def _fit_predict(
    *,
    spec: dict[str, Any],
    train: pd.DataFrame,
    validation: pd.DataFrame,
) -> np.ndarray:
    model = _make_model(spec)
    weights = build_training_sample_weights(
        train,
        half_life_days=float(spec["half_life_days"]),
    )
    model.fit(
        train[T20_PLAYER_LIVE_FEATURES],
        _remaining_target(train),
        sample_weight=weights,
    )
    remaining = np.asarray(
        model.predict(validation[T20_PLAYER_LIVE_FEATURES]),
        dtype=float,
    )
    current = validation["current_runs"].to_numpy(dtype=float)
    return current + np.maximum(remaining, 0.0)


def _fold_metrics(frame: pd.DataFrame, prediction: np.ndarray) -> dict[str, Any]:
    overall = regression_metrics(
        frame["final_score"].to_numpy(dtype=float),
        prediction,
    )
    checkpoints = checkpoint_metrics(frame, prediction)
    checkpoint_maes = [
        float(metrics["mae"])
        for metrics in checkpoints.values()
        if isinstance(metrics, dict) and "mae" in metrics
    ]
    return {
        "mae": float(overall["mae"]),
        "rmse": float(overall["rmse"]),
        "within_20_runs": float(overall["within_20_runs"]),
        "within_30_runs": float(overall["within_30_runs"]),
        "macro_checkpoint_mae": (
            float(np.mean(checkpoint_maes)) if checkpoint_maes else None
        ),
        "checkpoints": checkpoints,
    }


def main() -> None:
    parser = ArgumentParser()
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument(
        "--accuracy-lock",
        type=Path,
        default=Path("config/next_generation_accuracy_lock.json"),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("reports/t20_next_generation_walk_forward.json"),
    )
    parser.add_argument("--min-train-matches", type=int, default=3000)
    parser.add_argument("--validation-matches", type=int, default=750)
    parser.add_argument("--min-validation-matches", type=int, default=300)
    parser.add_argument("--max-folds", type=int, default=4)
    parser.add_argument("--training-stride-balls", type=int, default=6)
    args = parser.parse_args()

    if args.max_folds <= 0:
        raise ValueError("max-folds must be positive")

    lock = _load_json(args.accuracy_lock)
    if lock.get("protocol") != "next-generation-accuracy-research-v1":
        raise ValueError("unexpected next-generation accuracy lock")
    if lock.get("status") != "development_only":
        raise ValueError("T20 candidate screening requires development-only status")
    policy = lock["formats"]["T20"]
    governance = lock["governance"]
    if governance["old_final_holdout_reuse_for_selection_allowed"] is not False:
        raise ValueError("spent T20 holdout reuse must remain prohibited")
    if governance["production_model_may_change_before_new_final_evidence"] is not False:
        raise ValueError("development screening cannot promote a production model")

    matches = pd.read_parquet(args.data_dir / "matches.parquet")
    innings = pd.read_parquet(args.data_dir / "innings.parquet")
    deliveries = pd.read_parquet(args.data_dir / "deliveries.parquet")
    matches, innings, deliveries = _historical_normalized_cut(
        matches=matches,
        innings=innings,
        deliveries=deliveries,
        development_end=policy["historical_development_end"],
    )
    quality = validate_normalized_frames(
        matches=matches,
        innings=innings,
        deliveries=deliveries,
    )

    frame = build_t20_first_innings_features(
        matches=matches,
        innings=innings,
        deliveries=deliveries,
        include_player_priors=True,
    ).reset_index(drop=True)
    assert_no_spent_holdout_dates(
        frame,
        spent_start=policy["spent_holdout_start"],
        spent_end=policy["spent_holdout_end"],
    )
    if pd.to_datetime(frame["date"]).max().normalize() > pd.Timestamp(
        policy["historical_development_end"]
    ):
        raise AssertionError("T20 development frame exceeded locked cutoff")

    folds = expanding_walk_forward_folds(
        frame,
        min_train_matches=args.min_train_matches,
        validation_matches=args.validation_matches,
        min_validation_matches=args.min_validation_matches,
        max_date=policy["historical_development_end"],
    )
    selected_folds = folds[-args.max_folds :]
    specs = _candidate_specs()
    candidate_fold_metrics: dict[str, list[dict[str, Any]]] = {
        name: [] for name in specs
    }
    fold_records: list[dict[str, Any]] = []

    for fold in selected_folds:
        train_full = frame.iloc[list(fold.train_positions)].copy().reset_index(drop=True)
        validation = frame.iloc[list(fold.validation_positions)].copy().reset_index(drop=True)
        train = _training_stride(
            train_full,
            stride_balls=args.training_stride_balls,
        )
        assert_no_spent_holdout_dates(
            train,
            spent_start=policy["spent_holdout_start"],
            spent_end=policy["spent_holdout_end"],
        )
        assert_no_spent_holdout_dates(
            validation,
            spent_start=policy["spent_holdout_start"],
            spent_end=policy["spent_holdout_end"],
        )

        fold_record: dict[str, Any] = {
            "fold_index": fold.fold_index,
            "train_start_date": fold.train_start_date.date().isoformat(),
            "train_end_date": fold.train_end_date.date().isoformat(),
            "validation_start_date": fold.validation_start_date.date().isoformat(),
            "validation_end_date": fold.validation_end_date.date().isoformat(),
            "train_matches": fold.train_matches,
            "validation_matches": fold.validation_matches,
            "training_rows_full": int(len(train_full)),
            "training_rows_screened": int(len(train)),
            "validation_rows": int(len(validation)),
            "candidates": {},
        }
        for name, spec in specs.items():
            prediction = _fit_predict(
                spec=spec,
                train=train,
                validation=validation,
            )
            metrics = _fold_metrics(validation, prediction)
            candidate_fold_metrics[name].append(metrics)
            fold_record["candidates"][name] = metrics
        fold_records.append(fold_record)

    ranking = rank_walk_forward_candidates(candidate_fold_metrics)
    winner = str(ranking[0]["candidate"])
    report = {
        "protocol": "t20-next-generation-walk-forward-screen-v1",
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "scope": "development-only T20 candidate screening before any new future final holdout",
        "accuracy_lock_protocol": lock["protocol"],
        "development_end": policy["historical_development_end"],
        "spent_holdout_start": policy["spent_holdout_start"],
        "spent_holdout_end": policy["spent_holdout_end"],
        "spent_holdout_rows_used": 0,
        "spent_holdout_metrics_used_for_selection": False,
        "production_model_changed": False,
        "production_promotion_allowed": False,
        "feature_contract": list(T20_PLAYER_LIVE_FEATURES),
        "feature_count": len(T20_PLAYER_LIVE_FEATURES),
        "normalized_quality": {
            "matches": quality.match_count,
            "innings": quality.innings_count,
            "deliveries": quality.delivery_count,
        },
        "feature_rows": int(len(frame)),
        "feature_matches": int(frame["match_id"].nunique()),
        "training_stride_balls": args.training_stride_balls,
        "walk_forward": {
            "generated_fold_count": len(folds),
            "evaluated_fold_count": len(selected_folds),
            "min_train_matches": args.min_train_matches,
            "validation_matches_target": args.validation_matches,
            "min_validation_matches": args.min_validation_matches,
            "folds": fold_records,
        },
        "candidate_specs": specs,
        "ranking": ranking,
        "development_winner": winner,
        "winner_is_not_production_model": True,
        "next_required_gate": (
            "freeze challenger design, then preregister and open a separate "
            "future-only final holdout"
        ),
        "generic_accuracy_claim_allowed": False,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, sort_keys=True), encoding="utf-8")
    print(json.dumps(report, indent=2, sort_keys=True))
    print(f"report={args.output}")


if __name__ == "__main__":
    main()
