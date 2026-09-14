"""Run the preregistered next-generation ODI development benchmark."""

from __future__ import annotations

import json
from argparse import ArgumentParser
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from xgboost import XGBRegressor

from cricket_predictor.features.odi import ODI_AUGMENTED_NUMERIC_FEATURES
from cricket_predictor.modeling.ensemble import build_training_sample_weights
from cricket_predictor.modeling.odi import (
    fit_odi_extra_trees,
    predict_odi_feature_model,
    select_odi_training_rows,
)
from cricket_predictor.modeling.odi_evaluate import (
    mean_checkpoint_mae,
    odi_checkpoint_metrics,
    odi_regression_metrics,
)
from cricket_predictor.modeling.walk_forward import (
    assert_no_spent_holdout_dates,
    expanding_walk_forward_folds,
    filter_historical_development,
    rank_walk_forward_candidates,
)


def _load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _remaining_target(frame: pd.DataFrame) -> np.ndarray:
    current = frame["current_runs"].to_numpy(dtype=float)
    final = frame["final_score"].to_numpy(dtype=float)
    target = final - current
    if np.any(target < 0):
        raise ValueError("ODI final score cannot be below current score")
    return target


def _fit_single_models(
    train: pd.DataFrame,
    *,
    half_life_days: float,
) -> dict[str, Any]:
    columns = list(ODI_AUGMENTED_NUMERIC_FEATURES)
    weights = build_training_sample_weights(train, half_life_days=half_life_days)
    target = _remaining_target(train)
    x_train = train[columns]

    extra_trees = fit_odi_extra_trees(
        train,
        feature_columns=columns,
        half_life_days=half_life_days,
    )
    xgboost = XGBRegressor(
        objective="reg:squarederror",
        n_estimators=500,
        learning_rate=0.03,
        max_depth=6,
        min_child_weight=5,
        subsample=0.88,
        colsample_bytree=0.90,
        reg_alpha=0.08,
        reg_lambda=1.8,
        random_state=42,
        n_jobs=1,
        tree_method="hist",
    )
    hist_gradient_boosting = HistGradientBoostingRegressor(
        learning_rate=0.04,
        max_iter=300,
        max_leaf_nodes=31,
        min_samples_leaf=25,
        l2_regularization=1.5,
        random_state=44,
    )
    xgboost.fit(x_train, target, sample_weight=weights)
    hist_gradient_boosting.fit(x_train, target, sample_weight=weights)
    return {
        "extra_trees": extra_trees,
        "xgboost": xgboost,
        "hist_gradient_boosting": hist_gradient_boosting,
    }


def _candidate_predictions(
    *,
    models: dict[str, Any],
    validation: pd.DataFrame,
    benchmark_lock: dict,
) -> dict[str, np.ndarray]:
    single_predictions = {
        name: predict_odi_feature_model(
            model,
            validation,
            feature_columns=ODI_AUGMENTED_NUMERIC_FEATURES,
        )
        for name, model in models.items()
    }
    expected_single = set(benchmark_lock["candidate_models"]["single_models"])
    if set(single_predictions) != expected_single:
        raise ValueError("trained ODI single-model set differs from preregistration")

    output = dict(single_predictions)
    for spec in benchmark_lock["candidate_models"]["fixed_blends"]:
        left = str(spec["left"])
        right = str(spec["right"])
        right_weight = float(spec["right_weight"])
        if left not in single_predictions or right not in single_predictions:
            raise ValueError("blend references an unknown ODI candidate")
        if not 0.0 < right_weight < 1.0:
            raise ValueError("blend weight must be strictly between zero and one")
        name = f"blend_{left}_{right}_w{int(round(right_weight * 100)):02d}"
        output[name] = (
            (1.0 - right_weight) * single_predictions[left]
            + right_weight * single_predictions[right]
        )
    return output


def benchmark(
    *,
    development: pd.DataFrame,
    nextgen_lock: dict,
    benchmark_lock: dict,
) -> dict[str, object]:
    if nextgen_lock.get("protocol") != "next-generation-accuracy-research-v1":
        raise ValueError("unsupported next-generation accuracy lock")
    if benchmark_lock.get("protocol") != "next-generation-odi-development-benchmark-v1":
        raise ValueError("unsupported ODI development benchmark lock")
    if benchmark_lock.get("status") != "preregistered_before_benchmark":
        raise ValueError("ODI development benchmark was not preregistered")

    odi = nextgen_lock["formats"]["ODI"]
    development = filter_historical_development(
        development,
        max_date=odi["historical_development_end"],
    )
    assert_no_spent_holdout_dates(
        development,
        spent_start=odi["spent_holdout_start"],
        spent_end=odi["spent_holdout_end"],
    )

    walk = benchmark_lock["walk_forward"]
    folds = expanding_walk_forward_folds(
        development,
        min_train_matches=int(walk["min_train_matches"]),
        validation_matches=int(walk["validation_matches"]),
        min_validation_matches=int(walk["min_validation_matches"]),
        max_date=odi["historical_development_end"],
    )

    fold_metrics: dict[str, list[dict[str, float]]] = {}
    fold_reports: list[dict[str, object]] = []
    training_stride = int(walk["training_stride_balls"])
    half_life_days = float(walk["weight_half_life_days"])

    for fold in folds:
        train = development.iloc[list(fold.train_positions)].copy().reset_index(drop=True)
        validation = development.iloc[list(fold.validation_positions)].copy().reset_index(drop=True)
        assert_no_spent_holdout_dates(
            train,
            spent_start=odi["spent_holdout_start"],
            spent_end=odi["spent_holdout_end"],
        )
        assert_no_spent_holdout_dates(
            validation,
            spent_start=odi["spent_holdout_start"],
            spent_end=odi["spent_holdout_end"],
        )

        sampled_train = select_odi_training_rows(train, stride_balls=training_stride)
        models = _fit_single_models(sampled_train, half_life_days=half_life_days)
        predictions = _candidate_predictions(
            models=models,
            validation=validation,
            benchmark_lock=benchmark_lock,
        )

        per_candidate: dict[str, object] = {}
        truth = validation["final_score"].to_numpy(dtype=float)
        for name, candidate_predictions in predictions.items():
            checkpoints = odi_checkpoint_metrics(validation, candidate_predictions)
            checkpoint_mae = mean_checkpoint_mae(checkpoints)
            overall = odi_regression_metrics(truth, candidate_predictions)
            fold_metrics.setdefault(name, []).append(
                {
                    "checkpoint_mae": checkpoint_mae,
                    "rmse": float(overall["rmse"]),
                    "mae": float(overall["mae"]),
                }
            )
            per_candidate[name] = {
                "mean_checkpoint_mae": checkpoint_mae,
                "overall": overall,
                "checkpoints": checkpoints,
            }

        fold_reports.append(
            {
                "fold_index": fold.fold_index,
                "train_start_date": fold.train_start_date.date().isoformat(),
                "train_end_date": fold.train_end_date.date().isoformat(),
                "validation_start_date": fold.validation_start_date.date().isoformat(),
                "validation_end_date": fold.validation_end_date.date().isoformat(),
                "train_matches": fold.train_matches,
                "validation_matches": fold.validation_matches,
                "training_rows_full": int(len(train)),
                "training_rows_sampled": int(len(sampled_train)),
                "validation_rows": int(len(validation)),
                "candidates": per_candidate,
            }
        )

    ranking = rank_walk_forward_candidates(
        fold_metrics,
        primary_metric="checkpoint_mae",
        secondary_metric="rmse",
    )
    selected = ranking[0]
    incumbent_name = str(benchmark_lock["selection"]["incumbent_reference"])
    incumbent = next(
        (item for item in ranking if item["candidate"] == incumbent_name),
        None,
    )
    if incumbent is None:
        raise ValueError("preregistered ODI incumbent is missing from ranking")

    improvement = float(incumbent["mean_primary"]) - float(selected["mean_primary"])
    relative_improvement = (
        improvement / float(incumbent["mean_primary"])
        if float(incumbent["mean_primary"]) > 0
        else 0.0
    )

    return {
        "protocol": "next-generation-odi-development-benchmark-result-v1",
        "evidence_status": "development_only_not_final",
        "historical_development_end": odi["historical_development_end"],
        "spent_final_holdout_used": False,
        "fresh_future_holdout_used": False,
        "production_replacement_authorized": False,
        "walk_forward_fold_count": len(folds),
        "candidate_count": len(ranking),
        "selection_metric": benchmark_lock["selection"]["primary_metric"],
        "selected_development_candidate": selected["candidate"],
        "incumbent_candidate": incumbent_name,
        "incumbent_mean_checkpoint_mae": float(incumbent["mean_primary"]),
        "selected_mean_checkpoint_mae": float(selected["mean_primary"]),
        "absolute_mean_checkpoint_mae_improvement": improvement,
        "relative_mean_checkpoint_mae_improvement": relative_improvement,
        "development_improves_on_incumbent": improvement > 0.0,
        "ranking": ranking,
        "folds": fold_reports,
        "generic_accuracy_claim_allowed": False,
        "fresh_future_holdout_required_before_accuracy_claim": True,
    }


def main() -> None:
    parser = ArgumentParser()
    parser.add_argument("--feature-dir", type=Path, required=True)
    parser.add_argument(
        "--nextgen-lock",
        type=Path,
        default=Path("config/next_generation_accuracy_lock.json"),
    )
    parser.add_argument(
        "--benchmark-lock",
        type=Path,
        default=Path("config/next_generation_odi_benchmark_lock.json"),
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    development = pd.read_parquet(args.feature_dir / "development.parquet")
    report = benchmark(
        development=development,
        nextgen_lock=_load_json(args.nextgen_lock),
        benchmark_lock=_load_json(args.benchmark_lock),
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, sort_keys=True), encoding="utf-8")
    print(json.dumps(report, indent=2, sort_keys=True))
    print(f"report={args.output}")


if __name__ == "__main__":
    main()
