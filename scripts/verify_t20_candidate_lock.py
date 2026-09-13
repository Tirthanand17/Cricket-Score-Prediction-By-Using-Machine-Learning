"""Fail closed if the frozen T20 candidate specification drifts from code."""

from __future__ import annotations

import json
from argparse import ArgumentParser
from pathlib import Path

from cricket_predictor.features.t20 import T20_PLAYER_LIVE_FEATURES
from cricket_predictor.modeling.t20 import QUANTILES
from cricket_predictor.modeling.t20_player_live import (
    FROZEN_HALF_LIFE_DAYS,
    FROZEN_POINT_MODEL_NAME,
    frozen_point_model,
    frozen_quantile_model,
)


def main() -> None:
    parser = ArgumentParser()
    parser.add_argument(
        "--candidate-lock",
        type=Path,
        default=Path("config/t20_player_live_candidate_lock.json"),
    )
    parser.add_argument(
        "--dataset-lock",
        type=Path,
        default=Path("config/cricsheet_t20_snapshot_lock.json"),
    )
    args = parser.parse_args()

    candidate = json.loads(args.candidate_lock.read_text(encoding="utf-8"))
    dataset = json.loads(args.dataset_lock.read_text(encoding="utf-8"))

    _require_equal("dataset sha256", candidate["dataset_sha256"], dataset["sha256"])
    _require_equal(
        "feature contract",
        candidate["feature_contract"],
        list(T20_PLAYER_LIVE_FEATURES),
    )

    point = candidate["point_model"]
    _require_equal("point model name", point["name"], FROZEN_POINT_MODEL_NAME)
    point_params = frozen_point_model().get_params()
    for name, expected in point["params"].items():
        _require_equal(f"point param {name}", point_params[name], expected)

    _require_equal(
        "half life",
        float(candidate["training"]["half_life_days"]),
        float(FROZEN_HALF_LIFE_DAYS),
    )
    _require_equal(
        "quantiles",
        [float(value) for value in candidate["uncertainty"]["quantiles"]],
        [float(value) for value in QUANTILES],
    )

    quantile_params = frozen_quantile_model(0.50).get_params()
    _require_equal("quantile objective", quantile_params["objective"], "reg:quantileerror")
    for name, expected in candidate["uncertainty"]["params"].items():
        _require_equal(f"quantile param {name}", quantile_params[name], expected)

    if candidate["final_evaluation"]["exposure_policy"].startswith("one-shot") is False:
        raise ValueError("final holdout exposure policy is not one-shot")
    if candidate["final_evaluation"]["metric_definition_locked"] is not True:
        raise ValueError("final metric definition must be locked")

    print(f"candidate_lock_verified={candidate['candidate_id']}")
    print(f"dataset_sha256={candidate['dataset_sha256']}")
    print(f"feature_count={len(candidate['feature_contract'])}")
    print(f"hidden_test_matches={candidate['final_evaluation']['matches']}")


def _require_equal(label: str, actual: object, expected: object) -> None:
    if actual != expected:
        raise ValueError(f"{label} mismatch: lock={actual!r}, code={expected!r}")


if __name__ == "__main__":
    main()
