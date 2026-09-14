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
    FROZEN_TRAINING_JOBS,
    frozen_point_model,
    frozen_quantile_model,
)

_REQUIRED_FROZEN_PACKAGES = {
    "numpy",
    "pandas",
    "scikit-learn",
    "scipy",
    "xgboost",
    "joblib",
}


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

    reproducibility = candidate["execution_reproducibility"]
    _require_equal(
        "frozen training jobs",
        int(reproducibility["training_jobs"]),
        int(FROZEN_TRAINING_JOBS),
    )
    _require_equal("point n_jobs", int(point_params["n_jobs"]), int(FROZEN_TRAINING_JOBS))
    _require_equal(
        "quantile n_jobs",
        int(quantile_params["n_jobs"]),
        int(FROZEN_TRAINING_JOBS),
    )
    for variable in (
        "OMP_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "MKL_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
    ):
        _require_equal(
            f"thread environment {variable}",
            int(reproducibility["thread_environment"][variable]),
            1,
        )
    _require_equal("frozen Python version", reproducibility["python_version"], "3.12.14")
    _verify_constraints_file(
        candidate_lock=args.candidate_lock,
        relative_path=str(reproducibility["dependency_constraints"]),
    )

    gates = candidate["calibration_acceptance_gates"]
    if float(gates["overall_mae_max"]) <= 0.0:
        raise ValueError("overall MAE acceptance gate must be positive")
    if float(gates["after_10_overs_mae_max"]) <= 0.0:
        raise ValueError("10-over MAE acceptance gate must be positive")
    if not 0.0 <= float(gates["after_15_overs_within_20_runs_min"]) <= 1.0:
        raise ValueError("15-over hit-rate acceptance gate is invalid")
    if not 0.0 <= float(gates["after_18_overs_within_20_runs_min"]) <= 1.0:
        raise ValueError("18-over hit-rate acceptance gate is invalid")
    coverage_min = float(gates["interval_90_coverage_min"])
    coverage_max = float(gates["interval_90_coverage_max"])
    if not 0.0 <= coverage_min <= coverage_max <= 1.0:
        raise ValueError("90% interval coverage acceptance range is invalid")

    final = candidate["final_evaluation"]
    if final["exposure_policy"].startswith("one-shot") is False:
        raise ValueError("final holdout exposure policy is not one-shot")
    if final["metric_definition_locked"] is not True:
        raise ValueError("final metric definition must be locked")
    if final.get("predictions_generated") is not False:
        raise ValueError("candidate lock must state that final predictions are unopened")

    print(f"candidate_lock_verified={candidate['candidate_id']}")
    print(f"dataset_sha256={candidate['dataset_sha256']}")
    print(f"feature_count={len(candidate['feature_contract'])}")
    print(f"training_jobs={FROZEN_TRAINING_JOBS}")
    print(f"hidden_test_matches={final['matches']}")
    print("final_holdout_predictions_generated=false")


def _verify_constraints_file(*, candidate_lock: Path, relative_path: str) -> None:
    path_value = Path(relative_path)
    if path_value.is_absolute() or ".." in path_value.parts:
        raise ValueError("dependency constraints path must stay inside repository")
    repository_root = candidate_lock.parent.parent
    path = repository_root / path_value
    if not path.is_file():
        raise ValueError(f"dependency constraints file is missing: {relative_path}")

    pinned: set[str] = set()
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if "==" not in line:
            raise ValueError(f"unfrozen dependency constraint: {line}")
        name, version = line.split("==", 1)
        if not name.strip() or not version.strip():
            raise ValueError(f"invalid dependency constraint: {line}")
        pinned.add(name.strip().lower())

    missing = sorted(_REQUIRED_FROZEN_PACKAGES - pinned)
    if missing:
        raise ValueError(f"required frozen dependencies are missing: {missing}")


def _require_equal(label: str, actual: object, expected: object) -> None:
    if actual != expected:
        raise ValueError(f"{label} mismatch: lock={actual!r}, code={expected!r}")


if __name__ == "__main__":
    main()
