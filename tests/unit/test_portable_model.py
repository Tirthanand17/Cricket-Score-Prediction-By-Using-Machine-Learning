from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.ensemble import ExtraTreesRegressor
from xgboost import XGBRegressor

from cricket_predictor.modeling.calibration import IntervalCalibration
from cricket_predictor.modeling.portable import (
    load_t20_portable_bundle,
    predict_t20_portable_streaming,
    save_t20_portable_bundle,
    verify_t20_portable_bundle,
)
from cricket_predictor.modeling.t20 import QUANTILES, T20ModelBundle, predict_t20


def _tiny_bundle() -> T20ModelBundle:
    frame = pd.DataFrame(
        {
            "feature_a": np.linspace(0.0, 1.0, 16),
            "feature_b": np.arange(16, dtype=float),
        }
    )
    target = np.linspace(12.0, 36.0, 16)

    point = ExtraTreesRegressor(n_estimators=4, random_state=7, n_jobs=1)
    point.fit(frame, target)

    quantiles: dict[float, XGBRegressor] = {}
    for index, alpha in enumerate(QUANTILES):
        model = XGBRegressor(
            objective="reg:squarederror",
            n_estimators=3,
            max_depth=2,
            learning_rate=0.2,
            random_state=20 + index,
            n_jobs=1,
        )
        model.fit(frame, target + alpha)
        quantiles[alpha] = model

    weights = {"global": {"extra_trees": 1.0}}
    weights.update(
        {
            "powerplay": {"extra_trees": 1.0},
            "middle": {"extra_trees": 1.0},
            "death": {"extra_trees": 1.0},
        }
    )
    return T20ModelBundle(
        version="portable-test-v1",
        features=["feature_a", "feature_b"],
        point_models={"extra_trees": point},
        ensemble_weights=weights,
        quantile_models=quantiles,
        calibration=IntervalCalibration(
            offsets={50: 1.0, 80: 2.0, 90: 3.0},
            calibration_rows=99,
        ),
        context_store=None,
        player_context_store=None,
    )


def _prediction_frame() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "feature_a": [0.2, 0.8],
            "feature_b": [3.0, 12.0],
            "current_runs": [30.0, 100.0],
            "legal_balls": [24, 96],
        }
    )


def test_portable_round_trip_preserves_predictions(tmp_path: Path) -> None:
    bundle = _tiny_bundle()
    expected = predict_t20(bundle, _prediction_frame())

    manifest_path = save_t20_portable_bundle(bundle, tmp_path / "portable")
    assert manifest_path.name == "manifest.json"

    manifest = verify_t20_portable_bundle(tmp_path / "portable")
    assert manifest["format_version"] == 2
    assert manifest["model_version"] == "portable-test-v1"
    assert manifest["package_bytes"] > 0
    point = manifest["point_models"]["extra_trees"]
    assert point["serializer"] == "joblib-tree-shards"
    assert point["n_estimators"] == 4
    assert len(point["trees"]) == 4

    loaded = load_t20_portable_bundle(tmp_path / "portable")
    actual = predict_t20(loaded, _prediction_frame())
    np.testing.assert_allclose(actual.to_numpy(), expected.to_numpy(), rtol=1e-6, atol=1e-6)
    assert loaded.calibration == bundle.calibration


def test_streaming_portable_prediction_matches_in_memory_bundle(tmp_path: Path) -> None:
    bundle = _tiny_bundle()
    frame = _prediction_frame()
    expected = predict_t20(bundle, frame)
    root = tmp_path / "portable"
    save_t20_portable_bundle(bundle, root)

    actual = predict_t20_portable_streaming(root, frame)

    assert list(actual.columns) == list(expected.columns)
    np.testing.assert_allclose(actual.to_numpy(), expected.to_numpy(), rtol=1e-6, atol=1e-6)


def test_portable_verification_detects_tampering(tmp_path: Path) -> None:
    root = tmp_path / "portable"
    save_t20_portable_bundle(_tiny_bundle(), root)
    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    tree_record = manifest["point_models"]["extra_trees"]["trees"][0]
    tree_path = root / tree_record["path"]
    tree_path.write_bytes(tree_path.read_bytes() + b"tamper")

    with pytest.raises(ValueError, match="size mismatch"):
        verify_t20_portable_bundle(root)
