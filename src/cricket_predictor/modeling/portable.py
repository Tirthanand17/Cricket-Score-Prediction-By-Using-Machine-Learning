"""Portable, checksum-verifiable persistence for frozen T20 model bundles.

The legacy single-file joblib bundle can become several gigabytes because it pickles
multiple models together. Portable format v2 stores every Extra Trees estimator as
an independent shard and each XGBoost quantile model separately. This lets final
evaluation and serving keep only one tree/model component in memory at a time.
"""

from __future__ import annotations

import gc
import hashlib
import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesRegressor
from xgboost import XGBRegressor

from cricket_predictor.modeling.calibration import (
    IntervalCalibration,
    apply_interval_calibration,
)
from cricket_predictor.modeling.ensemble import ensemble_prediction
from cricket_predictor.modeling.t20 import T20ModelBundle

PORTABLE_FORMAT_VERSION = 2
SUPPORTED_PORTABLE_FORMAT_VERSIONS = {1, 2}
MANIFEST_NAME = "manifest.json"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _relative_file_record(root: Path, path: Path) -> dict[str, Any]:
    return {
        "path": path.relative_to(root).as_posix(),
        "sha256": _sha256(path),
        "bytes": path.stat().st_size,
    }


def _calibration_from_manifest(manifest: dict[str, Any]) -> IntervalCalibration | None:
    calibration_data = manifest.get("calibration")
    if calibration_data is None:
        return None
    return IntervalCalibration(
        offsets={
            int(level): float(value)
            for level, value in calibration_data["offsets"].items()
        },
        calibration_rows=int(calibration_data["calibration_rows"]),
    )


def _safe_component_path(root: Path, record: dict[str, Any]) -> Path:
    relative = Path(record["path"])
    if relative.is_absolute() or ".." in relative.parts:
        raise ValueError("portable package contains unsafe model path")
    return root / relative


def _point_component_records(point_record: dict[str, Any]) -> list[dict[str, Any]]:
    serializer = point_record.get("serializer")
    if serializer == "joblib":
        return [point_record]
    if serializer == "joblib-tree-shards":
        trees = point_record.get("trees")
        if not isinstance(trees, list) or not trees:
            raise ValueError("portable Extra Trees package has no tree shards")
        if int(point_record.get("n_estimators", -1)) != len(trees):
            raise ValueError("portable Extra Trees shard count drifted")
        if point_record.get("aggregation") != "mean":
            raise ValueError("portable Extra Trees aggregation contract drifted")
        return trees
    raise ValueError("unsupported portable point-model serializer")


def save_t20_portable_bundle(bundle: T20ModelBundle, root: Path) -> Path:
    """Save a frozen T20 bundle as independently verifiable model components.

    Team/player context is intentionally external. The frozen point model is sharded
    tree-by-tree, so inference can reproduce the forest mean without deserializing
    the entire multi-gigabyte Extra Trees object at once.
    """
    if bundle.context_store is not None or bundle.player_context_store is not None:
        raise ValueError("portable T20 package requires external date-scoped context")
    if set(bundle.point_models) != {"extra_trees"}:
        raise ValueError("portable T20 package currently supports only extra_trees point model")

    point_model = bundle.point_models["extra_trees"]
    if not isinstance(point_model, ExtraTreesRegressor):
        raise TypeError("portable extra_trees point model is not ExtraTreesRegressor")
    if not hasattr(point_model, "estimators_") or not point_model.estimators_:
        raise ValueError("portable Extra Trees point model is not fitted")

    root.mkdir(parents=True, exist_ok=True)
    point_dir = root / "point" / "extra_trees"
    quantile_dir = root / "quantiles"
    point_dir.mkdir(parents=True, exist_ok=True)
    quantile_dir.mkdir(parents=True, exist_ok=True)

    tree_records: list[dict[str, Any]] = []
    for index, estimator in enumerate(point_model.estimators_):
        tree_path = point_dir / f"tree-{index:04d}.joblib"
        joblib.dump(estimator, tree_path, compress=3)
        tree_records.append(_relative_file_record(root, tree_path))

    feature_names = None
    if hasattr(point_model, "feature_names_in_"):
        feature_names = [str(value) for value in point_model.feature_names_in_]

    point_record: dict[str, Any] = {
        "serializer": "joblib-tree-shards",
        "aggregation": "mean",
        "n_estimators": len(tree_records),
        "n_features_in": int(point_model.n_features_in_),
        "n_outputs": int(point_model.n_outputs_),
        "feature_names_in": feature_names,
        "params": point_model.get_params(deep=False),
        "trees": tree_records,
    }

    quantile_records: dict[str, dict[str, Any]] = {}
    for alpha, model in sorted(bundle.quantile_models.items()):
        if not isinstance(model, XGBRegressor):
            raise TypeError(f"quantile {alpha} is not an XGBRegressor")
        label = f"q{int(round(alpha * 100)):02d}"
        model_path = quantile_dir / f"{label}.ubj"
        model.save_model(model_path)
        quantile_records[f"{alpha:.2f}"] = _relative_file_record(root, model_path)

    calibration: dict[str, Any] | None = None
    if bundle.calibration is not None:
        calibration = {
            "offsets": {
                str(level): float(value)
                for level, value in bundle.calibration.offsets.items()
            },
            "calibration_rows": int(bundle.calibration.calibration_rows),
        }

    manifest: dict[str, Any] = {
        "format": "cricket-predictor-t20-portable",
        "format_version": PORTABLE_FORMAT_VERSION,
        "model_version": bundle.version,
        "target_name": bundle.target_name,
        "features": list(bundle.features),
        "ensemble_weights": bundle.ensemble_weights,
        "point_models": {"extra_trees": point_record},
        "quantile_models": {
            alpha: {
                "serializer": "xgboost-ubj",
                **record,
            }
            for alpha, record in quantile_records.items()
        },
        "calibration": calibration,
        "context_store_embedded": False,
        "player_context_store_embedded": False,
    }
    manifest["package_bytes"] = int(
        sum(record["bytes"] for record in tree_records)
        + sum(record["bytes"] for record in quantile_records.values())
    )

    manifest_path = root / MANIFEST_NAME
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8")
    return manifest_path


def verify_t20_portable_bundle(root: Path) -> dict[str, Any]:
    """Verify package structure and SHA-256 digests without loading model objects."""
    manifest_path = root / MANIFEST_NAME
    if not manifest_path.is_file():
        raise FileNotFoundError(f"portable manifest not found: {manifest_path}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    if manifest.get("format") != "cricket-predictor-t20-portable":
        raise ValueError("unexpected portable T20 package format")
    format_version = int(manifest.get("format_version", -1))
    if format_version not in SUPPORTED_PORTABLE_FORMAT_VERSIONS:
        raise ValueError("unsupported portable T20 package version")
    if manifest.get("context_store_embedded") is not False:
        raise ValueError("portable package unexpectedly embeds team/venue context")
    if manifest.get("player_context_store_embedded") is not False:
        raise ValueError("portable package unexpectedly embeds player context")

    point_models = manifest.get("point_models", {})
    if set(point_models) != {"extra_trees"}:
        raise ValueError("portable package point-model contract drifted")
    records = list(_point_component_records(point_models["extra_trees"]))

    quantile_models = manifest.get("quantile_models", {})
    expected_quantiles = {"0.05", "0.10", "0.25", "0.50", "0.75", "0.90", "0.95"}
    if set(quantile_models) != expected_quantiles:
        raise ValueError("portable package quantile contract drifted")
    records.extend(quantile_models.values())

    computed_bytes = 0
    for record in records:
        path = _safe_component_path(root, record)
        relative = Path(record["path"])
        if not path.is_file():
            raise FileNotFoundError(f"portable model component missing: {relative}")
        size = path.stat().st_size
        if int(record["bytes"]) != size:
            raise ValueError(f"portable model component size mismatch: {relative}")
        if record["sha256"] != _sha256(path):
            raise ValueError(f"portable model component hash mismatch: {relative}")
        computed_bytes += size

    if int(manifest.get("package_bytes", -1)) != computed_bytes:
        raise ValueError("portable package total byte count mismatch")
    return manifest


def _predict_extra_trees_streaming(
    *,
    root: Path,
    point_record: dict[str, Any],
    x: pd.DataFrame,
) -> np.ndarray:
    serializer = point_record.get("serializer")
    if serializer == "joblib":
        point_model = joblib.load(_safe_component_path(root, point_record))
        remaining = np.asarray(point_model.predict(x), dtype=float)
        del point_model
        gc.collect()
        return remaining

    if serializer != "joblib-tree-shards":
        raise ValueError("unsupported portable point-model serializer")

    tree_records = _point_component_records(point_record)
    x_tree = np.asarray(x, dtype=np.float32, order="C")
    prediction_sum = np.zeros(len(x_tree), dtype=np.float64)
    for record in tree_records:
        estimator = joblib.load(_safe_component_path(root, record))
        prediction_sum += np.asarray(estimator.predict(x_tree), dtype=np.float64)
        # Release each tree before loading the next. A full heap scan for every
        # shard stalls inference even though the tree buffers are reference counted.
        del estimator
    gc.collect()
    return prediction_sum / float(len(tree_records))


def predict_t20_portable_streaming(
    root: Path,
    frame: pd.DataFrame,
    *,
    verify: bool = True,
) -> pd.DataFrame:
    """Predict while loading only one forest tree or quantile model at a time."""
    if verify:
        manifest = verify_t20_portable_bundle(root)
    else:
        manifest = json.loads((root / MANIFEST_NAME).read_text(encoding="utf-8"))

    features = list(manifest["features"])
    required = set(features) | {"current_runs", "legal_balls"}
    missing = sorted(required - set(frame.columns))
    if missing:
        raise ValueError(f"portable prediction frame missing columns: {missing}")
    if frame.empty:
        raise ValueError("portable prediction frame is empty")
    if frame[features].isna().any().any():
        raise ValueError("portable prediction frame contains missing feature values")

    x = frame[features]
    current_runs = frame["current_runs"].to_numpy(dtype=float)

    point_record = manifest["point_models"]["extra_trees"]
    remaining = _predict_extra_trees_streaming(
        root=root,
        point_record=point_record,
        x=x,
    )
    point_total = current_runs + np.maximum(remaining, 0.0)
    point = ensemble_prediction(
        frame=frame,
        model_predictions={"extra_trees": point_total},
        weights=manifest["ensemble_weights"],
    )
    point = np.maximum(point, current_runs)

    quantile_columns: list[np.ndarray] = []
    ordered_quantiles = sorted(
        manifest["quantile_models"].items(), key=lambda item: float(item[0])
    )
    for _alpha_text, record in ordered_quantiles:
        model = XGBRegressor()
        model.load_model(_safe_component_path(root, record))
        remaining_quantile = np.asarray(model.predict(x), dtype=float)
        quantile_columns.append(current_runs + np.maximum(remaining_quantile, 0.0))
        del model
        gc.collect()

    raw_totals = np.column_stack(quantile_columns)
    sorted_totals = np.sort(raw_totals, axis=1)
    output = pd.DataFrame(
        {
            "current_runs": current_runs,
            "point_prediction": point,
        },
        index=frame.index,
    )
    for column_index, (alpha_text, _record) in enumerate(ordered_quantiles):
        alpha = float(alpha_text)
        output[f"q{int(alpha * 100):02d}"] = sorted_totals[:, column_index]

    return apply_interval_calibration(output, _calibration_from_manifest(manifest))



def load_t20_portable_serving_bundle(
    root: Path,
    *,
    verify: bool = True,
) -> T20ModelBundle:
    """Load portable T20 serving metadata while leaving model shards on disk.

    Component hashes are verified once at startup. Prediction then streams forest
    trees and quantile models from ``portable_root`` instead of materializing the
    multi-gigabyte frozen model in memory.
    """
    if verify:
        manifest = verify_t20_portable_bundle(root)
    else:
        manifest = json.loads((root / MANIFEST_NAME).read_text(encoding="utf-8"))

    return T20ModelBundle(
        version=str(manifest["model_version"]),
        features=list(manifest["features"]),
        point_models={},
        ensemble_weights={
            str(stage): {str(name): float(weight) for name, weight in weights.items()}
            for stage, weights in manifest["ensemble_weights"].items()
        },
        quantile_models={},
        calibration=_calibration_from_manifest(manifest),
        context_store=None,
        player_context_store=None,
        target_name=str(manifest.get("target_name", "remaining_runs")),
        portable_root=root,
    )

def _load_extra_trees_from_portable(
    *,
    root: Path,
    point_record: dict[str, Any],
) -> ExtraTreesRegressor:
    serializer = point_record.get("serializer")
    if serializer == "joblib":
        model = joblib.load(_safe_component_path(root, point_record))
        if not isinstance(model, ExtraTreesRegressor):
            raise TypeError("portable point model is not ExtraTreesRegressor")
        return model

    if serializer != "joblib-tree-shards":
        raise ValueError("unsupported portable point-model serializer")

    model = ExtraTreesRegressor(**point_record["params"])
    model.estimators_ = [
        joblib.load(_safe_component_path(root, record))
        for record in _point_component_records(point_record)
    ]
    model.n_features_in_ = int(point_record["n_features_in"])
    model.n_outputs_ = int(point_record["n_outputs"])
    feature_names = point_record.get("feature_names_in")
    if feature_names is not None:
        model.feature_names_in_ = np.asarray(feature_names, dtype=object)
    return model


def load_t20_portable_bundle(root: Path, *, verify: bool = True) -> T20ModelBundle:
    """Load a portable T20 package into one in-memory bundle.

    This is convenient for development/tests. Production and final evaluation should
    prefer ``predict_t20_portable_streaming`` to keep peak model memory bounded.
    """
    if verify:
        manifest = verify_t20_portable_bundle(root)
    else:
        manifest = json.loads((root / MANIFEST_NAME).read_text(encoding="utf-8"))

    point_model = _load_extra_trees_from_portable(
        root=root,
        point_record=manifest["point_models"]["extra_trees"],
    )

    quantile_models: dict[float, XGBRegressor] = {}
    for alpha_text, record in sorted(
        manifest["quantile_models"].items(), key=lambda item: float(item[0])
    ):
        model = XGBRegressor()
        model.load_model(_safe_component_path(root, record))
        quantile_models[float(alpha_text)] = model

    return T20ModelBundle(
        version=str(manifest["model_version"]),
        features=list(manifest["features"]),
        point_models={"extra_trees": point_model},
        ensemble_weights={
            str(stage): {str(name): float(weight) for name, weight in weights.items()}
            for stage, weights in manifest["ensemble_weights"].items()
        },
        quantile_models=quantile_models,
        calibration=_calibration_from_manifest(manifest),
        context_store=None,
        player_context_store=None,
        target_name=str(manifest.get("target_name", "remaining_runs")),
    )
