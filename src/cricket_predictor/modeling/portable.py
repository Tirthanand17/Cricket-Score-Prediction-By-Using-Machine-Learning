"""Portable, checksum-verifiable persistence for frozen T20 model bundles.

The legacy single-file joblib bundle can become several gigabytes because it pickles
multiple XGBoost sklearn wrappers together.  This module stores the point model and
quantile boosters separately and keeps a small JSON manifest that can be verified
without deserializing the whole model package into memory.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import joblib
from xgboost import XGBRegressor

from cricket_predictor.modeling.calibration import IntervalCalibration
from cricket_predictor.modeling.t20 import T20ModelBundle

PORTABLE_FORMAT_VERSION = 1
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


def save_t20_portable_bundle(bundle: T20ModelBundle, root: Path) -> Path:
    """Save a frozen T20 bundle as independently verifiable model components.

    Date-scoped team/player context is intentionally not embedded.  The frozen
    production candidate uses one Extra Trees point model plus XGBoost quantile
    models.  Unsupported model types fail closed rather than silently changing the
    persistence contract.
    """
    if bundle.context_store is not None or bundle.player_context_store is not None:
        raise ValueError("portable T20 package requires external date-scoped context")
    if set(bundle.point_models) != {"extra_trees"}:
        raise ValueError("portable T20 package currently supports only extra_trees point model")

    root.mkdir(parents=True, exist_ok=True)
    point_dir = root / "point"
    quantile_dir = root / "quantiles"
    point_dir.mkdir(parents=True, exist_ok=True)
    quantile_dir.mkdir(parents=True, exist_ok=True)

    point_path = point_dir / "extra_trees.joblib"
    joblib.dump(bundle.point_models["extra_trees"], point_path, compress=3)
    point_record = _relative_file_record(root, point_path)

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
        "point_models": {
            "extra_trees": {
                "serializer": "joblib",
                **point_record,
            }
        },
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
        point_record["bytes"]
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
    if manifest.get("format_version") != PORTABLE_FORMAT_VERSION:
        raise ValueError("unsupported portable T20 package version")
    if manifest.get("context_store_embedded") is not False:
        raise ValueError("portable package unexpectedly embeds team/venue context")
    if manifest.get("player_context_store_embedded") is not False:
        raise ValueError("portable package unexpectedly embeds player context")

    records: list[dict[str, Any]] = []
    point_models = manifest.get("point_models", {})
    if set(point_models) != {"extra_trees"}:
        raise ValueError("portable package point-model contract drifted")
    records.append(point_models["extra_trees"])

    quantile_models = manifest.get("quantile_models", {})
    expected_quantiles = {"0.05", "0.10", "0.25", "0.50", "0.75", "0.90", "0.95"}
    if set(quantile_models) != expected_quantiles:
        raise ValueError("portable package quantile contract drifted")
    records.extend(quantile_models.values())

    computed_bytes = 0
    for record in records:
        relative = Path(record["path"])
        if relative.is_absolute() or ".." in relative.parts:
            raise ValueError("portable package contains unsafe model path")
        path = root / relative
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


def load_t20_portable_bundle(root: Path, *, verify: bool = True) -> T20ModelBundle:
    """Load a previously verified portable T20 model package."""
    if verify:
        manifest = verify_t20_portable_bundle(root)
    else:
        manifest = json.loads((root / MANIFEST_NAME).read_text(encoding="utf-8"))

    point_record = manifest["point_models"]["extra_trees"]
    point_model = joblib.load(root / point_record["path"])

    quantile_models: dict[float, XGBRegressor] = {}
    for alpha_text, record in sorted(
        manifest["quantile_models"].items(), key=lambda item: float(item[0])
    ):
        model = XGBRegressor()
        model.load_model(root / record["path"])
        quantile_models[float(alpha_text)] = model

    calibration_data = manifest.get("calibration")
    calibration = None
    if calibration_data is not None:
        calibration = IntervalCalibration(
            offsets={
                int(level): float(value)
                for level, value in calibration_data["offsets"].items()
            },
            calibration_rows=int(calibration_data["calibration_rows"]),
        )

    return T20ModelBundle(
        version=str(manifest["model_version"]),
        features=list(manifest["features"]),
        point_models={"extra_trees": point_model},
        ensemble_weights={
            str(stage): {str(name): float(weight) for name, weight in weights.items()}
            for stage, weights in manifest["ensemble_weights"].items()
        },
        quantile_models=quantile_models,
        calibration=calibration,
        context_store=None,
        player_context_store=None,
        target_name=str(manifest.get("target_name", "remaining_runs")),
    )
