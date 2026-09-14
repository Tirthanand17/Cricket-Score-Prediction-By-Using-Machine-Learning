from __future__ import annotations

from pathlib import Path


def replace_once(path: str, old: str, new: str) -> None:
    file_path = Path(path)
    text = file_path.read_text(encoding="utf-8")
    count = text.count(old)
    if count != 1:
        raise SystemExit(f"{path}: expected one replacement, found {count}")
    file_path.write_text(text.replace(old, new), encoding="utf-8")


replace_once(
    "src/cricket_predictor/modeling/t20.py",
    '    target_name: str = "remaining_runs"\n',
    '    target_name: str = "remaining_runs"\n    portable_root: Path | None = None\n',
)

portable_marker = "\ndef _load_extra_trees_from_portable(\n"
portable_function = '''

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
'''
replace_once(
    "src/cricket_predictor/modeling/portable.py",
    portable_marker,
    portable_function + portable_marker,
)

replace_once(
    "src/cricket_predictor/service/predictor.py",
    "from cricket_predictor.modeling.t20 import T20ModelBundle, predict_t20\n",
    "from cricket_predictor.modeling.portable import predict_t20_portable_streaming\n"
    "from cricket_predictor.modeling.t20 import T20ModelBundle, predict_t20\n",
)
replace_once(
    "src/cricket_predictor/service/predictor.py",
    "    prediction = predict_t20(bundle, frame).iloc[0]\n",
    "    portable_root = getattr(bundle, \"portable_root\", None)\n"
    "    if portable_root is None:\n"
    "        prediction = predict_t20(bundle, frame).iloc[0]\n"
    "    else:\n"
    "        prediction = predict_t20_portable_streaming(\n"
    "            portable_root,\n"
    "            frame,\n"
    "            verify=False,\n"
    "        ).iloc[0]\n",
)

replace_once(
    "backend/app/main.py",
    "from cricket_predictor.modeling.odi_serving import ODIModelBundle, load_odi_bundle\n"
    "from cricket_predictor.modeling.t20 import T20ModelBundle, load_t20_bundle\n",
    "from cricket_predictor.modeling.odi_serving import ODIModelBundle, load_odi_bundle\n"
    "from cricket_predictor.modeling.portable import load_t20_portable_serving_bundle\n"
    "from cricket_predictor.modeling.t20 import T20ModelBundle, load_t20_bundle\n",
)
replace_once(
    "backend/app/main.py",
    "    model_path = Path(configured)\n"
    "    if not model_path.is_file():\n"
    "        raise RuntimeError(f\"configured T20 model does not exist: {model_path}\")\n"
    "    bundle = load_t20_bundle(model_path)\n",
    "    model_path = Path(configured)\n"
    "    try:\n"
    "        if model_path.is_dir():\n"
    "            bundle = load_t20_portable_serving_bundle(model_path)\n"
    "        elif model_path.is_file():\n"
    "            bundle = load_t20_bundle(model_path)\n"
    "        else:\n"
    "            raise RuntimeError(f\"configured T20 model does not exist: {model_path}\")\n"
    "    except RuntimeError:\n"
    "        raise\n"
    "    except (OSError, TypeError, ValueError) as exc:\n"
    "        raise RuntimeError(\"failed to load configured T20 model\") from exc\n",
)

replace_once(
    ".env.example",
    "# Validated T20 model bundle. Player-aware bundles additionally require the\n"
    "# date-scoped context artifact produced by scripts/build_t20_player_context.py.\n"
    "T20_MODEL_PATH=./models/t20/model.joblib\n",
    "# Validated T20 model. T20_MODEL_PATH accepts either a legacy single-file\n"
    "# joblib bundle or the verified portable sharded directory used by the frozen model.\n"
    "# Player-aware bundles additionally require the date-scoped context artifact.\n"
    "T20_MODEL_PATH=./models/t20/portable\n",
)

Path("backend/tests/test_t20_portable_runtime.py").write_text(
    '''from __future__ import annotations

from types import SimpleNamespace

from backend.app import main


def test_configured_t20_loader_accepts_portable_directory(tmp_path, monkeypatch) -> None:
    portable_root = tmp_path / "portable"
    portable_root.mkdir()
    expected = SimpleNamespace(
        version="portable-test",
        features=[],
        context_store=None,
        player_context_store=None,
    )

    monkeypatch.setenv("T20_MODEL_PATH", str(portable_root))
    monkeypatch.delenv("T20_PLAYER_CONTEXT_PATH", raising=False)
    monkeypatch.setattr(
        main,
        "load_t20_portable_serving_bundle",
        lambda path: expected if path == portable_root else None,
    )
    monkeypatch.setattr(main, "model_requires_historical_context", lambda _bundle: False)
    monkeypatch.setattr(main, "model_requires_player_context", lambda _bundle: False)
    main.load_configured_t20_model.cache_clear()

    assert main.load_configured_t20_model() is expected


def test_runtime_status_marks_portable_bundle_ready(monkeypatch, tmp_path) -> None:
    bundle = SimpleNamespace(
        version="portable-test",
        features=["current_runs"],
        context_store=None,
        player_context_store=None,
        portable_root=tmp_path,
    )
    monkeypatch.setattr(main, "load_configured_t20_model", lambda: bundle)

    status = main._t20_runtime_status()

    assert status["ready"] is True
    assert status["model_version"] == "portable-test"
''',
    encoding="utf-8",
)
