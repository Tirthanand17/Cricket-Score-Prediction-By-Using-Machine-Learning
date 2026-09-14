"""Prepare strict-before-date serving contexts for a future live match.

This is an orchestration layer only.  It calls the existing audited context builders
and never trains, tunes, reselects or recalibrates a production model.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path
from typing import Any


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _run(command: list[str]) -> None:
    print("running:", " ".join(command))
    subprocess.run(command, check=True)


def _require(path: Path | None, label: str) -> Path:
    if path is None:
        raise SystemExit(f"{label} is required for the selected format")
    if not path.exists():
        raise SystemExit(f"{label} does not exist: {path}")
    return path


def _build_t20(args: argparse.Namespace, scripts: Path, root: Path) -> dict[str, Any]:
    data_dir = _require(args.t20_data_dir, "--t20-data-dir")
    output = root / "t20_player_context.joblib"
    _run(
        [
            sys.executable,
            str(scripts / "build_t20_player_context.py"),
            "--data-dir",
            str(data_dir),
            "--before-date",
            args.match_date,
            "--output",
            str(output),
        ]
    )
    return {
        "context_path": str(output),
        "sha256": _sha256(output),
        "environment_variable": "T20_PLAYER_CONTEXT_PATH",
    }


def _build_odi(args: argparse.Namespace, scripts: Path, root: Path) -> dict[str, Any]:
    data_dir = _require(args.odi_data_dir, "--odi-data-dir")
    snapshot_lock = _require(args.odi_snapshot_lock, "--odi-snapshot-lock")
    output = root / "odi_context.joblib"
    manifest = root / "odi_context_manifest.json"
    _run(
        [
            sys.executable,
            str(scripts / "build_odi_serving_context.py"),
            "--data-dir",
            str(data_dir),
            "--before-date",
            args.match_date,
            "--snapshot-lock",
            str(snapshot_lock),
            "--output-context",
            str(output),
            "--output-manifest",
            str(manifest),
        ]
    )
    return {
        "context_path": str(output),
        "manifest_path": str(manifest),
        "sha256": _sha256(output),
        "environment_variable": "ODI_CONTEXT_PATH",
    }


def _build_test(args: argparse.Namespace, scripts: Path, root: Path) -> dict[str, Any]:
    data_dir = _require(args.test_data_dir, "--test-data-dir")
    source_manifest = _require(args.test_source_manifest, "--test-source-manifest")
    snapshot_lock = _require(args.test_snapshot_lock, "--test-snapshot-lock")
    output = root / "test_context.joblib"
    manifest = root / "test_context_manifest.json"
    _run(
        [
            sys.executable,
            str(scripts / "build_test_serving_context.py"),
            "--data-dir",
            str(data_dir),
            "--source-manifest",
            str(source_manifest),
            "--snapshot-lock",
            str(snapshot_lock),
            "--before-date",
            args.match_date,
            "--output-context",
            str(output),
            "--output-manifest",
            str(manifest),
        ]
    )
    return {
        "context_path": str(output),
        "manifest_path": str(manifest),
        "sha256": _sha256(output),
        "environment_variable": "TEST_CONTEXT_PATH",
    }


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Build strict-before-match-date serving contexts without changing the "
            "frozen production models."
        )
    )
    parser.add_argument("--match-date", required=True, help="YYYY-MM-DD")
    parser.add_argument(
        "--formats",
        nargs="+",
        choices=["T20", "ODI", "TEST"],
        required=True,
    )
    parser.add_argument("--output-root", type=Path, default=Path("models/context/live"))
    parser.add_argument("--t20-data-dir", type=Path)
    parser.add_argument("--odi-data-dir", type=Path)
    parser.add_argument("--odi-snapshot-lock", type=Path)
    parser.add_argument("--test-data-dir", type=Path)
    parser.add_argument("--test-source-manifest", type=Path)
    parser.add_argument("--test-snapshot-lock", type=Path)
    return parser


def main() -> None:
    args = _parser().parse_args()
    scripts = Path(__file__).resolve().parent
    root = args.output_root / args.match_date
    root.mkdir(parents=True, exist_ok=True)

    selected = list(dict.fromkeys(args.formats))
    contexts: dict[str, dict[str, Any]] = {}
    if "T20" in selected:
        contexts["T20"] = _build_t20(args, scripts, root)
    if "ODI" in selected:
        contexts["ODI"] = _build_odi(args, scripts, root)
    if "TEST" in selected:
        contexts["TEST"] = _build_test(args, scripts, root)

    record = {
        "protocol": "future-match-serving-context-preparation-v1",
        "match_date": args.match_date,
        "formats": selected,
        "contexts": contexts,
        "governance": {
            "strictly_prior_history_only": True,
            "production_model_parameters_changed": False,
            "model_selection_or_tuning_performed": False,
            "spent_holdouts_reopened_for_model_selection": False,
        },
    }
    record_path = root / "context_preparation_record.json"
    record_path.write_text(json.dumps(record, indent=2, sort_keys=True), encoding="utf-8")

    print(json.dumps(record, indent=2, sort_keys=True))
    print(f"record={record_path}")
    for details in contexts.values():
        print(f"set {details['environment_variable']}={details['context_path']}")


if __name__ == "__main__":
    main()
