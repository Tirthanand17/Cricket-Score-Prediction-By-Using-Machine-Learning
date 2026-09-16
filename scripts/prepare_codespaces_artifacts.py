#!/usr/bin/env python3
"""Materialize frozen release artifacts efficiently in Linux/Codespaces.

The helper downloads the exact private release parts with authenticated GitHub CLI,
verifies the durable manifests, reconstructs and extracts one format at a time, and
removes transient part/ZIP bytes after successful extraction to reduce disk pressure.
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import zipfile
from pathlib import Path

from durable_artifact_parts import _load_manifest, verify_parts

REPOSITORY = "Tirthanand17/Cricket-Score-Prediction-By-Using-Machine-Learning"
RELEASE_TAG = "production-artifacts-2026-09-14-v1"
FORMATS = {
    "t20": {
        "manifest": "t20.manifest.json",
        "pattern": "t20-actions-artifact.zip.part-*",
        "model_glob": "manifest.json",
        "model_is_parent": True,
    },
    "odi": {
        "manifest": "odi.manifest.json",
        "pattern": "odi-actions-artifact.zip.part-*",
        "model_glob": "odi-model.joblib",
        "context_glob": "odi-context.joblib",
    },
    "test": {
        "manifest": "test.manifest.json",
        "pattern": "test-actions-artifact.zip.part-*",
        "model_glob": "test_model.joblib",
        "context_glob": "test_context.joblib",
    },
}


def run(*args: str) -> None:
    subprocess.run(args, check=True)


def first(root: Path, pattern: str) -> Path:
    matches = sorted(root.rglob(pattern))
    if not matches:
        raise FileNotFoundError(f"{pattern} not found under {root}")
    return matches[0]


def materialize_format(root: Path, name: str, config: dict[str, object]) -> dict[str, str]:
    downloads = root / "downloads" / name
    extracted = root / "models" / name
    marker = extracted / ".codespaces_materialized.json"
    if marker.is_file():
        payload = json.loads(marker.read_text(encoding="utf-8"))
        model_path = Path(payload["model_path"])
        if model_path.exists():
            return payload

    shutil.rmtree(downloads, ignore_errors=True)
    shutil.rmtree(extracted, ignore_errors=True)
    downloads.mkdir(parents=True, exist_ok=True)
    extracted.mkdir(parents=True, exist_ok=True)

    manifest_name = str(config["manifest"])
    pattern = str(config["pattern"])
    print(f"Downloading frozen {name.upper()} release assets...")
    run(
        "gh",
        "release",
        "download",
        RELEASE_TAG,
        "--repo",
        REPOSITORY,
        "--pattern",
        manifest_name,
        "--pattern",
        pattern,
        "--dir",
        str(downloads),
        "--clobber",
    )

    manifest_path = downloads / manifest_name
    manifest = _load_manifest(manifest_path)
    archive_name = str(manifest["source_filename"])
    archive = root / "reconstructed" / archive_name
    archive.parent.mkdir(parents=True, exist_ok=True)
    print(f"Verifying and reconstructing {name.upper()} artifact...")
    verify_parts(manifest=manifest, parts_dir=downloads, reconstructed_output=archive)

    # Part files are no longer needed after aggregate verification succeeds.
    for path in downloads.glob("*.part-*"):
        path.unlink()

    print(f"Extracting {name.upper()} artifact...")
    with zipfile.ZipFile(archive) as zf:
        zf.extractall(extracted)
    archive.unlink()

    model = first(extracted, str(config["model_glob"]))
    model_path = model.parent if bool(config.get("model_is_parent")) else model
    payload = {
        "format": name.upper(),
        "model_path": str(model_path.resolve()),
        "release_tag": RELEASE_TAG,
    }
    context_glob = config.get("context_glob")
    if context_glob:
        payload["frozen_context_path"] = str(first(extracted, str(context_glob)).resolve())

    marker.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return payload


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--runtime-root", type=Path, required=True)
    args = parser.parse_args()
    root = args.runtime_root.resolve()
    root.mkdir(parents=True, exist_ok=True)

    run("gh", "auth", "status", "--hostname", "github.com")
    results = {name: materialize_format(root, name, cfg) for name, cfg in FORMATS.items()}
    output = root / "model_paths.json"
    output.write_text(json.dumps(results, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"model_paths={output}")


if __name__ == "__main__":
    main()
