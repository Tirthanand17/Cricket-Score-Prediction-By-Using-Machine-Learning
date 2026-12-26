#!/usr/bin/env python3
"""Prepare the public frozen models one format at a time, without a GitHub login."""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import zipfile
from pathlib import Path

if __package__:
    from .durable_artifact_parts import _load_manifest, sha256_file, verify_parts
else:
    from durable_artifact_parts import _load_manifest, sha256_file, verify_parts

CONFIG = Path(__file__).resolve().parents[1] / "config"

REPOSITORY = "Tirthanand17/Cricket-Score-Prediction-By-Using-Machine-Learning"
RELEASE_TAG = "production-artifacts-2026-09-14-v1"
FORMATS = {
    "t20": {
        "manifest": "t20.manifest.json",
        "model_glob": "manifest.json",
        "model_is_parent": True,
    },
    "odi": {
        "manifest": "odi.manifest.json",
        "model_glob": "odi-model.joblib",
        "context_glob": "odi-context.joblib",
    },
    "test": {
        "manifest": "test.manifest.json",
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


def download_part(path: Path, size: int, digest: str) -> None:
    """Resume an interrupted transfer and never reuse a damaged complete part."""
    if path.is_file() and path.stat().st_size >= size:
        if path.stat().st_size == size and sha256_file(path) == digest:
            return
        path.unlink()
    url = f"https://github.com/{REPOSITORY}/releases/download/{RELEASE_TAG}/{path.name}"
    print(f"Downloading {path.name} ...", flush=True)
    run("curl", "-fLSs", "--retry", "5", "--connect-timeout", "30", "-C", "-", "-o", str(path), url)
    if path.stat().st_size != size or sha256_file(path) != digest:
        path.unlink()
        raise ValueError(f"Invalid download for {path.name}. Run setup again.")


def materialize_format(
    root: Path, name: str, config: dict[str, object], *, force: bool = False
) -> dict[str, str]:
    downloads = root / "downloads" / name
    extracted = root / "models" / name
    marker = extracted / ".codespaces_materialized.json"
    lock = json.loads((CONFIG / "durable_artifact_source_lock.json").read_text())
    digest = lock["formats"][name.upper()]["artifact_digest"]
    if marker.is_file() and not force:
        payload = json.loads(marker.read_text(encoding="utf-8"))
        model = Path(payload["model_path"])
        if config.get("model_is_parent"):
            model = model / "manifest.json"
        if (
            payload.get("artifact_digest") == digest
            and model.is_file()
            and (
                not config.get("context_glob")
                or Path(payload.get("frozen_context_path", "")).is_file()
            )
        ):
            return payload

    downloads.mkdir(parents=True, exist_ok=True)
    manifest = _load_manifest(CONFIG / "release" / str(config["manifest"]))
    if "sha256:" + str(manifest["source_sha256"]) != digest:
        raise ValueError(f"{name} release manifest does not match the source lock")
    for record in manifest["parts"]:
        part = downloads / record["filename"]
        if force:
            part.unlink(missing_ok=True)
        download_part(part, record["size_bytes"], record["sha256"])
    archive = root / "reconstructed" / f"{name}.zip"
    archive.parent.mkdir(parents=True, exist_ok=True)
    print(f"Verifying and reconstructing {name.upper()} artifact...")
    verify_parts(manifest=manifest, parts_dir=downloads, reconstructed_output=archive)

    # Part files are no longer needed after aggregate verification succeeds.
    for path in downloads.glob("*.part-*"):
        path.unlink()

    print(f"Extracting {name.upper()} artifact...")
    if extracted.exists():
        shutil.rmtree(extracted)
    with zipfile.ZipFile(archive) as zf:
        zf.extractall(extracted)
    archive.unlink()

    model = first(extracted, str(config["model_glob"]))
    model_path = model.parent if bool(config.get("model_is_parent")) else model
    payload = {
        "format": name.upper(),
        "model_path": str(model_path.resolve()),
        "release_tag": RELEASE_TAG,
        "artifact_digest": digest,
    }
    context_glob = config.get("context_glob")
    if context_glob:
        payload["frozen_context_path"] = str(first(extracted, str(context_glob)).resolve())

    marker.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return payload


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--runtime-root", type=Path, required=True)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    root = args.runtime_root.resolve()
    root.mkdir(parents=True, exist_ok=True)

    results = {
        name: materialize_format(root, name, cfg, force=args.force) for name, cfg in FORMATS.items()
    }
    output = root / "model_paths.json"
    output.write_text(json.dumps(results, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"model_paths={output}")


if __name__ == "__main__":
    main()
