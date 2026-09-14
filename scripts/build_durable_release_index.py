#!/usr/bin/env python3
"""Build the top-level durable production artifact release index."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

PARTS_PROTOCOL = "durable-release-parts-v1"
INDEX_PROTOCOL = "durable-production-artifact-release-index-v1"


def _read_json(path: Path) -> dict[str, object]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"expected JSON object: {path}")
    return payload


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(8 * 1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def build_index(
    *,
    source_lock_path: Path,
    manifests_dir: Path,
) -> dict[str, object]:
    source_lock = _read_json(source_lock_path)
    release = source_lock.get("release")
    formats = source_lock.get("formats")
    if not isinstance(release, dict) or not isinstance(formats, dict):
        raise ValueError("source lock release/formats must be objects")
    if release.get("mode") != "draft_only":
        raise ValueError("release index may only be built for draft_only mode")

    max_asset_bytes = int(release["max_asset_bytes"])
    indexed_formats: dict[str, object] = {}

    for format_name in ("T20", "ODI", "TEST"):
        locked = formats.get(format_name)
        if not isinstance(locked, dict):
            raise ValueError(f"missing source lock format: {format_name}")
        manifest_path = manifests_dir / f"{format_name.lower()}.manifest.json"
        manifest = _read_json(manifest_path)
        if manifest.get("protocol") != PARTS_PROTOCOL:
            raise ValueError(f"invalid parts protocol for {format_name}")

        expected_source_sha = str(locked["artifact_digest"]).removeprefix("sha256:")
        if manifest.get("source_sha256") != expected_source_sha:
            raise ValueError(f"source digest drift in {format_name} parts manifest")
        if int(manifest["source_size_bytes"]) != int(locked["artifact_size_bytes"]):
            raise ValueError(f"source size drift in {format_name} parts manifest")
        if manifest.get("logical_name") != locked.get("release_asset_prefix"):
            raise ValueError(f"logical release name drift for {format_name}")

        parts = manifest.get("parts")
        if not isinstance(parts, list) or not parts:
            raise ValueError(f"empty release parts for {format_name}")
        for record in parts:
            if not isinstance(record, dict):
                raise ValueError(f"invalid part record for {format_name}")
            if int(record["size_bytes"]) > max_asset_bytes:
                raise ValueError(f"release part exceeds size lock for {format_name}")

        indexed_formats[format_name] = {
            "source_artifact_id": int(locked["artifact_id"]),
            "source_artifact_name": str(locked["artifact_name"]),
            "source_artifact_size_bytes": int(locked["artifact_size_bytes"]),
            "source_artifact_digest": str(locked["artifact_digest"]),
            "source_artifact_expires_at": str(locked["expires_at"]),
            "parts_manifest": manifest_path.name,
            "parts_manifest_sha256": _sha256(manifest_path),
            "part_count": int(manifest["part_count"]),
            "parts": parts,
        }

    return {
        "protocol": INDEX_PROTOCOL,
        "release_tag": str(release["tag"]),
        "release_title": str(release["title"]),
        "release_mode": "draft_only",
        "automatic_publication_allowed": False,
        "max_asset_bytes": max_asset_bytes,
        "source_lock_file": source_lock_path.name,
        "source_lock_sha256": _sha256(source_lock_path),
        "formats": indexed_formats,
        "reconstruction_rule": (
            "Concatenate each format's parts in manifest index order and require "
            "the reconstructed SHA-256 to equal source_artifact_digest."
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--source-lock",
        type=Path,
        default=Path("config/durable_artifact_source_lock.json"),
    )
    parser.add_argument("--manifests-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    index = build_index(
        source_lock_path=args.source_lock,
        manifests_dir=args.manifests_dir,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(index, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(json.dumps({"status": "passed", "output": str(args.output)}))


if __name__ == "__main__":
    main()
