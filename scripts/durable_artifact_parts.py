#!/usr/bin/env python3
"""Split and verify immutable workflow-artifact ZIPs for durable release storage."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import BinaryIO

BUFFER_BYTES = 8 * 1024 * 1024
PROTOCOL = "durable-release-parts-v1"


def _sha256_stream(handle: BinaryIO) -> str:
    digest = hashlib.sha256()
    while chunk := handle.read(BUFFER_BYTES):
        digest.update(chunk)
    return digest.hexdigest()


def sha256_file(path: Path) -> str:
    with path.open("rb") as handle:
        return _sha256_stream(handle)


def _validate_asset_name(name: str) -> None:
    if not name or Path(name).name != name or name in {".", ".."}:
        raise ValueError(f"unsafe release asset name: {name!r}")


def split_artifact(
    *,
    source: Path,
    output_dir: Path,
    logical_name: str,
    part_size_limit: int,
    expected_size: int | None = None,
    expected_sha256: str | None = None,
) -> dict[str, object]:
    """Split a source artifact without changing any source byte."""
    if not source.is_file():
        raise FileNotFoundError(source)
    if part_size_limit <= 0:
        raise ValueError("part_size_limit must be positive")
    _validate_asset_name(logical_name)

    output_dir.mkdir(parents=True, exist_ok=True)
    source_size = source.stat().st_size
    if expected_size is not None and source_size != expected_size:
        raise ValueError(
            f"source size mismatch: expected={expected_size} observed={source_size}"
        )

    source_digest = hashlib.sha256()
    parts: list[dict[str, object]] = []

    with source.open("rb") as input_handle:
        index = 1
        while True:
            first = input_handle.read(min(BUFFER_BYTES, part_size_limit))
            if not first:
                break

            filename = f"{logical_name}.part-{index:04d}"
            _validate_asset_name(filename)
            part_path = output_dir / filename
            part_digest = hashlib.sha256()
            written = 0

            with part_path.open("wb") as output_handle:
                chunk = first
                while chunk:
                    output_handle.write(chunk)
                    source_digest.update(chunk)
                    part_digest.update(chunk)
                    written += len(chunk)
                    remaining = part_size_limit - written
                    if remaining <= 0:
                        break
                    chunk = input_handle.read(min(BUFFER_BYTES, remaining))

            parts.append(
                {
                    "index": index,
                    "filename": filename,
                    "size_bytes": written,
                    "sha256": part_digest.hexdigest(),
                }
            )
            index += 1

    observed_sha256 = source_digest.hexdigest()
    if expected_sha256 is not None and observed_sha256 != expected_sha256:
        raise ValueError(
            "source digest mismatch: "
            f"expected={expected_sha256} observed={observed_sha256}"
        )

    if not parts:
        raise ValueError("source artifact is empty")

    manifest: dict[str, object] = {
        "protocol": PROTOCOL,
        "logical_name": logical_name,
        "source_filename": source.name,
        "source_size_bytes": source_size,
        "source_sha256": observed_sha256,
        "part_size_limit_bytes": part_size_limit,
        "part_count": len(parts),
        "parts": parts,
    }
    return manifest


def verify_parts(
    *,
    manifest: dict[str, object],
    parts_dir: Path,
    reconstructed_output: Path | None = None,
) -> dict[str, object]:
    """Verify every part and the aggregate source digest in streaming order."""
    if manifest.get("protocol") != PROTOCOL:
        raise ValueError("unsupported durable parts manifest protocol")

    parts = manifest.get("parts")
    if not isinstance(parts, list) or not parts:
        raise ValueError("manifest parts must be a non-empty list")

    expected_count = int(manifest["part_count"])
    if expected_count != len(parts):
        raise ValueError("manifest part_count does not match parts list")

    aggregate_digest = hashlib.sha256()
    aggregate_size = 0
    output_handle = (
        reconstructed_output.open("wb") if reconstructed_output is not None else None
    )
    try:
        for expected_index, record in enumerate(parts, start=1):
            if not isinstance(record, dict):
                raise ValueError("part record must be an object")
            if int(record["index"]) != expected_index:
                raise ValueError("part indexes must be contiguous and ordered")

            filename = str(record["filename"])
            _validate_asset_name(filename)
            part_path = parts_dir / filename
            if not part_path.is_file():
                raise FileNotFoundError(part_path)

            expected_size = int(record["size_bytes"])
            observed_size = part_path.stat().st_size
            if observed_size != expected_size:
                raise ValueError(
                    f"part size mismatch for {filename}: "
                    f"expected={expected_size} observed={observed_size}"
                )

            part_digest = hashlib.sha256()
            with part_path.open("rb") as handle:
                while chunk := handle.read(BUFFER_BYTES):
                    part_digest.update(chunk)
                    aggregate_digest.update(chunk)
                    aggregate_size += len(chunk)
                    if output_handle is not None:
                        output_handle.write(chunk)

            observed_part_sha = part_digest.hexdigest()
            expected_part_sha = str(record["sha256"])
            if observed_part_sha != expected_part_sha:
                raise ValueError(
                    f"part digest mismatch for {filename}: "
                    f"expected={expected_part_sha} observed={observed_part_sha}"
                )
    finally:
        if output_handle is not None:
            output_handle.close()

    expected_size = int(manifest["source_size_bytes"])
    if aggregate_size != expected_size:
        raise ValueError(
            "aggregate size mismatch: "
            f"expected={expected_size} observed={aggregate_size}"
        )

    observed_sha = aggregate_digest.hexdigest()
    expected_sha = str(manifest["source_sha256"])
    if observed_sha != expected_sha:
        raise ValueError(
            f"aggregate digest mismatch: expected={expected_sha} observed={observed_sha}"
        )

    return {
        "status": "passed",
        "part_count": len(parts),
        "source_size_bytes": aggregate_size,
        "source_sha256": observed_sha,
    }


def _load_manifest(path: Path) -> dict[str, object]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError("manifest must be a JSON object")
    return payload


def _write_json(path: Path, payload: dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    subparsers = parser.add_subparsers(dest="command", required=True)

    split_parser = subparsers.add_parser("split")
    split_parser.add_argument("--source", type=Path, required=True)
    split_parser.add_argument("--output-dir", type=Path, required=True)
    split_parser.add_argument("--logical-name", required=True)
    split_parser.add_argument("--part-size-limit", type=int, required=True)
    split_parser.add_argument("--expected-size", type=int)
    split_parser.add_argument("--expected-sha256")
    split_parser.add_argument("--manifest", type=Path, required=True)

    verify_parser = subparsers.add_parser("verify")
    verify_parser.add_argument("--manifest", type=Path, required=True)
    verify_parser.add_argument("--parts-dir", type=Path, required=True)
    verify_parser.add_argument("--reconstructed-output", type=Path)
    return parser


def main() -> None:
    args = _build_parser().parse_args()
    if args.command == "split":
        manifest = split_artifact(
            source=args.source,
            output_dir=args.output_dir,
            logical_name=args.logical_name,
            part_size_limit=args.part_size_limit,
            expected_size=args.expected_size,
            expected_sha256=args.expected_sha256,
        )
        _write_json(args.manifest, manifest)
        result = verify_parts(
            manifest=manifest,
            parts_dir=args.output_dir,
        )
        print(json.dumps(result, sort_keys=True))
        return

    manifest = _load_manifest(args.manifest)
    if args.reconstructed_output is not None:
        args.reconstructed_output.parent.mkdir(parents=True, exist_ok=True)
    result = verify_parts(
        manifest=manifest,
        parts_dir=args.parts_dir,
        reconstructed_output=args.reconstructed_output,
    )
    print(json.dumps(result, sort_keys=True))


if __name__ == "__main__":
    main()
