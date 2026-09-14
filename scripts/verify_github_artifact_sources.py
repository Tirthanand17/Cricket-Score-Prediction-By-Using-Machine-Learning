#!/usr/bin/env python3
"""Verify locked GitHub Actions artifact metadata before durable provisioning."""

from __future__ import annotations

import argparse
import json
import os
import urllib.error
import urllib.request
from pathlib import Path

API_VERSION = "2022-11-28"


def _read_json(path: Path) -> dict[str, object]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"expected JSON object: {path}")
    return payload


def _mapping(payload: dict[str, object], key: str) -> dict[str, object]:
    value = payload.get(key)
    if not isinstance(value, dict):
        raise ValueError(f"expected object at {key}")
    return value


def _fetch_artifact(
    *,
    repository: str,
    artifact_id: int,
    token: str,
) -> dict[str, object]:
    url = f"https://api.github.com/repos/{repository}/actions/artifacts/{artifact_id}"
    request = urllib.request.Request(
        url,
        headers={
            "Accept": "application/vnd.github+json",
            "Authorization": f"Bearer {token}",
            "X-GitHub-Api-Version": API_VERSION,
            "User-Agent": "cricket-score-prediction-artifact-verifier",
        },
    )
    try:
        with urllib.request.urlopen(request, timeout=60) as response:
            payload = json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        raise RuntimeError(
            f"GitHub artifact metadata request failed: HTTP {exc.code}"
        ) from exc
    if not isinstance(payload, dict):
        raise ValueError("GitHub artifact metadata must be an object")
    return payload


def validate_metadata(
    *,
    format_name: str,
    locked: dict[str, object],
    observed: dict[str, object],
) -> dict[str, object]:
    comparisons = {
        "id": (observed.get("id"), locked.get("artifact_id")),
        "name": (observed.get("name"), locked.get("artifact_name")),
        "size_in_bytes": (
            observed.get("size_in_bytes"),
            locked.get("artifact_size_bytes"),
        ),
        "digest": (observed.get("digest"), locked.get("artifact_digest")),
        "expires_at": (observed.get("expires_at"), locked.get("expires_at")),
    }
    for label, (actual, expected) in comparisons.items():
        if actual != expected:
            raise ValueError(
                f"{format_name} {label} mismatch: "
                f"expected={expected!r} observed={actual!r}"
            )

    if observed.get("expired") is not False:
        raise ValueError(f"{format_name} source artifact is expired")

    workflow_run = observed.get("workflow_run")
    if not isinstance(workflow_run, dict):
        raise ValueError(f"{format_name} artifact has no workflow_run metadata")
    if workflow_run.get("id") != locked.get("workflow_run_id"):
        raise ValueError(f"{format_name} workflow run id drifted")
    if workflow_run.get("head_sha") != locked.get("workflow_head_sha"):
        raise ValueError(f"{format_name} workflow head SHA drifted")

    return {
        "status": "passed",
        "artifact_id": int(locked["artifact_id"]),
        "artifact_name": str(locked["artifact_name"]),
        "size_in_bytes": int(locked["artifact_size_bytes"]),
        "digest": str(locked["artifact_digest"]),
        "expires_at": str(locked["expires_at"]),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--source-lock",
        type=Path,
        default=Path("config/durable_artifact_source_lock.json"),
    )
    parser.add_argument("--repository")
    parser.add_argument("--metadata-dir", type=Path)
    args = parser.parse_args()

    token = os.environ.get("GITHUB_TOKEN", "")
    if not token:
        raise RuntimeError("GITHUB_TOKEN is required")

    source_lock = _read_json(args.source_lock)
    repository = args.repository or str(source_lock["repository"])
    if repository != source_lock.get("repository"):
        raise ValueError("repository does not match durable source lock")

    formats = _mapping(source_lock, "formats")
    results: dict[str, object] = {}
    if args.metadata_dir is not None:
        args.metadata_dir.mkdir(parents=True, exist_ok=True)

    for format_name in ("T20", "ODI", "TEST"):
        locked = _mapping(formats, format_name)
        observed = _fetch_artifact(
            repository=repository,
            artifact_id=int(locked["artifact_id"]),
            token=token,
        )
        results[format_name] = validate_metadata(
            format_name=format_name,
            locked=locked,
            observed=observed,
        )
        if args.metadata_dir is not None:
            output = args.metadata_dir / f"{format_name.lower()}-artifact-metadata.json"
            output.write_text(
                json.dumps(observed, indent=2, sort_keys=True) + "\n",
                encoding="utf-8",
            )

    print(
        json.dumps(
            {
                "status": "passed",
                "repository": repository,
                "formats": results,
            },
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
