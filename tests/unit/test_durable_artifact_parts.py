from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PARTS_SCRIPT = ROOT / "scripts" / "durable_artifact_parts.py"
LOCK_SCRIPT = ROOT / "scripts" / "verify_durable_artifact_source_lock.py"


def _run(*args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, *args],
        cwd=ROOT,
        check=False,
        capture_output=True,
        text=True,
    )


def test_split_and_verify_round_trip(tmp_path: Path) -> None:
    payload = (b"immutable-cricket-model-artifact\n" * 257) + bytes(range(64))
    source = tmp_path / "source.zip"
    source.write_bytes(payload)
    expected_sha = hashlib.sha256(payload).hexdigest()
    parts_dir = tmp_path / "parts"
    manifest_path = tmp_path / "manifest.json"

    split = _run(
        str(PARTS_SCRIPT),
        "split",
        "--source",
        str(source),
        "--output-dir",
        str(parts_dir),
        "--logical-name",
        "t20-actions-artifact.zip",
        "--part-size-limit",
        "997",
        "--expected-size",
        str(len(payload)),
        "--expected-sha256",
        expected_sha,
        "--manifest",
        str(manifest_path),
    )
    assert split.returncode == 0, split.stderr

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert manifest["source_sha256"] == expected_sha
    assert manifest["source_size_bytes"] == len(payload)
    assert manifest["part_count"] > 1
    assert all(part["size_bytes"] <= 997 for part in manifest["parts"])

    reconstructed = tmp_path / "reconstructed.zip"
    verify = _run(
        str(PARTS_SCRIPT),
        "verify",
        "--manifest",
        str(manifest_path),
        "--parts-dir",
        str(parts_dir),
        "--reconstructed-output",
        str(reconstructed),
    )
    assert verify.returncode == 0, verify.stderr
    assert reconstructed.read_bytes() == payload


def test_verify_rejects_tampered_part(tmp_path: Path) -> None:
    payload = b"abcdefghij" * 100
    source = tmp_path / "source.zip"
    source.write_bytes(payload)
    parts_dir = tmp_path / "parts"
    manifest_path = tmp_path / "manifest.json"

    split = _run(
        str(PARTS_SCRIPT),
        "split",
        "--source",
        str(source),
        "--output-dir",
        str(parts_dir),
        "--logical-name",
        "odi-actions-artifact.zip",
        "--part-size-limit",
        "256",
        "--manifest",
        str(manifest_path),
    )
    assert split.returncode == 0, split.stderr

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    first_part = parts_dir / manifest["parts"][0]["filename"]
    first_part.write_bytes(first_part.read_bytes() + b"tamper")

    verify = _run(
        str(PARTS_SCRIPT),
        "verify",
        "--manifest",
        str(manifest_path),
        "--parts-dir",
        str(parts_dir),
    )
    assert verify.returncode != 0


def test_verify_rejects_unsafe_part_name(tmp_path: Path) -> None:
    parts_dir = tmp_path / "parts"
    parts_dir.mkdir()
    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(
        json.dumps(
            {
                "protocol": "durable-release-parts-v1",
                "logical_name": "test-actions-artifact.zip",
                "source_filename": "source.zip",
                "source_size_bytes": 1,
                "source_sha256": hashlib.sha256(b"x").hexdigest(),
                "part_size_limit_bytes": 100,
                "part_count": 1,
                "parts": [
                    {
                        "index": 1,
                        "filename": "../escape.part",
                        "size_bytes": 1,
                        "sha256": hashlib.sha256(b"x").hexdigest(),
                    }
                ],
            }
        ),
        encoding="utf-8",
    )

    verify = _run(
        str(PARTS_SCRIPT),
        "verify",
        "--manifest",
        str(manifest_path),
        "--parts-dir",
        str(parts_dir),
    )
    assert verify.returncode != 0


def test_repository_durable_source_lock_matches_evidence() -> None:
    result = _run(str(LOCK_SCRIPT))
    assert result.returncode == 0, result.stderr
    payload = json.loads(result.stdout)
    assert payload["status"] == "passed"
    assert payload["formats"] == ["ODI", "T20", "TEST"]
    assert payload["release_mode"] == "draft_only"
