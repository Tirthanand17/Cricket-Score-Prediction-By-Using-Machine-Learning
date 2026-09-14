"""Download an immutable official Cricsheet dataset snapshot."""

import json
from argparse import ArgumentParser
from pathlib import Path

from cricket_predictor.ingestion import cricsheet


def _snapshot_lock(lock_file: Path, dataset: str) -> tuple[str, str | None]:
    lock = json.loads(lock_file.read_text(encoding="utf-8"))
    if lock.get("dataset") != dataset:
        raise ValueError(
            f"snapshot lock dataset {lock.get('dataset')!r} does not match {dataset!r}"
        )
    digest = lock.get("sha256")
    if not isinstance(digest, str):
        raise ValueError("snapshot lock is missing string sha256")

    mirror_url = lock.get("mirror_url")
    if mirror_url is not None:
        if not isinstance(mirror_url, str) or not mirror_url.startswith("https://"):
            raise ValueError("snapshot lock mirror_url must be an https URL")
    return digest, mirror_url


def main() -> None:
    parser = ArgumentParser()
    parser.add_argument(
        "--dataset",
        choices=sorted(cricsheet.CRICSHEET_ARCHIVES),
        default="t20i",
    )
    parser.add_argument("--output-root", type=Path, default=Path("data/raw/cricsheet"))
    parser.add_argument("--snapshot-id", default=None)
    lock_group = parser.add_mutually_exclusive_group()
    lock_group.add_argument(
        "--expected-sha256",
        default=None,
        help="Fail closed unless the downloaded archive matches this SHA-256.",
    )
    lock_group.add_argument(
        "--lock-file",
        type=Path,
        default=None,
        help="JSON snapshot lock containing dataset and sha256 fields.",
    )
    parser.add_argument("--extract", action="store_true")
    args = parser.parse_args()

    expected_sha256 = args.expected_sha256
    if args.lock_file is not None:
        expected_sha256, mirror_url = _snapshot_lock(args.lock_file, args.dataset)
        if mirror_url is not None:
            cricsheet.CRICSHEET_ARCHIVES[args.dataset] = mirror_url

    snapshot_dir = cricsheet.download_snapshot(
        dataset=args.dataset,
        output_root=args.output_root,
        snapshot_id=args.snapshot_id,
        expected_sha256=expected_sha256,
    )
    manifest_path = snapshot_dir / "source_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    print(f"snapshot={snapshot_dir}")
    print(f"source_manifest={manifest_path}")
    print(f"archive_sha256={manifest['sha256']}")
    print(f"archive_sha256_locked={manifest['sha256_locked']}")
    if args.extract:
        extracted = cricsheet.extract_snapshot(snapshot_dir)
        print(f"extracted={extracted}")


if __name__ == "__main__":
    main()
