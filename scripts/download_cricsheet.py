"""Download an immutable official Cricsheet dataset snapshot."""

import json
from argparse import ArgumentParser
from pathlib import Path

from cricket_predictor.ingestion.cricsheet import download_snapshot, extract_snapshot


def main() -> None:
    parser = ArgumentParser()
    parser.add_argument("--dataset", choices=["t20i"], default="t20i")
    parser.add_argument("--output-root", type=Path, default=Path("data/raw/cricsheet"))
    parser.add_argument("--snapshot-id", default=None)
    parser.add_argument(
        "--expected-sha256",
        default=None,
        help="Fail closed unless the downloaded archive matches this SHA-256.",
    )
    parser.add_argument("--extract", action="store_true")
    args = parser.parse_args()

    snapshot_dir = download_snapshot(
        dataset=args.dataset,
        output_root=args.output_root,
        snapshot_id=args.snapshot_id,
        expected_sha256=args.expected_sha256,
    )
    manifest_path = snapshot_dir / "source_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    print(f"snapshot={snapshot_dir}")
    print(f"source_manifest={manifest_path}")
    print(f"archive_sha256={manifest['sha256']}")
    print(f"archive_sha256_locked={manifest['sha256_locked']}")
    if args.extract:
        extracted = extract_snapshot(snapshot_dir)
        print(f"extracted={extracted}")


if __name__ == "__main__":
    main()
