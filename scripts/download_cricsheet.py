"""Download an immutable official Cricsheet dataset snapshot."""

from argparse import ArgumentParser
from pathlib import Path

from cricket_predictor.ingestion.cricsheet import download_snapshot, extract_snapshot


def main() -> None:
    parser = ArgumentParser()
    parser.add_argument("--dataset", choices=["t20i"], default="t20i")
    parser.add_argument("--output-root", type=Path, default=Path("data/raw/cricsheet"))
    parser.add_argument("--snapshot-id", default=None)
    parser.add_argument("--extract", action="store_true")
    args = parser.parse_args()

    snapshot_dir = download_snapshot(
        dataset=args.dataset,
        output_root=args.output_root,
        snapshot_id=args.snapshot_id,
    )
    print(f"snapshot={snapshot_dir}")
    if args.extract:
        extracted = extract_snapshot(snapshot_dir)
        print(f"extracted={extracted}")


if __name__ == "__main__":
    main()
