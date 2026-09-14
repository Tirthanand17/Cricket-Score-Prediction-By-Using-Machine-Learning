"""Build normalized Parquet tables from an extracted Cricsheet snapshot."""

from argparse import ArgumentParser
from pathlib import Path

from cricket_predictor.ingestion.dataset import build_parquet_dataset


def main() -> None:
    parser = ArgumentParser()
    parser.add_argument("--extracted-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--match-types",
        nargs="+",
        default=["T20", "IT20"],
        help="Cricsheet match_type values to retain.",
    )
    args = parser.parse_args()

    manifest = build_parquet_dataset(
        extracted_dir=args.extracted_dir,
        output_dir=args.output_dir,
        allowed_match_types=args.match_types,
    )
    print(
        "built "
        f"matches={manifest['match_count']} "
        f"innings={manifest['innings_count']} "
        f"deliveries={manifest['delivery_count']}"
    )


if __name__ == "__main__":
    main()
