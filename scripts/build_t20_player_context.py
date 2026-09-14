"""Build a deployable T20 player-context snapshot for one match date."""

from __future__ import annotations

from argparse import ArgumentParser
from pathlib import Path

import pandas as pd

from cricket_predictor.features.player_context_io import save_t20_player_context_store
from cricket_predictor.features.player_history import build_t20_player_context_store
from cricket_predictor.validation.data_quality import validate_normalized_frames


def main() -> None:
    parser = ArgumentParser()
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument(
        "--before-date",
        required=True,
        help="Match date (YYYY-MM-DD). Only earlier dates are included.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("models/context/t20_player_context.joblib"),
    )
    args = parser.parse_args()

    matches = pd.read_parquet(args.data_dir / "matches.parquet")
    innings = pd.read_parquet(args.data_dir / "innings.parquet")
    deliveries = pd.read_parquet(args.data_dir / "deliveries.parquet")
    validate_normalized_frames(matches=matches, innings=innings, deliveries=deliveries)

    cutoff = pd.Timestamp(args.before_date).normalize()
    store = build_t20_player_context_store(
        matches=matches,
        deliveries=deliveries,
        before_date=cutoff,
    )
    save_t20_player_context_store(store, args.output)

    print(f"player_context={args.output}")
    print(f"before_date={store.before_date}")
    print(f"batters={len(store.batting)}")
    print(f"bowlers={len(store.bowling)}")


if __name__ == "__main__":
    main()
