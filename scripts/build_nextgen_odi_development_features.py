"""Build next-generation ODI development features without touching spent final data."""

from __future__ import annotations

import json
from argparse import ArgumentParser
from pathlib import Path

import pandas as pd

from cricket_predictor.features.odi import (
    ODI_AUGMENTED_NUMERIC_FEATURES,
    build_odi_first_innings_features,
)
from cricket_predictor.modeling.walk_forward import assert_no_spent_holdout_dates


def _load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def build_development_features(
    *,
    matches: pd.DataFrame,
    innings: pd.DataFrame,
    deliveries: pd.DataFrame,
    nextgen_lock: dict,
) -> tuple[pd.DataFrame, dict[str, object]]:
    if nextgen_lock.get("protocol") != "next-generation-accuracy-research-v1":
        raise ValueError("unsupported next-generation accuracy lock protocol")

    odi = nextgen_lock["formats"]["ODI"]
    development_end = pd.Timestamp(odi["historical_development_end"]).normalize()
    spent_start = pd.Timestamp(odi["spent_holdout_start"]).normalize()
    spent_end = pd.Timestamp(odi["spent_holdout_end"]).normalize()

    work_matches = matches.copy()
    work_matches["date"] = pd.to_datetime(work_matches["date"], errors="raise").dt.normalize()
    work_matches = work_matches[work_matches["format"] == "ODI"].copy()
    development_matches = work_matches[work_matches["date"] <= development_end].copy()
    if development_matches.empty:
        raise ValueError("next-generation ODI development match set is empty")

    assert_no_spent_holdout_dates(
        development_matches,
        spent_start=spent_start,
        spent_end=spent_end,
    )

    allowed_ids = set(development_matches["match_id"].astype(str))
    development_innings = innings[
        innings["match_id"].astype(str).isin(allowed_ids)
    ].copy()
    development_deliveries = deliveries[
        deliveries["match_id"].astype(str).isin(allowed_ids)
    ].copy()

    features = build_odi_first_innings_features(
        matches=development_matches,
        innings=development_innings,
        deliveries=development_deliveries,
        require_known_full_length=True,
    )
    if features.empty:
        raise ValueError("next-generation ODI feature builder produced no rows")

    feature_dates = pd.to_datetime(features["date"], errors="raise").dt.normalize()
    if feature_dates.max() > development_end:
        raise AssertionError("ODI development features exceed locked historical cutoff")
    assert_no_spent_holdout_dates(
        features,
        spent_start=spent_start,
        spent_end=spent_end,
    )

    missing = sorted(set(ODI_AUGMENTED_NUMERIC_FEATURES) - set(features.columns))
    if missing:
        raise ValueError(f"ODI augmented features missing: {missing}")

    report: dict[str, object] = {
        "protocol": "next-generation-odi-development-features-v1",
        "evidence_status": "development_only",
        "historical_development_end": development_end.date().isoformat(),
        "spent_holdout_start": spent_start.date().isoformat(),
        "spent_holdout_end": spent_end.date().isoformat(),
        "spent_holdout_rows_materialized": False,
        "rows": int(len(features)),
        "eligible_matches": int(features["match_id"].nunique()),
        "date_start": feature_dates.min().date().isoformat(),
        "date_end": feature_dates.max().date().isoformat(),
        "feature_count": len(ODI_AUGMENTED_NUMERIC_FEATURES),
        "features": list(ODI_AUGMENTED_NUMERIC_FEATURES),
        "same_day_history_allowed": False,
        "future_history_allowed": False,
        "generic_accuracy_claim_allowed": False,
    }
    return features.reset_index(drop=True), report


def main() -> None:
    parser = ArgumentParser()
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument(
        "--nextgen-lock",
        type=Path,
        default=Path("config/next_generation_accuracy_lock.json"),
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()

    matches = pd.read_parquet(args.data_dir / "matches.parquet")
    innings = pd.read_parquet(args.data_dir / "innings.parquet")
    deliveries = pd.read_parquet(args.data_dir / "deliveries.parquet")
    features, report = build_development_features(
        matches=matches,
        innings=innings,
        deliveries=deliveries,
        nextgen_lock=_load_json(args.nextgen_lock),
    )

    args.output_dir.mkdir(parents=True, exist_ok=False)
    features.to_parquet(args.output_dir / "development.parquet", index=False)
    (args.output_dir / "feature_manifest.json").write_text(
        json.dumps(report, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    print(json.dumps(report, indent=2, sort_keys=True))
    print(f"features={args.output_dir}")


if __name__ == "__main__":
    main()
