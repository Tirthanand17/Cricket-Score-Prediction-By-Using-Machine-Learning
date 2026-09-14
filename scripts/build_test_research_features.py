"""Build Test first-innings checkpoint features without materializing final labels."""

from __future__ import annotations

import json
from argparse import ArgumentParser
from pathlib import Path

import pandas as pd
import pyarrow.dataset as ds

from cricket_predictor.features.test_first_innings import (
    TEST_NUMERIC_FEATURES,
    build_test_first_innings_checkpoint_features,
)


def _load(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _filtered_parquet(path: Path, ids: list[str]) -> pd.DataFrame:
    dataset = ds.dataset(path, format="parquet")
    return dataset.to_table(filter=ds.field("match_id").isin(ids)).to_pandas()


def main() -> None:
    parser = ArgumentParser()
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--split-lock", type=Path, required=True)
    parser.add_argument("--design-lock", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()

    split_lock = _load(args.split_lock)
    design_lock = _load(args.design_lock)
    if design_lock.get("protocol") != "test-target-design-v1":
        raise ValueError("unsupported Test target design")
    if design_lock["final_holdout"].get("opened") is not False:
        raise ValueError("Test final holdout must remain closed")

    matches = pd.read_parquet(args.data_dir / "matches.parquet")
    matches["date"] = pd.to_datetime(matches["date"], errors="raise").dt.normalize()
    final_start = pd.Timestamp(split_lock["splits"]["final_holdout"]["date_start"])
    pre_final_matches = matches[matches["date"] < final_start].copy()
    if pre_final_matches.empty:
        raise ValueError("Test pre-final source is empty")
    if (pre_final_matches["date"] >= final_start).any():
        raise AssertionError("Test final holdout leaked into feature source")

    ids = pre_final_matches["match_id"].astype(str).tolist()
    innings = _filtered_parquet(args.data_dir / "innings.parquet", ids)
    deliveries = _filtered_parquet(args.data_dir / "deliveries.parquet", ids)
    features = build_test_first_innings_checkpoint_features(
        matches=pre_final_matches,
        innings=innings,
        deliveries=deliveries,
    )

    args.output_dir.mkdir(parents=True, exist_ok=False)
    manifest: dict[str, object] = {
        "protocol": "test-pre-final-checkpoint-features-v1",
        "feature_count": len(TEST_NUMERIC_FEATURES),
        "features": TEST_NUMERIC_FEATURES,
        "final_holdout_opened": False,
        "final_holdout_labels_materialized": False,
        "partitions": {},
    }

    for name in ("train", "tuning", "calibration"):
        locked = split_lock["splits"][name]
        start = pd.Timestamp(locked["date_start"])
        end = pd.Timestamp(locked["date_end"])
        partition = features[(features["date"] >= start) & (features["date"] <= end)].copy()
        if partition.empty:
            raise ValueError(f"Test feature partition {name} is empty")
        path = args.output_dir / f"{name}.parquet"
        partition.to_parquet(path, index=False)
        manifest["partitions"][name] = {
            "rows": int(len(partition)),
            "matches": int(partition["match_id"].nunique()),
            "date_start": partition["date"].min().date().isoformat(),
            "date_end": partition["date"].max().date().isoformat(),
            "checkpoint_rows": {
                str(key): int(value)
                for key, value in partition["checkpoint"].value_counts().sort_index().items()
            },
        }

    manifest_path = args.output_dir / "feature_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8")
    print(json.dumps(manifest, indent=2, sort_keys=True))
    print(f"features={args.output_dir}")


if __name__ == "__main__":
    main()
