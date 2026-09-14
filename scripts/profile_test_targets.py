"""Inspect Test first-innings target structure without opening the final holdout."""

from __future__ import annotations

import json
from argparse import ArgumentParser
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

CHECKPOINT_OVERS = (20, 40, 60, 80, 100)
MODEL_TERMINATIONS = ("all_out", "declared")
TERMINATIONS = ("all_out", "declared", "forfeited", "other")


def _quantiles(series: pd.Series) -> dict[str, float | None]:
    values = pd.to_numeric(series, errors="raise").astype(float)
    if values.empty:
        return {key: None for key in ("mean", "p10", "p25", "p50", "p75", "p90")}
    return {
        "mean": float(values.mean()),
        "p10": float(values.quantile(0.10)),
        "p25": float(values.quantile(0.25)),
        "p50": float(values.quantile(0.50)),
        "p75": float(values.quantile(0.75)),
        "p90": float(values.quantile(0.90)),
    }


def _partition_name(date: pd.Timestamp, lock: dict[str, Any]) -> str:
    for name in ("train", "tuning", "calibration"):
        split = lock["splits"][name]
        if pd.Timestamp(split["date_start"]) <= date <= pd.Timestamp(split["date_end"]):
            return name
    raise ValueError(f"date {date.date().isoformat()} is outside pre-final locked splits")


def build_target_profile(
    matches: pd.DataFrame,
    innings: pd.DataFrame,
    split_lock: dict[str, Any],
) -> dict[str, Any]:
    """Summarize first-innings terminal-score structure using pre-final rows only."""
    required_matches = {"match_id", "date", "format"}
    required_innings = {
        "match_id",
        "innings_no",
        "final_runs",
        "final_wickets",
        "legal_balls",
        "declared",
        "forfeited",
    }
    missing_matches = sorted(required_matches - set(matches.columns))
    missing_innings = sorted(required_innings - set(innings.columns))
    if missing_matches:
        raise ValueError(f"matches missing columns: {missing_matches}")
    if missing_innings:
        raise ValueError(f"innings missing columns: {missing_innings}")

    work_matches = matches.copy()
    work_matches["date"] = pd.to_datetime(work_matches["date"], errors="raise")
    if set(work_matches["format"].astype(str).unique()) != {"Test"}:
        raise ValueError("target profile expects Test matches only")

    final_start = pd.Timestamp(split_lock["splits"]["final_holdout"]["date_start"])
    prefinal_matches = work_matches[work_matches["date"] < final_start].copy()
    final_ids = set(
        work_matches.loc[work_matches["date"] >= final_start, "match_id"].astype(str)
    )
    if len(prefinal_matches) != sum(
        int(split_lock["splits"][name]["matches"])
        for name in ("train", "tuning", "calibration")
    ):
        raise ValueError("pre-final match count does not match locked split counts")

    prefinal_ids = set(prefinal_matches["match_id"].astype(str))
    observed_ids = set(innings["match_id"].astype(str))
    if observed_ids & final_ids:
        raise ValueError("final-holdout innings were supplied to target profiling")
    if not observed_ids.issubset(prefinal_ids):
        raise ValueError("innings include rows outside the locked pre-final matches")

    first = innings.loc[pd.to_numeric(innings["innings_no"]) == 1].copy()
    if first["match_id"].duplicated().any():
        raise ValueError("more than one first innings found for a match")
    if set(first["match_id"].astype(str)) != prefinal_ids:
        missing = len(prefinal_ids - set(first["match_id"].astype(str)))
        raise ValueError(f"missing first innings for {missing} pre-final matches")

    date_map = prefinal_matches.set_index("match_id")["date"].to_dict()
    first["date"] = first["match_id"].map(date_map)
    first["partition"] = first["date"].map(
        lambda value: _partition_name(pd.Timestamp(value), split_lock)
    )
    first["declared"] = first["declared"].fillna(False).astype(bool)
    first["forfeited"] = first["forfeited"].fillna(False).astype(bool)
    first["final_wickets"] = pd.to_numeric(first["final_wickets"], errors="raise")
    first["legal_balls"] = pd.to_numeric(first["legal_balls"], errors="raise")
    first["final_runs"] = pd.to_numeric(first["final_runs"], errors="raise")
    first["termination"] = np.select(
        [first["forfeited"], first["declared"], first["final_wickets"] >= 10],
        ["forfeited", "declared", "all_out"],
        default="other",
    )

    def summarize(group: pd.DataFrame) -> dict[str, Any]:
        size = len(group)
        termination = group["termination"].value_counts().to_dict()
        checkpoints: dict[str, Any] = {}
        for overs in CHECKPOINT_OVERS:
            balls = overs * 6
            reached = int((group["legal_balls"] >= balls).sum())
            active_after = int((group["legal_balls"] > balls).sum())
            checkpoints[str(overs)] = {
                "reached_checkpoint_matches": reached,
                "reached_checkpoint_fraction": float(reached / size) if size else 0.0,
                "active_after_checkpoint_matches": active_after,
                "active_after_checkpoint_fraction": float(active_after / size) if size else 0.0,
            }
        return {
            "matches": int(size),
            "termination_counts": {key: int(termination.get(key, 0)) for key in TERMINATIONS},
            "termination_rates": {
                key: float(termination.get(key, 0) / size) if size else 0.0
                for key in TERMINATIONS
            },
            "final_runs": _quantiles(group["final_runs"]),
            "legal_balls": _quantiles(group["legal_balls"]),
            "checkpoint_availability": checkpoints,
        }

    model_candidate = first[first["termination"].isin(MODEL_TERMINATIONS)].copy()
    partitions = {
        name: summarize(first[first["partition"] == name])
        for name in ("train", "tuning", "calibration")
    }
    candidate_partitions = {
        name: summarize(model_candidate[model_candidate["partition"] == name])
        for name in ("train", "tuning", "calibration")
    }

    return {
        "protocol": "test-prefinal-target-profile-v2",
        "scope": "historical Test first innings; train+tuning+calibration only",
        "source_archive_sha256": split_lock["source"]["archive_sha256"],
        "final_holdout_opened": False,
        "final_holdout_score_labels_inspected": False,
        "model_training_performed": False,
        "target_locked": False,
        "prefinal_matches": int(len(first)),
        "candidate_checkpoint_overs": list(CHECKPOINT_OVERS),
        "overall": summarize(first),
        "partitions": partitions,
        "model_candidate_population": {
            "accepted_termination_modes": list(MODEL_TERMINATIONS),
            "excluded_termination_modes": ["forfeited", "other"],
            "overall": summarize(model_candidate),
            "partitions": candidate_partitions,
            "checkpoint_eligibility_rule": (
                "first innings must have more legal balls than the checkpoint so that "
                "the innings is still active immediately after the checkpoint"
            ),
        },
        "governance": {
            "final_holdout_may_be_used_for_target_selection": False,
            "generic_accuracy_claim_allowed": False,
        },
    }


def main() -> None:
    parser = ArgumentParser()
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--split-lock", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    split_lock = json.loads(args.split_lock.read_text(encoding="utf-8"))
    matches = pd.read_parquet(args.data_dir / "matches.parquet")
    final_start = pd.Timestamp(split_lock["splits"]["final_holdout"]["date_start"])
    allowed_ids = (
        matches.loc[
            pd.to_datetime(matches["date"], errors="raise") < final_start,
            "match_id",
        ]
        .astype(str)
        .tolist()
    )
    innings = pd.read_parquet(
        args.data_dir / "innings.parquet",
        filters=[("match_id", "in", allowed_ids)],
    )

    profile = build_target_profile(matches, innings, split_lock)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(profile, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    print(json.dumps(profile, indent=2, sort_keys=True))
    print(f"profile={args.output}")


if __name__ == "__main__":
    main()
