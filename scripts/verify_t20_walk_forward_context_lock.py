"""Verify the frozen T20 player walk-forward context protocol before final test."""

from __future__ import annotations

import json
from argparse import ArgumentParser
from pathlib import Path

from cricket_predictor.features.player_history import (
    BATTER_PRIOR_BOUNDARY_RATE,
    BATTER_PRIOR_STRIKE_RATE,
    BOWLER_PRIOR_DOT_RATE,
    BOWLER_PRIOR_ECONOMY,
    BOWLER_PRIOR_WICKET_RATE,
)

EXPECTED_PROTOCOL_ID = "t20-player-context-walk-forward-v1"
EXPECTED_HISTORY_ELIGIBILITY = "source-match-date-strictly-less-than-prediction-date"
EXPECTED_SAME_DAY_POLICY = "exclude-all-matches-on-prediction-date"
EXPECTED_ADVANCE_POLICY = (
    "apply-completed-dates-only-when-next-prediction-date-is-later"
)
EXPECTED_REQUEST_ORDER = "nondecreasing-prediction-date"


def _load(path: Path) -> dict[str, object]:
    return json.loads(path.read_text(encoding="utf-8"))


def main() -> None:
    parser = ArgumentParser()
    parser.add_argument(
        "--context-lock",
        type=Path,
        default=Path("config/t20_walk_forward_context_lock.json"),
    )
    parser.add_argument(
        "--candidate-lock",
        type=Path,
        default=Path("config/t20_player_live_candidate_lock.json"),
    )
    parser.add_argument(
        "--dataset-lock",
        type=Path,
        default=Path("config/cricsheet_t20_snapshot_lock.json"),
    )
    args = parser.parse_args()

    context = _load(args.context_lock)
    candidate = _load(args.candidate_lock)
    dataset = _load(args.dataset_lock)

    if context.get("protocol_id") != EXPECTED_PROTOCOL_ID:
        raise SystemExit("walk-forward protocol id drifted")
    if context.get("status") != "pre-final-holdout-frozen":
        raise SystemExit("walk-forward protocol must be frozen before final evaluation")

    dataset_sha = dataset.get("sha256")
    if context.get("dataset_sha256") != dataset_sha:
        raise SystemExit("walk-forward protocol dataset SHA does not match dataset lock")
    if candidate.get("dataset_sha256") != dataset_sha:
        raise SystemExit("candidate dataset SHA does not match dataset lock")

    expected_literals = {
        "history_eligibility": EXPECTED_HISTORY_ELIGIBILITY,
        "same_day_policy": EXPECTED_SAME_DAY_POLICY,
        "advance_policy": EXPECTED_ADVANCE_POLICY,
        "request_order": EXPECTED_REQUEST_ORDER,
    }
    for field, expected in expected_literals.items():
        if context.get(field) != expected:
            raise SystemExit(f"walk-forward {field} drifted")

    serving = candidate.get("serving")
    if not isinstance(serving, dict):
        raise SystemExit("candidate serving lock is missing")
    if serving.get("player_context_required") is not True:
        raise SystemExit("frozen candidate must require player context")
    if serving.get("player_context_policy") != (
        "strictly-before-match-date and refreshed for each match date"
    ):
        raise SystemExit("candidate player-context policy drifted")

    defaults = context.get("unknown_player_defaults")
    if not isinstance(defaults, dict):
        raise SystemExit("walk-forward unknown-player defaults are missing")
    expected_defaults = {
        "batter_prior_strike_rate": BATTER_PRIOR_STRIKE_RATE,
        "batter_prior_boundary_rate": BATTER_PRIOR_BOUNDARY_RATE,
        "batter_prior_experience": 0.0,
        "bowler_prior_economy": BOWLER_PRIOR_ECONOMY,
        "bowler_prior_dot_rate": BOWLER_PRIOR_DOT_RATE,
        "bowler_prior_wicket_rate": BOWLER_PRIOR_WICKET_RATE,
        "bowler_prior_experience": 0.0,
    }
    if defaults != expected_defaults:
        raise SystemExit("walk-forward unknown-player defaults drifted from training")

    parity_gate = context.get("parity_gate")
    if not isinstance(parity_gate, dict):
        raise SystemExit("walk-forward parity gate is missing")
    if parity_gate.get("require_exact_player_feature_parity") is not True:
        raise SystemExit("walk-forward parity must be exact")
    if parity_gate.get("final_holdout_predictions_allowed") is not False:
        raise SystemExit("final holdout predictions must remain disabled in parity gate")
    if parity_gate.get("final_holdout_metrics_allowed") is not False:
        raise SystemExit("final holdout metrics must remain disabled in parity gate")

    print(f"context_protocol_verified={context['protocol_id']}")
    print(f"dataset_sha256={dataset_sha}")
    print("same_day_history_excluded=True")
    print("final_holdout_predictions_allowed=False")


if __name__ == "__main__":
    main()
