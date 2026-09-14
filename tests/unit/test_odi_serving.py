from __future__ import annotations

import numpy as np
import pytest

from cricket_predictor.domain.schemas import ODIPredictionRequest
from cricket_predictor.features.odi import ODI_AUGMENTED_NUMERIC_FEATURES
from cricket_predictor.features.odi_context_store import ODIServingContextStore
from cricket_predictor.modeling.odi_serving import (
    ODIModelBundle,
    calibrated_odi_intervals,
    validate_odi_serving_bundle,
)
from cricket_predictor.service.odi_predictor import (
    build_live_odi_feature_frame,
    predict_live_odi,
)
from cricket_predictor.service.predictor import PredictionInputError


class _RemainingRunsModel:
    def __init__(self, value: float) -> None:
        self.value = value

    def predict(self, frame) -> np.ndarray:
        return np.full(len(frame), self.value, dtype=float)


def _corrections() -> dict[str, dict[str, float]]:
    return {
        "after_10_overs": {"50": 10.0, "80": 20.0, "90": 30.0},
        "after_20_overs": {"50": 9.0, "80": 18.0, "90": 27.0},
        "after_30_overs": {"50": 8.0, "80": 16.0, "90": 24.0},
        "after_40_overs": {"50": 7.0, "80": 14.0, "90": 21.0},
        "after_45_overs": {"50": 6.0, "80": 12.0, "90": 18.0},
    }


def _bundle() -> ODIModelBundle:
    return ODIModelBundle(
        version="odi-serving-test",
        features=list(ODI_AUGMENTED_NUMERIC_FEATURES),
        point_model=_RemainingRunsModel(100.0),
        checkpoint_corrections=_corrections(),
        source_archive_sha256="a" * 64,
    )


def _context(before_date: str = "2026-09-14") -> ODIServingContextStore:
    return ODIServingContextStore(
        before_date=before_date,
        global_score=250.0,
        prior_strength=8.0,
        global_batting_rate=0.75,
        global_bowling_rate=0.75,
        batting_prior_strength=30.0,
        bowling_prior_strength=60.0,
        batting_teams={},
        bowling_teams={},
        venues={},
        batting_players={},
        bowling_players={},
    )


def _request(*, legal_balls: int = 60) -> ODIPredictionRequest:
    return ODIPredictionRequest(
        runs=70,
        wickets=2,
        legal_balls=legal_balls,
        batting_team="Team A",
        bowling_team="Team B",
        venue="Ground A",
        runs_last_12=16,
        runs_last_30=35,
        runs_last_60=70,
        wickets_last_30=1,
        dot_rate_last_30=0.40,
        boundary_rate_last_30=0.20,
        match_date="2026-09-14",
        batter_id="b1",
        non_striker_id="b2",
        bowler_id="q1",
    )


def test_odi_bundle_rejects_feature_contract_changes() -> None:
    bundle = _bundle()
    bundle.features = bundle.features[:-1]

    with pytest.raises(ValueError, match="feature contract"):
        validate_odi_serving_bundle(bundle)


def test_live_odi_frame_matches_frozen_31_feature_order() -> None:
    bundle = _bundle()
    frame = build_live_odi_feature_frame(_request(), bundle, _context())

    assert frame.columns.tolist() == list(ODI_AUGMENTED_NUMERIC_FEATURES)
    assert frame.shape == (1, 31)
    assert frame.iloc[0]["global_prior_score"] == pytest.approx(250.0)
    assert frame.iloc[0]["batter_prior_runs_per_nonwide_delivery"] == pytest.approx(0.75)


def test_live_odi_rejects_context_for_different_match_date() -> None:
    with pytest.raises(PredictionInputError, match="context date mismatch"):
        build_live_odi_feature_frame(
            _request(),
            _bundle(),
            _context(before_date="2026-09-13"),
        )


def test_checkpoint_prediction_returns_calibrated_nested_intervals() -> None:
    prediction = predict_live_odi(_request(legal_balls=60), _bundle(), _context())

    assert prediction.point_prediction == pytest.approx(170.0)
    assert prediction.uncertainty_status == "calibrated_checkpoint"
    assert prediction.uncertainty_checkpoint == "after_10_overs"
    assert prediction.interval_50 is not None
    assert prediction.interval_80 is not None
    assert prediction.interval_90 is not None
    assert prediction.interval_50.lower == pytest.approx(160.0)
    assert prediction.interval_90.upper == pytest.approx(200.0)


def test_between_checkpoints_returns_point_only() -> None:
    prediction = predict_live_odi(_request(legal_balls=61), _bundle(), _context())

    assert prediction.point_prediction == pytest.approx(170.0)
    assert prediction.uncertainty_status == "point_only_between_calibrated_checkpoints"
    assert prediction.uncertainty_checkpoint is None
    assert prediction.interval_50 is None
    assert prediction.interval_80 is None
    assert prediction.interval_90 is None


def test_interval_helper_does_not_round_to_nearest_checkpoint() -> None:
    assert calibrated_odi_intervals(
        _bundle(),
        point_prediction=170.0,
        current_runs=70.0,
        legal_balls=59,
    ) is None
