from __future__ import annotations

import numpy as np
import pytest
from pydantic import ValidationError

from cricket_predictor.domain.schemas import TestPredictionRequest
from cricket_predictor.features.test_context_store import TestServingContextStore
from cricket_predictor.features.test_first_innings import TEST_NUMERIC_FEATURES
from cricket_predictor.modeling.test_serving import (
    TestModelBundle,
    validate_test_serving_bundle,
    validated_test_checkpoint_label,
)
from cricket_predictor.service.predictor import PredictionInputError
from cricket_predictor.service.test_predictor import (
    build_live_test_feature_frame,
    predict_live_test,
)


class _RemainingRunsModel:
    def __init__(self, value: float = 100.0) -> None:
        self.value = value

    def predict(self, frame) -> np.ndarray:
        return np.full(len(frame), self.value, dtype=float)


def _corrections() -> dict[str, dict[str, float]]:
    return {
        "after_20_overs": {"50": 50.0, "80": 100.0, "90": 150.0},
        "after_40_overs": {"50": 40.0, "80": 80.0, "90": 120.0},
        "after_60_overs": {"50": 30.0, "80": 60.0, "90": 90.0},
        "after_80_overs": {"50": 25.0, "80": 50.0, "90": 75.0},
        "after_100_overs": {"50": 20.0, "80": 40.0, "90": 60.0},
    }


def _bundle() -> TestModelBundle:
    return TestModelBundle(
        version="test-serving-test",
        features=list(TEST_NUMERIC_FEATURES),
        point_model=_RemainingRunsModel(),
        checkpoint_corrections=_corrections(),
        source_archive_sha256="b" * 64,
    )


def _context(before_date: str = "2026-09-14") -> TestServingContextStore:
    return TestServingContextStore(
        before_date=before_date,
        global_score=300.0,
        prior_strength=8.0,
        batting={},
        bowling={},
        venues={},
    )


def _request(*, legal_balls: int = 120) -> TestPredictionRequest:
    return TestPredictionRequest(
        runs=150,
        wickets=3,
        legal_balls=legal_balls,
        batting_team="Team A",
        bowling_team="Team B",
        venue="Ground A",
        runs_last_12=12,
        runs_last_30=30,
        runs_last_60=60,
        wickets_last_30=1,
        wickets_last_60=2,
        dot_rate_last_30=0.40,
        boundary_rate_last_30=0.20,
        match_date="2026-09-14",
    )


def test_bundle_rejects_feature_contract_changes() -> None:
    bundle = _bundle()
    bundle.features = bundle.features[:-1]

    with pytest.raises(ValueError, match="feature contract"):
        validate_test_serving_bundle(bundle)


def test_live_frame_matches_frozen_20_feature_order() -> None:
    frame = build_live_test_feature_frame(_request(), _bundle(), _context())

    assert frame.columns.tolist() == list(TEST_NUMERIC_FEATURES)
    assert frame.shape == (1, 20)
    assert frame.iloc[0]["checkpoint_code"] == pytest.approx(0.0)
    assert frame.iloc[0]["global_prior_score"] == pytest.approx(300.0)


def test_live_prediction_returns_frozen_checkpoint_intervals() -> None:
    prediction = predict_live_test(_request(), _bundle(), _context())

    assert prediction.point_prediction == pytest.approx(250.0)
    assert prediction.checkpoint == "after_20_overs"
    assert prediction.interval_50.lower == pytest.approx(200.0)
    assert prediction.interval_50.upper == pytest.approx(300.0)
    assert prediction.interval_90.lower == pytest.approx(150.0)
    assert prediction.interval_90.upper == pytest.approx(400.0)


def test_non_checkpoint_request_is_rejected_before_inference() -> None:
    with pytest.raises(ValidationError, match="only validated"):
        _request(legal_balls=126)


def test_context_date_mismatch_is_rejected() -> None:
    with pytest.raises(PredictionInputError, match="context date mismatch"):
        build_live_test_feature_frame(
            _request(),
            _bundle(),
            _context(before_date="2026-09-13"),
        )


def test_checkpoint_mapping_is_exact() -> None:
    assert validated_test_checkpoint_label(120) == "after_20_overs"
    assert validated_test_checkpoint_label(600) == "after_100_overs"
    assert validated_test_checkpoint_label(126) is None
