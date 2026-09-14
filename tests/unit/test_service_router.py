# ruff: noqa: I001

from pathlib import Path

import pytest
from pydantic import ValidationError

from cricket_predictor.domain.schemas import (
    ODIPredictionRequest,
    T20PredictionRequest,
    TestPredictionRequest,
)
from cricket_predictor.service.production_registry import load_production_registry
from cricket_predictor.service.router import (
    ModelNotPromotedError,
    PredictionRoutingError,
    parse_live_prediction_request,
    resolve_production_model,
)


REGISTRY_PATH = Path("config/production_model_registry.json")


def test_router_requires_explicit_format() -> None:
    with pytest.raises(PredictionRoutingError, match="must include format"):
        parse_live_prediction_request({"runs": 10})


def test_router_parses_t20_live_state_between_evaluation_checkpoints() -> None:
    request = parse_live_prediction_request(
        {
            "format": "T20",
            "runs": 74,
            "wickets": 2,
            "legal_balls": 48,
            "batting_team": "India",
            "bowling_team": "Australia",
            "runs_last_6": 7,
            "runs_last_12": 15,
            "runs_last_18": 23,
            "wickets_last_12": 1,
            "dot_rate_last_12": 0.42,
            "boundary_rate_last_12": 0.17,
        }
    )
    assert isinstance(request, T20PredictionRequest)
    assert request.legal_balls == 48


def test_router_parses_odi_live_state_between_evaluation_checkpoints() -> None:
    request = parse_live_prediction_request(
        {
            "format": "ODI",
            "runs": 144,
            "wickets": 3,
            "legal_balls": 150,
            "batting_team": "India",
            "bowling_team": "Australia",
            "runs_last_12": 10,
            "runs_last_30": 25,
            "runs_last_60": 48,
            "wickets_last_30": 1,
            "dot_rate_last_30": 0.43,
            "boundary_rate_last_30": 0.10,
            "match_date": "2026-09-14",
            "batter_id": "batter-1",
            "non_striker_id": "batter-2",
            "bowler_id": "bowler-1",
        }
    )
    assert isinstance(request, ODIPredictionRequest)
    assert request.legal_balls == 150


def test_router_keeps_test_checkpoint_only() -> None:
    valid = parse_live_prediction_request(
        {
            "format": "TEST",
            "runs": 115,
            "wickets": 2,
            "legal_balls": 120,
            "batting_team": "India",
            "bowling_team": "Australia",
            "runs_last_12": 8,
            "runs_last_30": 21,
            "runs_last_60": 46,
            "wickets_last_30": 1,
            "wickets_last_60": 2,
            "dot_rate_last_30": 0.47,
            "boundary_rate_last_30": 0.10,
            "match_date": "2026-09-14",
        }
    )
    assert isinstance(valid, TestPredictionRequest)

    invalid = dict(valid.model_dump(mode="json"))
    invalid["legal_balls"] = 180
    with pytest.raises(ValidationError):
        parse_live_prediction_request(invalid)


def test_router_refuses_unpromoted_models() -> None:
    registry = load_production_registry(REGISTRY_PATH)
    request = parse_live_prediction_request(
        {
            "format": "T20",
            "runs": 74,
            "wickets": 2,
            "legal_balls": 48,
            "batting_team": "India",
            "bowling_team": "Australia",
            "runs_last_6": 7,
            "runs_last_12": 15,
            "runs_last_18": 23,
            "wickets_last_12": 1,
            "dot_rate_last_12": 0.42,
            "boundary_rate_last_12": 0.17,
        }
    )
    with pytest.raises(ModelNotPromotedError, match="not promoted"):
        resolve_production_model(request, registry)
