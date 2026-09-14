from __future__ import annotations

import numpy as np
import pytest

from cricket_predictor.domain.schemas import T20PredictionRequest
from cricket_predictor.features.context_store import T20HistoricalContextStore
from cricket_predictor.features.player_history import (
    PLAYER_NUMERIC_FEATURES,
    BatterAggregate,
    BowlerAggregate,
    T20PlayerContextStore,
)
from cricket_predictor.features.t20 import (
    T20_NUMERIC_FEATURES,
    T20_PLAYER_LIVE_FEATURES,
    T20_STATE_FEATURES,
)
from cricket_predictor.modeling.t20 import T20ModelBundle
from cricket_predictor.service.predictor import (
    PredictionInputError,
    build_live_t20_feature_frame,
)


def _historical_context() -> T20HistoricalContextStore:
    return T20HistoricalContextStore(
        as_of_date="2026-09-12",
        global_score=160.0,
        prior_strength=8.0,
        batting={},
        bowling={},
        venues={},
    )


def _player_context() -> T20PlayerContextStore:
    return T20PlayerContextStore(
        before_date="2026-09-13",
        batting={
            "bat-1": BatterAggregate(runs=240.0, balls=160, boundaries=35),
            "bat-2": BatterAggregate(runs=120.0, balls=100, boundaries=15),
        },
        bowling={
            "bowl-1": BowlerAggregate(
                runs_conceded=210.0,
                balls=180,
                dots=72,
                wickets=10,
            )
        },
    )


def _request(
    *,
    with_player_ids: bool = True,
    match_date: str | None = "2026-09-13",
) -> T20PredictionRequest:
    kwargs = {}
    if with_player_ids:
        kwargs = {
            "batter_id": "bat-1",
            "non_striker_id": "bat-2",
            "bowler_id": "bowl-1",
        }
    return T20PredictionRequest(
        runs=82,
        wickets=2,
        legal_balls=60,
        batting_team="Team A",
        bowling_team="Team B",
        venue="Ground A",
        runs_last_6=9,
        runs_last_12=18,
        runs_last_18=26,
        wickets_last_12=1,
        dot_rate_last_12=0.33,
        boundary_rate_last_12=0.25,
        match_date=match_date,
        **kwargs,
    )


def _bundle(
    *,
    features: list[str],
    include_player_context: bool = True,
    include_historical_context: bool = True,
) -> T20ModelBundle:
    return T20ModelBundle(
        version="test-bundle",
        features=features,
        point_models={},
        ensemble_weights={},
        quantile_models={},
        context_store=_historical_context() if include_historical_context else None,
        player_context_store=_player_context() if include_player_context else None,
    )


def test_player_aware_serving_frame_matches_frozen_feature_contract() -> None:
    features = list(T20_PLAYER_LIVE_FEATURES)
    bundle = _bundle(features=features, include_historical_context=False)
    request = _request()

    frame = build_live_t20_feature_frame(request, bundle)
    expected_player = bundle.player_context_store.features(
        batter_id=request.batter_id,
        non_striker_id=request.non_striker_id,
        bowler_id=request.bowler_id,
    )

    assert frame.columns.tolist() == features
    assert frame.shape == (1, len(features))
    for feature, expected in expected_player.items():
        assert np.isclose(frame.iloc[0][feature], expected)
    assert np.isclose(frame.iloc[0]["recent_run_rate_6"], 9.0)
    assert np.isclose(frame.iloc[0]["momentum_6_vs_current"], 0.8)


def test_player_aware_model_rejects_missing_request_identities() -> None:
    bundle = _bundle(
        features=list(T20_PLAYER_LIVE_FEATURES),
        include_historical_context=False,
    )

    with pytest.raises(PredictionInputError, match="batter_id, non_striker_id, bowler_id"):
        build_live_t20_feature_frame(_request(with_player_ids=False), bundle)


def test_player_aware_model_rejects_missing_match_date() -> None:
    bundle = _bundle(
        features=list(T20_PLAYER_LIVE_FEATURES),
        include_historical_context=False,
    )

    with pytest.raises(PredictionInputError, match="match_date"):
        build_live_t20_feature_frame(_request(match_date=None), bundle)


def test_player_aware_model_rejects_stale_or_future_context_date() -> None:
    bundle = _bundle(
        features=list(T20_PLAYER_LIVE_FEATURES),
        include_historical_context=False,
    )

    with pytest.raises(PredictionInputError, match="player context date mismatch"):
        build_live_t20_feature_frame(_request(match_date="2026-09-14"), bundle)


def test_player_aware_model_fails_closed_without_player_context_store() -> None:
    bundle = _bundle(
        features=list(T20_PLAYER_LIVE_FEATURES),
        include_player_context=False,
        include_historical_context=False,
    )

    with pytest.raises(RuntimeError, match="no deployable player context store"):
        build_live_t20_feature_frame(_request(), bundle)


def test_state_only_model_does_not_require_any_context_store() -> None:
    features = list(T20_STATE_FEATURES)
    bundle = _bundle(
        features=features,
        include_player_context=False,
        include_historical_context=False,
    )

    frame = build_live_t20_feature_frame(
        _request(with_player_ids=False, match_date=None),
        bundle,
    )

    assert frame.columns.tolist() == features
    assert not set(PLAYER_NUMERIC_FEATURES).intersection(frame.columns)


def test_historical_feature_model_fails_closed_without_historical_context() -> None:
    bundle = _bundle(
        features=list(T20_NUMERIC_FEATURES),
        include_player_context=False,
        include_historical_context=False,
    )

    with pytest.raises(RuntimeError, match="no historical context store"):
        build_live_t20_feature_frame(
            _request(with_player_ids=False, match_date=None),
            bundle,
        )
