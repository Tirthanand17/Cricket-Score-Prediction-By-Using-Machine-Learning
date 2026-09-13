from __future__ import annotations

from pathlib import Path

import joblib
import pytest

from cricket_predictor.features.player_context_io import (
    load_t20_player_context_store,
    save_t20_player_context_store,
)
from cricket_predictor.features.player_history import (
    BatterAggregate,
    BowlerAggregate,
    T20PlayerContextStore,
)


def _store() -> T20PlayerContextStore:
    return T20PlayerContextStore(
        before_date="2026-09-13",
        batting={
            "bat-1": BatterAggregate(runs=100.0, balls=80, boundaries=12),
        },
        bowling={
            "bowl-1": BowlerAggregate(
                runs_conceded=120.0,
                balls=90,
                dots=35,
                wickets=6,
            )
        },
    )


def test_player_context_artifact_round_trip(tmp_path: Path) -> None:
    path = tmp_path / "player-context.joblib"
    expected = _store()

    save_t20_player_context_store(expected, path)
    loaded = load_t20_player_context_store(path)

    assert loaded == expected


def test_player_context_loader_rejects_wrong_artifact_type(tmp_path: Path) -> None:
    path = tmp_path / "wrong.joblib"
    joblib.dump({"before_date": "2026-09-13"}, path)

    with pytest.raises(TypeError, match="T20PlayerContextStore"):
        load_t20_player_context_store(path)
