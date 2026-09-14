"""Persistence helpers for deployable T20 player context snapshots."""

from __future__ import annotations

from pathlib import Path

import joblib

from cricket_predictor.features.player_history import T20PlayerContextStore


def save_t20_player_context_store(
    store: T20PlayerContextStore,
    path: Path,
) -> None:
    """Persist one date-scoped player context snapshot."""
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(store, path)


def load_t20_player_context_store(path: Path) -> T20PlayerContextStore:
    """Load a player context snapshot and fail closed on the wrong artifact type."""
    store = joblib.load(path)
    if not isinstance(store, T20PlayerContextStore):
        raise TypeError("player context artifact is not a T20PlayerContextStore")
    return store
