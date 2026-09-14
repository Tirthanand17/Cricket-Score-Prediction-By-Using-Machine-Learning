from __future__ import annotations

import pandas as pd
import pytest

from cricket_predictor.features.player_walk_forward import T20PlayerWalkForwardContext


def _matches(include_future: bool = True) -> pd.DataFrame:
    rows = [
        {"match_id": "m1", "date": "2024-01-01", "format": "T20"},
        {"match_id": "m2a", "date": "2024-01-02", "format": "T20"},
        {"match_id": "m2b", "date": "2024-01-02", "format": "T20"},
        {"match_id": "m3", "date": "2024-01-03", "format": "T20"},
    ]
    if include_future:
        rows.append({"match_id": "m4", "date": "2024-01-04", "format": "T20"})
    return pd.DataFrame(rows)


def _delivery(
    *,
    match_id: str,
    runs_batter: int,
    runs_total: int,
    dismissal_kinds: str = "",
) -> dict[str, object]:
    return {
        "match_id": match_id,
        "batter_id": "p1",
        "bowler_id": "b1",
        "is_legal": True,
        "runs_batter": runs_batter,
        "runs_total": runs_total,
        "byes": 0,
        "legbyes": 0,
        "dismissal_kinds": dismissal_kinds,
    }


def _deliveries(include_future: bool = True) -> pd.DataFrame:
    rows = [
        _delivery(match_id="m1", runs_batter=4, runs_total=4),
        _delivery(match_id="m1", runs_batter=0, runs_total=0, dismissal_kinds="bowled"),
        _delivery(match_id="m2a", runs_batter=6, runs_total=6),
        _delivery(match_id="m2b", runs_batter=6, runs_total=6, dismissal_kinds="run out"),
        _delivery(match_id="m3", runs_batter=2, runs_total=2),
    ]
    if include_future:
        rows.append(_delivery(match_id="m4", runs_batter=100, runs_total=100))
    return pd.DataFrame(rows)


def test_context_for_date_excludes_same_day_and_future_history() -> None:
    cursor = T20PlayerWalkForwardContext.from_frames(
        matches=_matches(),
        deliveries=_deliveries(),
    )

    jan2 = cursor.context_for("2024-01-02")

    assert jan2.before_date == "2024-01-02"
    assert jan2.batting["p1"].runs == 4.0
    assert jan2.batting["p1"].balls == 2
    assert jan2.batting["p1"].boundaries == 1
    assert jan2.bowling["b1"].runs_conceded == 4.0
    assert jan2.bowling["b1"].balls == 2
    assert jan2.bowling["b1"].dots == 1
    assert jan2.bowling["b1"].wickets == 1
    assert cursor.latest_applied_date == "2024-01-01"


def test_repeated_same_day_request_never_admits_same_day_matches() -> None:
    cursor = T20PlayerWalkForwardContext.from_frames(
        matches=_matches(),
        deliveries=_deliveries(),
    )

    first = cursor.context_for("2024-01-02")
    second = cursor.context_for("2024-01-02")

    assert first == second
    assert cursor.latest_applied_date == "2024-01-01"


def test_later_date_admits_all_completed_prior_dates() -> None:
    cursor = T20PlayerWalkForwardContext.from_frames(
        matches=_matches(),
        deliveries=_deliveries(),
    )

    cursor.context_for("2024-01-02")
    jan3 = cursor.context_for("2024-01-03")

    assert jan3.batting["p1"].runs == 16.0
    assert jan3.batting["p1"].balls == 4
    assert jan3.batting["p1"].boundaries == 3
    assert jan3.bowling["b1"].runs_conceded == 16.0
    assert jan3.bowling["b1"].balls == 4
    assert jan3.bowling["b1"].dots == 1
    assert jan3.bowling["b1"].wickets == 1
    assert cursor.latest_applied_date == "2024-01-02"


def test_future_archive_rows_cannot_change_earlier_context() -> None:
    with_future = T20PlayerWalkForwardContext.from_frames(
        matches=_matches(include_future=True),
        deliveries=_deliveries(include_future=True),
    )
    without_future = T20PlayerWalkForwardContext.from_frames(
        matches=_matches(include_future=False),
        deliveries=_deliveries(include_future=False),
    )

    assert with_future.context_for("2024-01-03") == without_future.context_for("2024-01-03")


def test_walk_forward_cursor_rejects_backwards_date_requests() -> None:
    cursor = T20PlayerWalkForwardContext.from_frames(
        matches=_matches(),
        deliveries=_deliveries(),
    )

    cursor.context_for("2024-01-03")
    with pytest.raises(ValueError, match="nondecreasing"):
        cursor.context_for("2024-01-02")
