from __future__ import annotations

from backend.app import live_evaluation
from cricket_predictor.domain.formats import CricketFormat
from cricket_predictor.live_evaluation.live_state import (
    NormalizedLiveDelivery,
    NormalizedLiveInningsSnapshot,
)


class _FakeProvider:
    def get_fixture(self, fixture_id: str) -> dict[str, object]:
        assert fixture_id == "fixture-break"
        return {"status": "Innings Break", "starting_at": "2026-09-19T18:00:00Z"}

    def normalized_snapshot(self, fixture: dict[str, object]) -> NormalizedLiveInningsSnapshot:
        assert fixture["status"] == "Innings Break"
        deliveries = [
            NormalizedLiveDelivery(
                sequence=index,
                runs_total=1,
                runs_batter=1,
                is_legal=True,
                wickets=1 if index <= 10 else 0,
            )
            for index in range(1, 114)
        ]
        deliveries[0].runs_total = 12
        return NormalizedLiveInningsSnapshot(
            provider="sportmonks",
            provider_fixture_id="fixture-break",
            format=CricketFormat.T20,
            match_date="2026-09-19",
            innings_no=1,
            batting_team="Sri Lanka",
            bowling_team="England",
            venue="Old Trafford",
            scheduled_overs=20,
            deliveries=deliveries,
            batter_name="Tailender",
            bowler_name="Bowler",
        )


def test_innings_break_returns_completed_state_without_prediction_call(monkeypatch) -> None:
    provider = _FakeProvider()
    monkeypatch.setattr(live_evaluation, "_provider_or_503", lambda: provider)

    def fail_if_called(snapshot):
        raise AssertionError("completed innings must not be converted into a prediction request")

    monkeypatch.setattr(live_evaluation, "build_unified_prediction_request", fail_if_called)

    payload = live_evaluation.live_match_prediction("fixture-break")

    assert payload["innings_no"] == 1
    assert payload["score"]["runs"] == 124
    assert payload["score"]["wickets"] == 10
    assert payload["prediction_status"] == "innings_complete_waiting_for_next"
    assert payload["prediction"] is None
    assert "Waiting for innings 2" in payload["detail"]


def test_limited_overs_completion_detects_full_quota() -> None:
    snapshot = NormalizedLiveInningsSnapshot(
        provider="sportmonks",
        provider_fixture_id="fixture-quota",
        format=CricketFormat.T20,
        match_date="2026-09-19",
        innings_no=1,
        batting_team="A",
        bowling_team="B",
        scheduled_overs=20,
        deliveries=[
            NormalizedLiveDelivery(
                sequence=index,
                runs_total=1,
                runs_batter=1,
                is_legal=True,
            )
            for index in range(1, 121)
        ],
    )

    assert live_evaluation._limited_overs_innings_complete(
        snapshot,
        wickets=3,
        legal_balls=120,
        fixture_status="1st Innings",
    )
