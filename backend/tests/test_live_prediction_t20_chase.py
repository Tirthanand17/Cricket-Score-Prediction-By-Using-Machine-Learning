from __future__ import annotations

from dataclasses import dataclass

from backend.app import live_evaluation
from cricket_predictor.domain.formats import CricketFormat
from cricket_predictor.live_evaluation.live_state import (
    NormalizedLiveDelivery,
    NormalizedLiveInningsSnapshot,
)


@dataclass
class _FakePrediction:
    point_prediction: float = 154.0

    def model_dump(self, *, mode: str) -> dict[str, object]:
        assert mode == "json"
        return {
            "format": "T20",
            "point_prediction": self.point_prediction,
            "median": 153.0,
            "interval_50": {"lower": 145.0, "upper": 161.0},
            "interval_80": {"lower": 138.0, "upper": 168.0},
            "interval_90": {"lower": 132.0, "upper": 175.0},
            "model_version": "t20-chase-test",
            "context_as_of": "request-only-chase-v1",
        }


class _FakeProvider:
    def __init__(self, snapshot: NormalizedLiveInningsSnapshot) -> None:
        self.snapshot = snapshot

    def get_fixture(self, fixture_id: str) -> dict[str, object]:
        assert fixture_id == "fixture-2"
        return {"status": "2nd Innings", "starting_at": "2026-09-16T12:00:00Z"}

    def normalized_snapshot(self, fixture: dict[str, object]) -> NormalizedLiveInningsSnapshot:
        assert fixture["status"] == "2nd Innings"
        return self.snapshot


def _snapshot(*, revised_target: bool = False) -> NormalizedLiveInningsSnapshot:
    return NormalizedLiveInningsSnapshot(
        provider="sportmonks",
        provider_fixture_id="fixture-2",
        format=CricketFormat.T20,
        match_date="2026-09-16",
        innings_no=2,
        batting_team="Beta",
        bowling_team="Alpha",
        venue="Central Ground",
        scheduled_overs=20,
        target_runs=None if revised_target else 161,
        revised_target=revised_target,
        deliveries=[
            NormalizedLiveDelivery(
                sequence=index,
                runs_total=1 if index < 6 else 4,
                runs_batter=1 if index < 6 else 4,
                is_legal=True,
            )
            for index in range(1, 7)
        ],
    )


def test_live_route_dispatches_t20_second_innings_to_chase_model(monkeypatch) -> None:
    snapshot = _snapshot()
    provider = _FakeProvider(snapshot)
    captured: dict[str, object] = {}

    monkeypatch.setattr(live_evaluation, "_provider_or_503", lambda: provider)
    monkeypatch.setattr(live_evaluation, "configured_t20_chase_model", lambda: object())

    def fake_predict(request, bundle):
        captured["request"] = request
        captured["bundle"] = bundle
        return _FakePrediction()

    monkeypatch.setattr(live_evaluation, "predict_live_t20_chase", fake_predict)

    payload = live_evaluation.live_match_prediction("fixture-2")

    assert payload["innings_no"] == 2
    assert payload["target_runs"] == 161
    assert payload["runs_required"] == 152
    assert payload["prediction_status"] == "ready"
    assert payload["prediction"]["model_version"] == "t20-chase-test"
    request = captured["request"]
    assert request.target_runs == 161
    assert request.legal_balls == 6
    assert request.runs == 9


def test_live_route_rejects_revised_t20_target_without_model_call(monkeypatch) -> None:
    provider = _FakeProvider(_snapshot(revised_target=True))
    monkeypatch.setattr(live_evaluation, "_provider_or_503", lambda: provider)

    def fail_if_called():
        raise AssertionError("revised-target chase must not load the frozen model")

    monkeypatch.setattr(live_evaluation, "configured_t20_chase_model", fail_if_called)

    payload = live_evaluation.live_match_prediction("fixture-2")

    assert payload["prediction_status"] == "revised_target_not_supported"
    assert payload["prediction"] is None
