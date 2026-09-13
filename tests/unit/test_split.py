import pandas as pd

from cricket_predictor.modeling.split import chronological_split, split_tuning_calibration


def _sample_frame(days: int = 12) -> pd.DataFrame:
    rows = []
    for day in range(1, days + 1):
        for ball in (1, 2):
            rows.append(
                {
                    "match_id": f"m{day}",
                    "date": f"2026-01-{day:02d}",
                    "legal_balls": ball,
                    "final_score": 150 + day,
                }
            )
    return pd.DataFrame(rows)


def test_chronological_split_keeps_matches_disjoint() -> None:
    frame = _sample_frame()
    split = chronological_split(frame, train_fraction=0.5, validation_fraction=0.25)

    train_ids = set(split.train["match_id"])
    validation_ids = set(split.validation["match_id"])
    test_ids = set(split.test["match_id"])

    assert train_ids
    assert validation_ids
    assert test_ids
    assert train_ids.isdisjoint(validation_ids)
    assert train_ids.isdisjoint(test_ids)
    assert validation_ids.isdisjoint(test_ids)
    assert split.train["date"].max() < split.validation["date"].min()
    assert split.validation["date"].max() < split.test["date"].min()


def test_tuning_and_calibration_are_chronological_and_disjoint() -> None:
    frame = _sample_frame(16)
    split = chronological_split(frame, train_fraction=0.5, validation_fraction=0.375)
    selection = split_tuning_calibration(split.validation, tuning_fraction=0.5)

    tuning_ids = set(selection.tuning["match_id"])
    calibration_ids = set(selection.calibration["match_id"])

    assert tuning_ids
    assert calibration_ids
    assert tuning_ids.isdisjoint(calibration_ids)
    assert selection.tuning["date"].max() < selection.calibration["date"].min()
