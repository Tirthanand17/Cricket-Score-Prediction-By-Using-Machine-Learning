import pandas as pd

from cricket_predictor.modeling.split import chronological_split


def test_chronological_split_keeps_matches_disjoint() -> None:
    rows = []
    for day in range(1, 9):
        for ball in (1, 2):
            rows.append(
                {
                    "match_id": f"m{day}",
                    "date": f"2026-01-{day:02d}",
                    "legal_balls": ball,
                    "final_score": 150 + day,
                }
            )
    frame = pd.DataFrame(rows)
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
