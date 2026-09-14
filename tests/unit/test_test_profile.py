import pandas as pd

from scripts.profile_test_dataset import build_profile


def _matches() -> pd.DataFrame:
    rows = []
    dates = [
        "2020-01-01",
        "2020-01-01",
        "2020-02-01",
        "2020-03-01",
        "2020-04-01",
        "2020-05-01",
        "2020-06-01",
        "2020-07-01",
        "2020-08-01",
        "2020-09-01",
        "2020-10-01",
        "2020-11-01",
        "2020-12-01",
        "2021-01-01",
        "2021-02-01",
        "2021-03-01",
        "2021-04-01",
        "2021-05-01",
        "2021-06-01",
        "2021-07-01",
    ]
    for index, date in enumerate(dates):
        start = pd.Timestamp(date)
        rows.append(
            {
                "match_id": f"m{index:02d}",
                "date": start,
                "date_end": start + pd.Timedelta(days=4),
                "match_days_recorded": 5,
                "format": "Test",
                "scheduled_overs": None,
                "scheduled_balls": None,
                "balls_per_over": 6,
                "gender": "male" if index % 2 == 0 else "female",
                "team_type": "international",
                "winner": "secret-winner",
                "result_type": "secret-result",
            }
        )
    return pd.DataFrame(rows)


def test_test_profile_is_label_blind_and_same_date_grouped() -> None:
    frame = _matches()
    profile = build_profile(frame)

    assert profile["format"] == "Test"
    assert profile["matches"] == 20
    assert profile["missing_scheduled_overs"] == 20
    assert profile["missing_scheduled_balls"] == 20
    assert profile["research_constraints"]["score_target_locked"] is False
    assert profile["research_constraints"]["model_training_allowed_before_target_lock"] is False

    split_counts = [
        profile["proposed_splits"][name]["matches"]
        for name in ("train", "tuning", "calibration", "final_holdout")
    ]
    assert sum(split_counts) == 20

    train_end = profile["proposed_splits"]["train"]["date_end"]
    tuning_start = profile["proposed_splits"]["tuning"]["date_start"]
    assert train_end < tuning_start


def test_test_profile_does_not_depend_on_result_labels() -> None:
    first = _matches()
    second = first.copy()
    second["winner"] = "changed-winner"
    second["result_type"] = "changed-result"

    assert build_profile(first) == build_profile(second)
