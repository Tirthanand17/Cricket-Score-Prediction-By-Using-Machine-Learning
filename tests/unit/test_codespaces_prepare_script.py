from pathlib import Path


def test_codespaces_prepare_does_not_precreate_dataset_output() -> None:
    script = Path("scripts/prepare_live_dashboard_codespaces.sh").read_text(encoding="utf-8")

    assert 'rm -rf "$processed"' in script
    assert 'mkdir -p "$processed"' not in script


def test_codespaces_reuse_requires_complete_normalized_dataset() -> None:
    script = Path("scripts/prepare_live_dashboard_codespaces.sh").read_text(encoding="utf-8")

    for filename in (
        "matches.parquet",
        "innings.parquet",
        "deliveries.parquet",
        "dataset_manifest.json",
    ):
        assert f'-f "$processed/{filename}"' in script
