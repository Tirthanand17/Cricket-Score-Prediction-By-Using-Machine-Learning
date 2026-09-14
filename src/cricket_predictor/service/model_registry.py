"""Format-aware production readiness registry.

Research validation and deployable serving are deliberately separate states. A
format is only serving-ready when the runtime artifact contract for that format
has been implemented and its required artifact is configured.
"""

from __future__ import annotations

import os
from dataclasses import asdict, dataclass
from pathlib import Path

from cricket_predictor.domain.formats import CricketFormat


@dataclass(frozen=True, slots=True)
class ModelFormatStatus:
    format: CricketFormat
    research_status: str
    serving_status: str
    serving_ready: bool
    artifact_env: str | None
    artifact_configured: bool
    notes: str

    def as_dict(self) -> dict[str, str | bool | None]:
        payload = asdict(self)
        payload["format"] = self.format.value
        return payload


def _artifact_configured(env_name: str | None) -> bool:
    if env_name is None:
        return False
    value = os.getenv(env_name)
    if not value:
        return False
    return Path(value).is_file()


def production_model_registry() -> dict[CricketFormat, ModelFormatStatus]:
    """Return the current format integration state without loading model bytes."""
    t20_configured = _artifact_configured("T20_MODEL_PATH")
    return {
        CricketFormat.T20: ModelFormatStatus(
            format=CricketFormat.T20,
            research_status="validated",
            serving_status="ready" if t20_configured else "artifact_not_configured",
            serving_ready=t20_configured,
            artifact_env="T20_MODEL_PATH",
            artifact_configured=t20_configured,
            notes="Existing production bundle contract and live API are implemented.",
        ),
        CricketFormat.ODI: ModelFormatStatus(
            format=CricketFormat.ODI,
            research_status="validated",
            serving_status="integration_pending",
            serving_ready=False,
            artifact_env="ODI_MODEL_PATH",
            artifact_configured=_artifact_configured("ODI_MODEL_PATH"),
            notes=(
                "Historical model is validated, but no deployable ODI bundle and "
                "live feature-serving contract has been frozen yet."
            ),
        ),
        CricketFormat.TEST: ModelFormatStatus(
            format=CricketFormat.TEST,
            research_status="validated_final_holdout_spent",
            serving_status="integration_pending",
            serving_ready=False,
            artifact_env="TEST_MODEL_PATH",
            artifact_configured=_artifact_configured("TEST_MODEL_PATH"),
            notes=(
                "Historical Test model is validated; the final holdout is spent. "
                "A deployable checkpoint-serving bundle must be frozen separately."
            ),
        ),
    }
