"""The aliased model versions with their holdout metrics and gate verdict, for GET /model and the dashboard."""

from typing import Final

from campaign_response.registry.ports import CHALLENGER, CHAMPION, PREVIOUS, ModelRegistry, VersionDetails
from campaign_response.serving.schemas import AliasedVersion, HoldoutMetrics

ALIASES: Final = (CHAMPION, CHALLENGER, PREVIOUS)
# Prefix of the holdout metrics in a training run (holdout_pr_auc, ...).
HOLDOUT_PREFIX: Final = "holdout_"


def aliased_versions(registry: ModelRegistry) -> list[AliasedVersion]:
    """Champion, challenger and previous, in that order, for the aliases that are set; registry errors propagate."""
    return [
        _aliased_version(alias, registry.version_details(current.version))
        for alias in ALIASES
        if (current := registry.get_by_alias(alias)) is not None
    ]


def _aliased_version(alias: str, details: VersionDetails) -> AliasedVersion:
    metrics = {key.removeprefix(HOLDOUT_PREFIX): value for key, value in details.run_metrics.items()
               if key.startswith(HOLDOUT_PREFIX)}
    fields = HoldoutMetrics.model_fields
    holdout = HoldoutMetrics(**{name: metrics[name] for name in fields}) if set(fields) <= set(metrics) else None
    promoted = details.version_tags.get("promoted")
    return AliasedVersion(
        alias=alias,
        version=details.version.version,
        run_id=details.version.run_id,
        best_candidate=details.run_tags.get("best_candidate"),
        threshold=metrics.get("threshold"),
        holdout_metrics=holdout,
        promoted=None if promoted is None else promoted == "true",
        gate_reason=details.version_tags.get("gate_reason"),
    )
