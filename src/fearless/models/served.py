"""Which feature groups the live pick and ban models use.

A group is here only if `fearless-compare` showed a gain that isn't luck (docs/VALIDATION.md). The
win chance uses none of the new groups: none of them clearly predicted winners better.
"""

from __future__ import annotations

from fearless.features.candidates import FEATURES, GROUPS
from fearless.models.picks import ConditionalLogit

SERVED: dict[str, list[str]] = {
    "pick": ["base", "patch", "player", "synergy", "opponent"],
    "ban": ["base", "patch", "player", "synergy", "opponent"],
}


def columns(groups: list[str]) -> list[int]:
    return [FEATURES.index(f) for g in groups for f in GROUPS[g]]


def served_model(kind: str) -> ConditionalLogit:
    return ConditionalLogit(columns=columns(SERVED[kind]))


def old_model() -> ConditionalLogit:
    """What we had before the patch, player, synergy and opponent groups."""
    return ConditionalLogit(columns=columns(["base"]))
