"""Players GRID recorded under another account, by player ID.

Only add a line when someone who knows has confirmed who was playing.
"""

from __future__ import annotations

from dataclasses import replace

# account ID -> (real player ID, name)
ALIASES: dict[str, tuple[str, str]] = {
    "123346": ("22523", "BrokenBlade"),  # "LECTest1", G2's top laner on June 7, 2026 (5 games)
}


def real_player[T](rows: list[T]) -> list[T]:
    """The same rows, with each alias replaced by the real player's ID (and name, if it has one)."""
    out = []
    for row in rows:
        real = ALIASES.get(row.player_id)  # type: ignore[attr-defined]
        if real is not None:
            changes = {"player_id": real[0]}
            if hasattr(row, "player_name"):
                changes["player_name"] = real[1]
            row = replace(row, **changes)  # type: ignore[type-var]
        out.append(row)
    return out
