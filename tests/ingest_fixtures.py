"""Synthetic GRID-like feeds for tests.

No real data: the licensed data never enters the repo or CI.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

import zstandard

from fearless.draft import DRAFT_ORDER, DraftSlot


def draft_event(kind: str, team: str, champ: str, game_id: str, undo: bool = False) -> dict:
    action = ("!" if undo else "") + ("picked" if kind == "pick" else "banned")
    return {
        "id": f"e-{kind}-{team}-{champ}",
        "type": f"team-{action}-character",
        "actor": {"type": "team", "id": team, "state": {"id": team, "game": {"id": team}}},
        "action": action,
        "target": {"type": "character", "id": f"id-{champ}", "state": {"name": champ}},
        "seriesState": {"id": "s1", "games": [{"id": game_id}]},
        "includesFullState": False,
    }


def full_state_event(best_of: int) -> dict:
    return {
        "id": "e-start",
        "type": "grid-started-feed",
        "actor": {"type": "grid", "id": "grid"},
        "action": "started",
        "target": {"type": "feed", "id": "feed"},
        "seriesState": {"id": "s1", "format": f"best-of-{best_of}", "games": []},
        "includesFullState": True,
    }


def other_event(game_id: str) -> dict:
    return {
        "id": "e-kill",
        "type": "player-killed-player",
        "actor": {"type": "player", "id": "p1"},
        "action": "killed",
        "target": {"type": "player", "id": "p2"},
        "seriesState": {"id": "s1", "games": [{"id": game_id}]},
        "includesFullState": False,
    }


def full_draft(game_id: str, first: str, second: str, prefix: str, skip: set[int] = frozenset()):
    """Events for a 20-step draft. `skip` = 0-based steps (bans) that emit no event."""
    events = []
    for i, (slot, kind) in enumerate(DRAFT_ORDER):
        if i in skip:
            continue
        team = first if slot is DraftSlot.FIRST else second
        events.append(draft_event(kind.value, team, f"{prefix}{i:02d}", game_id))
    return events


def write_feed(path: Path, events: list[dict]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with zstandard.open(path, "wt", encoding="utf-8") as f:
        for n, event in enumerate(events, start=1):
            envelope = {"id": f"env-{n}", "seriesId": "s1", "sequenceNumber": n, "events": [event]}
            f.write(json.dumps(envelope, separators=(",", ":")) + "\n")
    return path


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
