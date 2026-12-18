"""Synthetic GRID-like feeds for tests.

No real data: the licensed data never enters the repo or CI.
"""

from __future__ import annotations

import csv
import json
from datetime import datetime, timedelta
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


def write_feed(path: Path, events: list[dict], times: list[str] | None = None) -> Path:
    """One envelope per event; `times` (ISO strings) become each envelope's `occurredAt`."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with zstandard.open(path, "wt", encoding="utf-8") as f:
        for n, event in enumerate(events, start=1):
            envelope = {"id": f"env-{n}", "seriesId": "s1", "sequenceNumber": n, "events": [event]}
            if times:
                envelope["occurredAt"] = times[n - 1]
            f.write(json.dumps(envelope, separators=(",", ":")) + "\n")
    return path


# Points well inside each map area (map about 15,000 units square).
SPOTS = {
    "top": (1000.0, 9000.0),
    "jungle": (4000.0, 8000.0),
    "mid": (7000.0, 7300.0),
    "bot": (9000.0, 1000.0),
}


def game_with_positions(
    game_id: str,
    teams: dict[str, list[tuple[str, str, str, float]]],
    start: datetime,
    late: dict[str, str] | None = None,
) -> tuple[list[dict], list[str]]:
    """A started game plus position updates at 2, 4 and 6 minutes, and one at 15 minutes.

    teams: team id -> [(player id, champion, area, net worth)]. `late` moves players (id -> area)
    in the 15-minute update, which is outside the laning window and must be ignored.
    """

    def state(t: int, include_champions: bool, moved: dict[str, str]) -> dict:
        return {
            "id": "s1",
            "games": [
                {
                    "id": game_id,
                    "teams": [
                        {
                            "id": tid,
                            "players": [
                                {
                                    "id": pid,
                                    "name": f"name-{pid}",
                                    "netWorth": worth * t / 360,
                                    "position": dict(
                                        zip("xy", SPOTS[moved.get(pid, area)], strict=True)
                                    ),
                                    **({"character": {"name": champ}} if include_champions else {}),
                                }
                                for pid, champ, area, worth in players
                            ],
                        }
                        for tid, players in teams.items()
                    ],
                }
            ],
        }

    def event(kind: str, t: int, moved: dict[str, str] | None = None) -> dict:
        return {
            "id": f"e-{kind}-{t}",
            "type": kind,
            "actor": {"type": "player", "id": "p", "state": {}},
            "seriesState": state(t, kind == "series-started-game", moved or {}),
            "includesFullState": False,
        }

    events = [event("series-started-game", 0)]
    events += [event("player-purchased-item", t) for t in (120, 240, 360)]
    events.append(event("player-purchased-item", 900, late))
    times = [(start + timedelta(seconds=t)).isoformat() for t in (0, 120, 240, 360, 900)]
    return events, times


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
