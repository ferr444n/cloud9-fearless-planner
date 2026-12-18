"""Read draft actions out of one GRID series feed (`events_{seriesId}_grid.jsonl.zst`).

Lessons from exploring the real data (see DEVLOG, Dec 18):
- Picks and bans are `team-picked-character` / `team-banned-character` events. Their game is
  `seriesState.games[-1].id`; `actor.state.game.id` is a *team* id, not the game.
- `team-!picked-character` / `team-!banned-character` undo an earlier action.
- A skipped ban emits no event at all (handled later, in `drafts.align`).
- Feeds are large (50-150x uncompressed), so we stream line by line and only parse lines that
  can contain a draft event.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path

import zstandard

from fearless.draft import ActionType

_DRAFT_EVENTS: dict[str, tuple[ActionType, bool]] = {
    # event type -> (action type, is_reversal)
    "team-picked-character": (ActionType.PICK, False),
    "team-banned-character": (ActionType.BAN, False),
    "team-!picked-character": (ActionType.PICK, True),
    "team-!banned-character": (ActionType.BAN, True),
}
_FULL_STATE_MARKER = '"includesFullState":true'


@dataclass(frozen=True)
class RawDraftAction:
    type: ActionType
    team_id: str
    champion_id: str
    champion_name: str


@dataclass
class FeedDrafts:
    series_id: str
    best_of: int | None = None
    games: dict[str, list[RawDraftAction]] = field(default_factory=dict)
    reversals: int = 0


def parse_best_of(value: object) -> int | None:
    """GRID's series `format`, e.g. "best-of-5" (or an object containing it) -> 5."""
    text = value if isinstance(value, str) else json.dumps(value)
    match = re.search(r"best-of-(\d+)", text, re.IGNORECASE) or re.search(
        r"\bbo(\d+)\b", text, re.I
    )
    return int(match.group(1)) if match else None


def read_feed_drafts(path: Path, series_id: str) -> FeedDrafts:
    out = FeedDrafts(series_id=series_id)
    with zstandard.open(path, "rt", encoding="utf-8") as f:
        for line in f:
            wants_format = out.best_of is None and _FULL_STATE_MARKER in line
            if not wants_format and "-character" not in line:
                continue
            envelope = json.loads(line)
            for event in envelope["events"]:
                if wants_format and event.get("includesFullState"):
                    state = event.get("seriesState") or {}
                    if "format" in state:
                        out.best_of = parse_best_of(state["format"])
                spec = _DRAFT_EVENTS.get(event["type"])
                if spec is None:
                    continue
                games = (event.get("seriesState") or {}).get("games") or []
                if not games:
                    continue
                action_type, is_reversal = spec
                target = event["target"]
                action = RawDraftAction(
                    type=action_type,
                    team_id=str(event["actor"]["id"]),
                    champion_id=str(target["id"]),
                    champion_name=(target.get("state") or {}).get("name") or str(target["id"]),
                )
                actions = out.games.setdefault(str(games[-1]["id"]), [])
                if is_reversal:
                    out.reversals += 1
                    _remove_last(actions, action)
                else:
                    actions.append(action)
    return out


def _remove_last(actions: list[RawDraftAction], action: RawDraftAction) -> None:
    for i in range(len(actions) - 1, -1, -1):
        if actions[i] == action:
            del actions[i]
            return
