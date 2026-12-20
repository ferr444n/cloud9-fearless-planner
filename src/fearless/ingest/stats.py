"""Per-player stats in every game: final KDA, CS, damage and vision, and gold and CS at 15 minutes.

What the feeds give us (checked on real data, DEVLOG Dec 20):
- Gold earned comes with nearly every event and always with the game clock, so gold at 15:00 is
  exact, pauses included.
- CS only comes with full states, every few minutes: CS at 15:00 is interpolated between the two
  around it, so it's approximate.
- The last full state of a game is its final box score. `team-won-game` gives the time it ended.
"""

from __future__ import annotations

import json
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path

import zstandard

EARLY = 900  # seconds of game clock
_FULL = '"includesFullState":true'
_GOLD = '"totalMoneyEarned"'
_WON = '"team-won-game"'


@dataclass
class PlayerStats:
    game_id: str
    team_id: str
    player_id: str
    kills: int | None = None
    deaths: int | None = None
    assists: int | None = None
    cs: int | None = None
    damage: float | None = None
    vision: float | None = None
    gold: float | None = None
    gold_15: float | None = None
    cs_15: float | None = None
    _cs: list[tuple[float, int]] = field(default_factory=list, repr=False)


@dataclass
class FeedStats:
    players: list[PlayerStats] = field(default_factory=list)
    ended: dict[str, str] = field(default_factory=dict)  # game id -> UTC time it was won


def _cs(player: dict) -> int:
    return sum(
        int(u["count"])
        for u in player.get("unitKills") or []
        if u.get("unitName") in ("minion", "neutralMinion")
    )


def _at(points: list[tuple[float, int]], when: float) -> float | None:
    """Value at `when`, on a straight line between the points around it."""
    before = [p for p in points if p[0] <= when]
    after = [p for p in points if p[0] > when]
    if not before or not after:
        return None  # the game ended earlier, or the feed has a gap
    (t0, v0), (t1, v1) = before[-1], after[0]
    return v0 + (v1 - v0) * (when - t0) / (t1 - t0)


def read_feed_stats(path: Path) -> FeedStats:
    out = FeedStats()
    found: dict[tuple[str, str], PlayerStats] = {}
    lasted: dict[str, float] = defaultdict(float)
    with zstandard.open(path, "rt", encoding="utf-8") as f:
        for line in f:
            full, won = _FULL in line, _WON in line
            if not full and not won and _GOLD not in line:
                continue
            envelope = json.loads(line)
            for event in envelope["events"]:
                games = (event.get("seriesState") or {}).get("games") or []
                if not games:
                    continue
                game = games[-1]  # earlier games in the list are already finished
                gid = str(game["id"])
                if event["type"] == "team-won-game":
                    out.ended[gid] = envelope["occurredAt"]
                clock = (game.get("clock") or {}).get("currentSeconds")
                if clock is None:
                    continue
                lasted[gid] = max(lasted[gid], clock)
                for team in game.get("teams") or []:
                    for p in team.get("players") or []:
                        key = (gid, str(p["id"]))
                        s = found.get(key)
                        if s is None:
                            s = found[key] = PlayerStats(gid, str(team["id"]), str(p["id"]))
                        earned = p.get("totalMoneyEarned")
                        if earned is not None:
                            s.gold = float(earned)
                            if clock <= EARLY:
                                s.gold_15 = float(earned)
                        if event.get("includesFullState") and "kills" in p:
                            s.kills, s.deaths = int(p["kills"]), int(p["deaths"])
                            s.assists = int(p.get("killAssistsGiven") or 0)
                            s.damage = float(p.get("damageDealt") or 0)
                            s.vision = float(p.get("visionScore") or 0)
                            s.cs = _cs(p)
                            s._cs.append((float(clock), s.cs))
    for (gid, _), s in found.items():
        if lasted[gid] < EARLY:
            s.gold_15 = None
        s.cs_15 = _at(s._cs, EARLY)
        out.players.append(s)
    return out
