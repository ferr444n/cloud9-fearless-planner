"""Infer each player's role (top, jungle, mid, bot, support) in every game.

GRID leaves `players[].roles` empty in this data, so roles are inferred (DEVLOG, Dec 18):
1. In each game, where each player is on the map from 1.5 to 8 minutes: the jungler is the one most
   in the jungle, then top lane, then mid lane. Of the two left, the one with more gold is bot.
2. Lane swaps (bot duo starting top) make step 1 wrong in some games, but pro players almost never
   change roles. So each player gets their usual role across all their games, as long as the
   five usual roles of a team in a game are all different; otherwise the game's own guess is kept.

The champion each player is on comes from the game state at `series-started-game`.
"""

from __future__ import annotations

import json
import re
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

import zstandard

from fearless.draft import ActionType
from fearless.ingest.drafts import SeriesDrafts

ROLES = ("TOP", "JUNGLE", "MID", "BOT", "SUPPORT")
WINDOW_SECONDS = (90, 480)  # laning phase, after players reach lane; checked on the real data
LANE_EDGE = 2600  # top/bot lanes run along the map edges (map is about 15,000 units square)
MID_WIDTH = 1800  # mid lane runs along the diagonal x == y

_OCCURRED_AT = re.compile(r'"occurredAt":"([^"]+)"')


def zone(x: float, y: float, size: float = 15000) -> str:
    near_top = x < LANE_EDGE or y > size - LANE_EDGE  # left or top edge
    near_bot = x > size - LANE_EDGE or y < LANE_EDGE  # right or bottom edge
    if near_top and near_bot:
        return "base"  # the two corners where both edges meet are the bases
    if near_top:
        return "top"
    if near_bot:
        return "bot"
    if abs(x - y) < MID_WIDTH:
        return "mid"
    return "jungle"


@dataclass
class PlayerGame:
    game_id: str
    team_id: str
    player_id: str
    player_name: str | None = None
    champion: str | None = None
    zones: Counter = field(default_factory=Counter)
    net_worth: float = 0.0


@dataclass(frozen=True)
class PlayerRole:
    game_id: str
    team_id: str
    player_id: str
    player_name: str | None
    champion: str | None
    role: str | None  # final role
    game_role: str | None  # this game's own guess, from positions
    source: str  # "player" (usual role) | "game" (this game's guess) | "unknown"


def _timestamp(text: str) -> datetime:
    return datetime.fromisoformat(text.replace("Z", "+00:00"))


def _game_states(event: dict) -> dict[str, dict]:
    """Game states in an event by id, in order; `seriesState` first, `actor.state` fills gaps."""
    states: dict[str, dict] = {}
    for holder in (event.get("seriesState"), (event.get("actor") or {}).get("state")):
        if not isinstance(holder, dict):
            continue
        for g in holder.get("games") or []:
            if isinstance(g, dict) and "id" in g:
                gid = str(g["id"])
                if gid not in states or not states[gid].get("teams"):
                    states[gid] = g
    return states


def read_feed_players(path: Path) -> list[PlayerGame]:
    starts: dict[str, datetime] = {}
    players: dict[tuple[str, str], PlayerGame] = {}
    lo, hi = WINDOW_SECONDS
    with zstandard.open(path, "rt", encoding="utf-8") as f:
        for line in f:
            starting = '"series-started-game"' in line
            if not starting and '"position"' not in line:
                continue
            m = _OCCURRED_AT.search(line)
            if m is None:
                continue
            now = _timestamp(m.group(1))
            if not starting and not any(
                lo <= (now - s).total_seconds() <= hi for s in starts.values()
            ):
                continue
            for event in json.loads(line)["events"]:
                games = _game_states(event)
                is_start = event["type"] == "series-started-game"
                if is_start and games:
                    starts.setdefault(list(games)[-1], now)  # the game that just started
                for gid, game in games.items():
                    if gid not in starts:
                        continue
                    elapsed = (now - starts[gid]).total_seconds()
                    if not is_start and not lo <= elapsed <= hi:
                        continue  # events carry every game of the series: skip finished ones
                    for team in game.get("teams") or []:
                        for p in team.get("players") or []:
                            key = (gid, str(p["id"]))
                            pg = players.get(key)
                            if pg is None:
                                pg = players[key] = PlayerGame(gid, str(team["id"]), str(p["id"]))
                            pg.player_name = pg.player_name or p.get("name")
                            pg.champion = pg.champion or (p.get("character") or {}).get("name")
                            if not lo <= elapsed <= hi:
                                continue
                            pos = p.get("position")
                            if pos:
                                pg.zones[zone(pos["x"], pos["y"])] += 1
                            if p.get("netWorth") is not None:
                                pg.net_worth = float(p["netWorth"])
    return list(players.values())


def infer_game_roles(team_players: list[PlayerGame]) -> dict[str, str] | None:
    """One team in one game: player id -> role, or None if the data isn't enough."""
    if len(team_players) != 5 or any(not p.zones for p in team_players):
        return None
    share = {
        p.player_id: {z: n / sum(p.zones.values()) for z, n in p.zones.items()}
        for p in team_players
    }
    left = {p.player_id for p in team_players}
    roles: dict[str, str] = {}
    for role, z in (("JUNGLE", "jungle"), ("TOP", "top"), ("MID", "mid")):
        pick = max(sorted(left), key=lambda pid: share[pid].get(z, 0.0))
        roles[pick] = role
        left.remove(pick)
    worth = {p.player_id: p.net_worth for p in team_players}
    bot, support = sorted(left, key=lambda pid: (-worth[pid], pid))
    roles[bot], roles[support] = "BOT", "SUPPORT"
    return roles


def starting_five(observed: list[PlayerGame], drafts: list[SeriesDrafts]) -> list[PlayerGame]:
    """Drop the sixth player some feeds list: a substitute with no champion, with one the team
    didn't pick, or with the same one as the player who really played it (seen on the map more)."""
    picked: dict[tuple[str, str], set[str]] = defaultdict(set)
    for d in drafts:
        for g in d.games:
            for step in g.steps:
                if step and step.type is ActionType.PICK:
                    picked[(g.meta.game_id, step.team_id)].add(step.champion_name)
    teams: dict[tuple[str, str], list[PlayerGame]] = defaultdict(list)
    for p in observed:
        teams[(p.game_id, p.team_id)].append(p)
    out = []
    for key, players in teams.items():
        if len(players) > 5 and picked.get(key):
            best: dict[str, PlayerGame] = {}
            for p in players:
                seen = best.get(p.champion)
                if p.champion in picked[key] and (
                    seen is None or p.zones.total() > seen.zones.total()
                ):
                    best[p.champion] = p
            if len(best) == 5:  # otherwise the feed's players don't match its draft
                players = list(best.values())
        out += players
    return out


def assign_roles(observed: list[PlayerGame]) -> list[PlayerRole]:
    by_team_game: dict[tuple[str, str], list[PlayerGame]] = defaultdict(list)
    for p in observed:
        by_team_game[(p.game_id, p.team_id)].append(p)
    game_roles = {key: infer_game_roles(ps) for key, ps in by_team_game.items()}

    history: dict[str, Counter] = defaultdict(Counter)
    for roles in game_roles.values():
        for pid, role in (roles or {}).items():
            history[pid][role] += 1
    usual = {pid: c.most_common(1)[0][0] for pid, c in history.items()}

    out = []
    for key, ps in sorted(by_team_game.items()):
        own = game_roles[key] or {}
        usual_roles = [usual.get(p.player_id) for p in ps]
        use_usual = len(ps) == 5 and None not in usual_roles and len(set(usual_roles)) == 5
        for p in sorted(ps, key=lambda p: p.player_id):
            if use_usual:
                role, source = usual[p.player_id], "player"
            elif p.player_id in own:
                role, source = own[p.player_id], "game"
            else:
                role, source = None, "unknown"
            out.append(
                PlayerRole(
                    p.game_id,
                    p.team_id,
                    p.player_id,
                    p.player_name,
                    p.champion,
                    role,
                    own.get(p.player_id),
                    source,
                )  # fmt: skip
            )
    return out
