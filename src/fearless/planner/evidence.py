"""Plain records about players, pairs, lanes and bans, to read next to a suggestion.

These are counts of past games, shown with their size. They don't carry points: what moves the win
chance is in `explain.py`, and whether these records predict anything is in docs/VALIDATION.md.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

from fearless.features.candidates import GameBlocks
from fearless.features.groups.player import POCKET_GAMES, Comfort
from fearless.features.groups.synergy import PAIRS
from fearless.planner.roles import ROLES

ENOUGH = 5  # games before a pair, a lane or a habit is worth a line
NOTABLE = 0.02  # win rate away from what was expected, after pulling small samples to zero
POCKET_PRESENCE = 0.10  # picked or banned in fewer of the recent games than this


@dataclass(frozen=True)
class Evidence:
    player: str | None = None
    pocket: bool = False
    lines: list[str] = field(default_factory=list)


@dataclass(frozen=True)
class Pocket:
    player: str
    role: str
    champion: str
    won: int
    games: int


def comfort(blocks: GameBlocks, player: str | None, role: str) -> Comfort:
    return blocks.state.player.comfort(player, role, blocks.pro_win_rate, blocks.now)


def _is_pocket(c: Comfort, column: int, presence: float) -> bool:
    return bool(
        c.games[column] >= POCKET_GAMES
        and c.excess[column] >= math.log(2)
        and presence < POCKET_PRESENCE
    )


def evidence(
    blocks: GameBlocks,
    champion: str,
    role: str | None,
    team: tuple[str, str],
    opponent: tuple[str, str],
    mates: tuple[str, ...] = (),
    rivals: tuple[str, ...] = (),
    banned_by: str = "opponent",
) -> Evidence:
    """About `champion` in `role` for `team`. Teams are (ID, name). `banned_by`: whose bans in past
    games between the two matter here, "opponent" for a pick and "team" for its next ban."""
    if champion not in blocks.where:
        return Evidence()
    state, now, column = blocks.state, blocks.now, blocks.state.columns[champion]
    lines: list[str] = []
    name, pocket = None, False
    player = blocks.lineup(team[0]).get(role) if role and banned_by == "opponent" else None
    if player:
        c = comfort(blocks, player, role)
        name = state.player.names.get(player, player)
        won, games = int(c.wins[column]), int(c.games[column])
        pocket = _is_pocket(c, column, blocks.presence[blocks.where[champion]])
        if games:
            lines.append(f"{name}: won {won} of {games} on it since {state.since}")
        elif c.games.sum() >= 10:
            lines.append(f"{name}: no games on it in our data (since {state.since})")
    if role and banned_by == "opponent":
        seats = blocks.slots(mates).get(role, (0.0, {}))[1]
        across = {r: x for x, r in blocks.roles.assign(list(rivals))[0].items()}
        keys = [
            (("with", role, r, mate), f"With {mate}")
            for mate, r in seats.items()
            if frozenset((role, r)) in PAIRS
        ]
        if role in across:
            keys.append((("into", role, across[role]), f"Against {across[role]} in lane"))
        for key, label in keys:
            games = int(state.synergy.games.row(key, now)[column])
            if games < ENOUGH:
                continue
            won = int(state.synergy.wins.row(key, now)[column])
            lift = state.synergy.lifts(key, now)[column]
            than = (
                ", better than expected" if lift >= NOTABLE
                else ", worse than expected" if lift <= -NOTABLE
                else ""
            )  # fmt: skip
            lines.append(f"{label}: won {won} of {games}{than}")
    by, against = (opponent, team) if banned_by == "opponent" else (team, opponent)
    met = state.opponent.versus_games.get((by[0], against[0]), 0)
    bans = int(state.opponent.versus.row((by[0], against[0], "ban"), now)[column])
    if met >= ENOUGH and bans >= 2:
        lines.append(f"{by[1]} banned it in {bans} of {met} games against {against[1]}")
    return Evidence(name, pocket, lines)


def pockets(blocks: GameBlocks, team_id: str, open_to_them: frozenset[str], limit: int = 5):
    """Champions the team's players pick far more than other pros: the surprises to prepare for."""
    found = []
    for role in ROLES:
        player = blocks.lineup(team_id).get(role)
        if not player:
            continue
        c = comfort(blocks, player, role)
        for i, champion in enumerate(blocks.names):
            column = blocks.columns[i]
            if champion in open_to_them and _is_pocket(c, column, blocks.presence[i]):
                name = blocks.state.player.names.get(player, player)
                pocket = Pocket(name, role, champion, int(c.wins[column]), int(c.games[column]))
                weight = c.excess[column] * c.games[column] / (c.games[column] + ENOUGH)
                found.append((weight, pocket))
    return [p for _, p in sorted(found, key=lambda x: (-x[0], x[1].champion))[:limit]]
