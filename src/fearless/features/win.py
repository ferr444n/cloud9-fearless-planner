"""Draft features of a finished draft for the win model, blue minus red: positive favours blue.

Uses the same per-champion values as the pick model (`GameBlocks`), so a player's comfort or a
pair's lift means the same in both. Roles are worked out from the picks, as on the live board.
"""

from __future__ import annotations

import numpy as np

from fearless.features.candidates import GameBlocks
from fearless.features.groups.synergy import PAIRS
from fearless.planner.roles import ROLES

WIN_GROUPS: dict[str, list[str]] = {
    "patch": ["patch_win_rate_diff"],
    "player": [
        "player_elo_diff",  # team rating that moves with its players
        "player_comfort_diff",  # ln(1 + games) of each player on their champion
        "player_new_diff",  # champions their player never played
        "player_win_edge_diff",
        "player_lane_edge_diff",
    ],
    "synergy": ["pair_lift_diff", "counter_lift", "duo_diff"],
    "opponent": ["ban_hit_diff"],  # share of the rivals' usual champions taken away by bans
}
WIN_FEATURES = [f for names in WIN_GROUPS.values() for f in names]


def _team(blocks: GameBlocks, team: str, picks: tuple[str, ...], bans_against) -> dict[str, float]:
    role_of = blocks.roles.assign(list(picks))[0]
    players, synergy = blocks.players(team), blocks.state.synergy
    at = [(ROLES.index(r), blocks.where[c]) for c, r in role_of.items()]
    games = np.array([players["games"][k] for k in at])
    lift = 0.0
    for c, r in role_of.items():
        for mate, mate_role in role_of.items():
            if r < mate_role and frozenset((r, mate_role)) in PAIRS:
                row = synergy.lifts(("with", r, mate_role, mate), blocks.now)
                lift += row[blocks.state.columns[c]]
    hit = sum(players["share"][:5, blocks.where[c]].sum() for c in bans_against)
    lineup = blocks.lineup(team)
    n = max(len(at), 1)
    return {
        "patch_win_rate": sum(blocks.patch_block[i, 2] for _, i in at) / n,
        "player_elo": blocks.state.player.elo(lineup.values()),
        "player_comfort": float(games.sum()),
        "player_new": float((games == 0).sum()),
        "player_win_edge": sum(players["win"][k] for k in at) / n,
        "player_lane_edge": sum(players["lane"][k] for k in at) / n,
        "pair_lift": lift,
        "duo": synergy.duo(lineup),
        "ban_hit": -float(hit),  # what we lose to their bans
        "roles": role_of,
    }


def win_features(blocks: GameBlocks, game) -> list[float]:
    """In the order of `WIN_FEATURES`."""
    blue, red = game.blue_team, game.red_team
    b = _team(blocks, blue, game.picks[blue], game.bans[red])
    r = _team(blocks, red, game.picks[red], game.bans[blue])
    facing = {role: c for c, role in r["roles"].items()}
    counter = sum(
        blocks.state.synergy.lifts(("into", role, facing[role]), blocks.now)[
            blocks.state.columns[c]
        ]
        for c, role in b["roles"].items()
        if role in facing
    )
    return [
        float(counter) if f == "counter_lift" else float(b[f[:-5]] - r[f[:-5]])
        for f in WIN_FEATURES
    ]
