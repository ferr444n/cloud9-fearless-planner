"""What each player plays and how it goes, by player ID: it follows them to a new team."""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Iterable
from dataclasses import dataclass
from datetime import datetime
from itertools import permutations

import numpy as np

from fearless.features.groups.tables import Table, shrink

ROLES = ("TOP", "JUNGLE", "MID", "BOT", "SUPPORT")
_SEATS = np.array(list(permutations(range(5))))
SHARE_PRIOR = 5.0  # a new player starts with the champion shares of everyone in the role
WIN_PRIOR = 8.0  # toward the champion's win rate among all pros
LANE_PRIOR = 5.0  # games, toward the player's own average
POCKET_GAMES = 3
ELO_START, ELO_K = 1500.0, 32.0
FLOOR = 0.01


@dataclass(frozen=True)
class Comfort:
    """One player, one number per champion in each."""

    games: np.ndarray  # since January 2025
    wins: np.ndarray
    recent: np.ndarray  # recent games count more
    share: np.ndarray  # of the player's recent games
    role_share: np.ndarray  # of all pros' recent games in the role
    win_edge: np.ndarray  # win rate with it, against all pros with it
    lane_edge: np.ndarray  # thousands of gold ahead at 15 minutes, against the player's average
    concentration: float  # share of recent games on the three most played champions

    @property
    def excess(self) -> np.ndarray:
        """Plays it more (+) or less (-) than others in the role. Logarithm: 0.7 = twice as much."""
        return np.log((self.share + FLOOR) / (self.role_share + FLOOR))

    def pocket(self, presence: np.ndarray) -> np.ndarray:
        """High for champions this player plays a lot and few others do. Needs several games."""
        sure = self.games / (self.games + SHARE_PRIOR)
        return np.maximum(self.excess, 0) * sure * np.clip(1 - presence, 0, 1)


class PlayerGroup:
    def __init__(self, half_life_days: float) -> None:
        self.names: dict[str, str] = {}
        self.role_counts: dict[str, Counter] = defaultdict(Counter)
        self.lineups: dict[str, dict[str, str]] = {}  # team -> role -> player, last game
        self.games, self.wins = Table(), Table()  # by player
        self.recent = Table(half_life_days)  # by player
        self.by_role = Table(half_life_days)  # by role
        self.lane, self.lane_games = Table(), Table()  # by player
        self._elo: dict[str, float] = {}
        self._roles: dict[tuple[str, ...], dict[str, str]] = {}  # five players -> role -> player
        self._seen_with: dict[str, set[tuple[str, ...]]] = defaultdict(set)

    # --- before a game ----------------------------------------------------------------

    def lineup(self, players: tuple[str, ...]) -> dict[str, str]:
        """role -> player: the five roles that together fit best what each has played until now.
        One newcomer gets the role left over; with more than one, theirs stay unknown."""
        known = [p for p in players if self.role_counts.get(p)]
        if len(players) != 5 or not known:
            return {}
        counts = np.array([[self.role_counts[p][r] for r in ROLES] for p in known], dtype=float)
        fit = np.log((counts + 0.2) / (counts.sum(axis=1, keepdims=True) + 1))
        seats = _SEATS[:, : len(known)]
        best = seats[fit[np.arange(len(known)), seats].sum(axis=1).argmax()]
        out = {ROLES[j]: p for p, j in zip(known, best, strict=True)}
        if len(known) == 4:
            out[next(r for r in ROLES if r not in out)] = next(p for p in players if p not in known)
        return out

    def in_role(self, role: str) -> list[str]:
        """Players whose usual role this is."""
        return [p for p, n in self.role_counts.items() if n and n.most_common(1)[0][0] == role]

    def comfort(
        self, player: str | None, role: str, pro_win_rate: np.ndarray, now: datetime
    ) -> Comfort:
        games, wins = self.games.row(player, now), self.wins.row(player, now)
        recent, role_games = self.recent.row(player, now), self.by_role.row(role, now)
        role_share = role_games / max(role_games.sum(), 1.0)
        share = shrink(recent, recent.sum(), role_share, SHARE_PRIOR)
        lane, n = self.lane.row(player, now), self.lane_games.row(player, now)
        usual = lane.sum() / max(n.sum(), 1.0)
        return Comfort(
            games=games,
            wins=wins,
            recent=recent,
            share=share,
            role_share=role_share,
            win_edge=shrink(wins, games, pro_win_rate, WIN_PRIOR) - pro_win_rate,
            lane_edge=shrink(lane, n, usual, LANE_PRIOR) - usual,
            concentration=float(np.sort(share)[-3:].sum()),
        )

    def elo(self, players: Iterable[str]) -> float:
        """Average rating of the players. Unlike the team's, it changes with the roster."""
        ratings = [self._elo.get(p, ELO_START) for p in players]
        return sum(ratings) / len(ratings) if ratings else ELO_START

    # --- after a game -----------------------------------------------------------------

    def count_roles(self, game) -> bool:
        """Learn from this game's positions. True if that changes who played where in an earlier
        game: one game can mislead (teams often swap lanes), the next ones tell."""
        touched = set()
        for lines in game.players.values():
            for x in lines:
                self.names[x.player_id] = x.name or x.player_id
                if x.game_role:
                    self.role_counts[x.player_id][x.game_role] += 1
                touched.add(x.player_id)
        changed = False
        for players in {k for p in touched for k in self._seen_with[p]}:
            roles = self.lineup(players)
            changed |= roles != self._roles[players]
            self._roles[players] = roles
        for lines in game.players.values():
            players = tuple(x.player_id for x in lines)
            self._roles[players] = self.lineup(players)
            for p in players:
                self._seen_with[p].add(players)
        return changed

    def roles_in(self, game) -> dict[str, dict[str, object]]:
        """team -> role -> player line, as far as we know by now."""
        out = {}
        for team, lines in game.players.items():
            by_id = {x.player_id: x for x in lines}
            roles = self._roles[tuple(by_id)]
            out[team] = {r: by_id[p] for r, p in roles.items()}
        return out

    def update(self, game, columns, now: datetime) -> None:
        """What doesn't depend on roles."""
        for team, lines in game.players.items():
            for x in lines:
                if x.champion:
                    c, won = columns[x.champion], float(game.winner == team)
                    self.games.add(x.player_id, c, 1.0, now)
                    self.wins.add(x.player_id, c, won, now)
                    self.recent.add(x.player_id, c, 1.0, now)
        if game.winner and len(game.players) == 2:
            up, down = (
                [x.player_id for x in game.players[t]]
                for t in (game.winner, game.opponent(game.winner))
            )
            expected = 1 / (1 + 10 ** ((self.elo(down) - self.elo(up)) / 400))
            for players, sign in ((up, 1), (down, -1)):
                for p in players:
                    self._elo[p] = self._elo.get(p, ELO_START) + sign * ELO_K * (1 - expected)

    def forget_roles(self) -> None:
        self.lineups = {}
        self.by_role = Table(self.by_role.half_life_days)
        self.lane, self.lane_games = Table(), Table()

    def update_roles(self, game, roles: dict, columns, now: datetime) -> None:
        """What depends on who played where."""
        for team, lines in roles.items():
            rivals = roles.get(game.opponent(team), {})
            self.lineups[team] = {r: x.player_id for r, x in lines.items()}
            for role, x in lines.items():
                if not x.champion:
                    continue
                c = columns[x.champion]
                self.by_role.add(role, c, 1.0, now)
                rival = rivals.get(role)
                if rival and x.gold_15 is not None and rival.gold_15 is not None:
                    self.lane.add(x.player_id, c, (x.gold_15 - rival.gold_15) / 1000, now)
                    self.lane_games.add(x.player_id, c, 1.0, now)
