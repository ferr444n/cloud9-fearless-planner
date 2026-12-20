"""Running feature state, updated one game at a time in chronological order.

Everything a model or the planner needs to know "as of" a moment in time:
- champion strength: time-decayed games, wins and bans, with the win rate smoothed toward 50%
- team rating: Elo
- team pools: what each team picks and bans, and how it does with each champion
- champion roles, and the groups in `fearless.features.groups`: patch, player, synergy, opponent

Leakage rule: read features for a game *before* calling `update` with that game, and only update
with games that had finished by then. `build.iter_with_state` enforces both.
"""

from __future__ import annotations

import math
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import datetime

import numpy as np

from fearless.features.groups.opponent import OpponentGroup
from fearless.features.groups.patch import PatchGroup
from fearless.features.groups.player import PlayerGroup
from fearless.features.groups.synergy import SynergyGroup
from fearless.features.groups.tables import SIZE, ChampionIndex
from fearless.planner.roles import RoleModel


@dataclass(frozen=True)
class FeatureConfig:
    champion_half_life_days: float = 60.0  # meta shifts every patch (~2 weeks)
    team_half_life_days: float = 120.0  # rosters and pools change more slowly
    player_half_life_days: float = 180.0
    patch_prior_games: float = 15.0  # rates on a new patch start from the long-run rates
    prior_games: float = 10.0  # win rates are pulled toward 50% as if from this many games
    elo_start: float = 1500.0
    elo_k: float = 32.0


@dataclass(frozen=True)
class DraftStep:
    step: int
    slot: str  # first | second
    type: str  # pick | ban
    team_id: str
    champion: str | None


@dataclass(frozen=True)
class PlayerLine:
    """One player in one game."""

    player_id: str
    name: str | None
    champion: str | None
    game_role: str | None  # guessed from this game's positions
    gold_15: float | None = None


@dataclass(frozen=True)
class GameRecord:
    game_id: str
    series_id: str
    game_number: int
    started_at: datetime
    patch: str | None
    blue_team: str
    red_team: str
    first_pick_team: str
    winner: str | None
    picks: dict[str, tuple[str, ...]]  # team -> champions picked
    bans: dict[str, tuple[str, ...]]  # team -> champions banned (skipped bans left out)
    ended_at: datetime | None = None  # None: treated as over when it started
    players: dict[str, tuple[PlayerLine, ...]] = field(default_factory=dict)  # by team
    actions: tuple[DraftStep, ...] = ()
    patch_released: datetime | None = None

    def opponent(self, team: str) -> str:
        return self.red_team if team == self.blue_team else self.blue_team


class Decayed:
    """A counter whose value halves every `half_life_days`. Decay is applied lazily on access."""

    __slots__ = ("value", "at")

    def __init__(self) -> None:
        self.value = 0.0
        self.at: datetime | None = None

    def get(self, now: datetime, half_life_days: float) -> float:
        if self.at is None:
            return 0.0
        days = max((now - self.at).total_seconds() / 86400.0, 0.0)
        return self.value * 0.5 ** (days / half_life_days)

    def add(self, amount: float, now: datetime, half_life_days: float) -> None:
        self.value = self.get(now, half_life_days) + amount
        self.at = now


@dataclass(frozen=True)
class ChampionStats:
    games: float  # decayed games picked
    wins: float
    bans: float
    win_rate: float  # smoothed toward 50%
    pick_rate: float  # decayed picks / decayed games played overall
    ban_rate: float
    presence: float  # pick_rate + ban_rate (a champion appears at most once per game)


@dataclass(frozen=True)
class TeamChampionStats:
    games: float  # decayed games this team picked the champion
    wins: float
    bans: float  # decayed times this team banned it
    win_rate: float  # smoothed toward 50%
    pick_share: float  # share of this team's recent games where it picked the champion
    ban_share: float


def smoothed(wins: float, games: float, prior_games: float) -> float:
    """Win rate pulled toward 50% as if `prior_games` extra games had been split evenly."""
    if games + prior_games == 0:
        return 0.5
    return (wins + 0.5 * prior_games) / (games + prior_games)


class FeatureState:
    def __init__(self, config: FeatureConfig | None = None) -> None:
        self.config = config or FeatureConfig()
        self.games_seen = 0
        self.last_update: datetime | None = None
        self.since: int | None = None  # year of the first game
        self._elo: dict[str, float] = {}
        self._team_games: dict[str, int] = defaultdict(int)
        self._all_games = Decayed()
        self._champ_games: dict[str, Decayed] = defaultdict(Decayed)
        self._champ_wins: dict[str, Decayed] = defaultdict(Decayed)
        self._champ_bans: dict[str, Decayed] = defaultdict(Decayed)
        self._team_total: dict[str, Decayed] = defaultdict(Decayed)
        self._team_champ_games: dict[tuple[str, str], Decayed] = defaultdict(Decayed)
        self._team_champ_wins: dict[tuple[str, str], Decayed] = defaultdict(Decayed)
        self._team_champ_bans: dict[tuple[str, str], Decayed] = defaultdict(Decayed)
        self.last_patch: str | None = None
        self._patch_games: dict[str, int] = defaultdict(int)
        self._patch_picks: dict[tuple[str, str], int] = defaultdict(int)
        self._patch_bans: dict[tuple[str, str], int] = defaultdict(int)
        self.roles = RoleModel({})
        self.columns = ChampionIndex()
        self.patch = PatchGroup(self.config.champion_half_life_days)
        self.player = PlayerGroup(self.config.player_half_life_days)
        self.synergy = SynergyGroup()
        self.opponent = OpponentGroup(self.config.team_half_life_days)
        self._history: list[tuple] = []  # to file games again when roles become clearer

    # --- team strength ------------------------------------------------------------

    def elo(self, team: str) -> float:
        return self._elo.get(team, self.config.elo_start)

    def team_games(self, team: str) -> int:
        return self._team_games[team]

    def elo_win_probability(self, team: str, opponent: str) -> float:
        return 1.0 / (1.0 + 10 ** ((self.elo(opponent) - self.elo(team)) / 400.0))

    # --- champions ------------------------------------------------------------------

    def champion(self, name: str, now: datetime) -> ChampionStats:
        hl = self.config.champion_half_life_days
        games = self._champ_games[name].get(now, hl) if name in self._champ_games else 0.0
        wins = self._champ_wins[name].get(now, hl) if name in self._champ_wins else 0.0
        bans = self._champ_bans[name].get(now, hl) if name in self._champ_bans else 0.0
        total = self._all_games.get(now, hl)
        pick_rate = games / total if total else 0.0
        ban_rate = bans / total if total else 0.0
        return ChampionStats(
            games=games,
            wins=wins,
            bans=bans,
            win_rate=smoothed(wins, games, self.config.prior_games),
            pick_rate=pick_rate,
            ban_rate=ban_rate,
            presence=pick_rate + ban_rate,
        )

    def patch_games(self, patch: str | None) -> int:
        return self._patch_games.get(patch, 0) if patch else 0

    def patch_rates(self, name: str, patch: str | None, now: datetime) -> tuple[float, float]:
        """(pick rate, ban rate) on this patch. With no games on it yet, the long-run rates; every
        game on the patch then counts for more, so a new meta takes over within a few series."""
        long_run, n = self.champion(name, now), self.patch_games(patch)
        k = self.config.patch_prior_games
        picks = self._patch_picks.get((patch, name), 0) if patch else 0
        bans = self._patch_bans.get((patch, name), 0) if patch else 0
        return (
            (picks + k * long_run.pick_rate) / (n + k),
            (bans + k * long_run.ban_rate) / (n + k),
        )

    def champions_seen(self) -> set[str]:
        return set(self._champ_games) | set(self._champ_bans)

    def team_champion(self, team: str, name: str, now: datetime) -> TeamChampionStats:
        hl = self.config.team_half_life_days
        key = (team, name)
        games = self._team_champ_games[key].get(now, hl) if key in self._team_champ_games else 0.0
        wins = self._team_champ_wins[key].get(now, hl) if key in self._team_champ_wins else 0.0
        bans = self._team_champ_bans[key].get(now, hl) if key in self._team_champ_bans else 0.0
        total = self._team_total[team].get(now, hl) if team in self._team_total else 0.0
        return TeamChampionStats(
            games=games,
            wins=wins,
            bans=bans,
            win_rate=smoothed(wins, games, self.config.prior_games),
            pick_share=games / total if total else 0.0,
            ban_share=bans / total if total else 0.0,
        )

    def team_pool(self, team: str, now: datetime) -> dict[str, TeamChampionStats]:
        names = {c for t, c in self._team_champ_games if t == team}
        names |= {c for t, c in self._team_champ_bans if t == team}
        return {c: self.team_champion(team, c, now) for c in names}

    def lineup(self, game: GameRecord, team: str) -> dict[str, str]:
        """role -> player for a game about to start. Who plays is known before the draft; their
        roles come from earlier games. Nothing else about the game is used."""
        players = tuple(x.player_id for x in game.players.get(team, ()))
        return self.player.lineup(players) if players else self.player.lineups.get(team, {})

    # --- update (call only after reading features for this game) ------------------

    def _update_groups(self, game: GameRecord, now: datetime) -> None:
        if self.player.count_roles(game):
            # We now know better who played where before: file those games again
            self.roles, self.synergy = RoleModel({}), SynergyGroup()
            self.player.forget_roles()
            for past in self._history:
                self._update_roles(*past)
        blue = self.elo_win_probability(game.blue_team, game.red_team)
        strength = {game.blue_team: blue, game.red_team: 1 - blue}
        win_rate = np.full(SIZE, 0.5)
        for lines in game.players.values():
            for x in lines:
                if x.champion:
                    win_rate[self.columns[x.champion]] = self.champion(x.champion, now).win_rate
        self.player.update(game, self.columns, now)
        self.patch.update(game, self.columns, now)
        self.opponent.update(game, self.columns, now)
        self._history.append((game, strength, win_rate, now))
        self._update_roles(*self._history[-1])

    def _update_roles(self, game, strength, win_rate, now: datetime) -> None:
        """Everything that depends on who played which role."""
        roles = self.player.roles_in(game)
        self.synergy.update(game, roles, strength, win_rate, self.columns, now)
        self.player.update_roles(game, roles, self.columns, now)
        for lines in roles.values():
            for role, x in lines.items():
                if x.champion:
                    self.roles.add(x.champion, role)

    def update(self, game: GameRecord) -> None:
        now, cfg = game.ended_at or game.started_at, self.config
        if self.last_update is not None and now < self.last_update:
            raise ValueError("games must be applied in the order they finished")
        self.since = self.since or game.started_at.year
        self._update_groups(game, now)  # first: they compare with what was expected before
        chl, thl = cfg.champion_half_life_days, cfg.team_half_life_days

        self._all_games.add(1.0, now, chl)
        if game.patch:
            self.last_patch = game.patch
            self._patch_games[game.patch] += 1
            for team in (game.blue_team, game.red_team):
                for champ in game.picks.get(team, ()):
                    self._patch_picks[(game.patch, champ)] += 1
                for champ in game.bans.get(team, ()):
                    self._patch_bans[(game.patch, champ)] += 1
        for team in (game.blue_team, game.red_team):
            won = 1.0 if game.winner == team else 0.0
            self._team_total[team].add(1.0, now, thl)
            for champ in game.picks.get(team, ()):
                self._champ_games[champ].add(1.0, now, chl)
                self._champ_wins[champ].add(won, now, chl)
                self._team_champ_games[(team, champ)].add(1.0, now, thl)
                self._team_champ_wins[(team, champ)].add(won, now, thl)
            for champ in game.bans.get(team, ()):
                self._champ_bans[champ].add(1.0, now, chl)
                self._team_champ_bans[(team, champ)].add(1.0, now, thl)

        if game.winner in (game.blue_team, game.red_team):
            loser = game.opponent(game.winner)
            expected = self.elo_win_probability(game.winner, loser)
            delta = cfg.elo_k * (1.0 - expected)
            self._elo[game.winner] = self.elo(game.winner) + delta
            self._elo[loser] = self.elo(loser) - delta

        for team in (game.blue_team, game.red_team):
            self._team_games[team] += 1
        self.games_seen += 1
        self.last_update = now


def log_loss(p: float, outcome: int) -> float:
    p = min(max(p, 1e-9), 1 - 1e-9)
    return -math.log(p if outcome else 1 - p)
