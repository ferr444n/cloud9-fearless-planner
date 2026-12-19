"""Rank draft options for one team in one game.

Team strength is fixed within a game, so the planner only needs how much each candidate champion
tilts the odds. That comes from the logistic win model's draft weights (`draft_scorer.json`,
written by `fearless-train-win`). The model doesn't beat Elo at predicting winners, and its draft
effects are small: a choice moves the win chance by a few points, not dozens. Results say so.

The win model's draft features are per-team aggregates over five picks, blue minus red. One
candidate's share of each is:
- averages (champion strength, presence, team win rate with it, opponent's ban share): value / 5
- sums (comfort = ln(1 + recent games), unfamiliar pick = 1 if not played recently): value
From the team's own point of view the sign is the same on either side, because every draft
feature is "this team minus the other".
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path

import duckdb

from fearless.planner.roles import RoleModel

PICKS_PER_TEAM = 5
NOTE = (
    "Team strength decides most games. Each draft option moves the win chance by a few "
    "percentage points, not dozens: use these to break ties and avoid weak spots."
)

# model feature -> (candidate value key, divisor)
_FEATURES: dict[str, tuple[str, float]] = {
    "champ_win_rate_diff": ("champ_win_rate", PICKS_PER_TEAM),
    "champ_presence_diff": ("champ_presence", PICKS_PER_TEAM),
    "team_champ_win_rate_diff": ("team_champ_win_rate", PICKS_PER_TEAM),
    "opp_ban_share_diff": ("opp_ban_share", PICKS_PER_TEAM),
    "comfort_diff": ("comfort", 1.0),
    "new_picks_diff": ("unfamiliar", 1.0),
}
LABELS = {
    "champ_win_rate_diff": "champion strength",
    "champ_presence_diff": "how contested it is",
    "team_champ_win_rate_diff": "team's results with it",
    "opp_ban_share_diff": "opponent usually bans it",
    "comfort_diff": "team comfort",
    "new_picks_diff": "unfamiliar pick",
}


@dataclass(frozen=True)
class ScorerWeights:
    weights: dict[str, float]
    blue_side_log_odds: float
    meta: dict

    @classmethod
    def load(cls, path: Path) -> ScorerWeights:
        data = json.loads(path.read_text())
        return cls(data["weights"], data["blue_side_log_odds"], data)


@dataclass
class Snapshot:
    """Current features (after the last game in the data), loaded once into memory."""

    team_ids: dict[str, str] = field(default_factory=dict)  # name -> id
    elo: dict[str, float] = field(default_factory=dict)  # id -> rating
    champions: dict[str, tuple[float, float]] = field(default_factory=dict)  # win rate, presence
    pools: dict[tuple[str, str], tuple[float, float, float]] = field(default_factory=dict)
    # (team id, champion) -> (decayed games, smoothed win rate, ban share)
    roles: RoleModel | None = None  # None if the warehouse predates role inference
    # Plain counts for the season, to show next to a suggestion: (won, games)
    season: int | None = None  # year of the latest game
    champion_records: dict[str, tuple[int, int]] = field(default_factory=dict)
    recent_win_rates: dict[str, float] = field(default_factory=dict)  # recent games count more
    team_records: dict[tuple[str, str], tuple[int, int]] = field(default_factory=dict)

    @classmethod
    def load(cls, con: duckdb.DuckDBPyConnection) -> Snapshot:
        s = cls()
        s.team_ids = {
            name: tid
            for tid, name in con.execute(
                "select t.team_id, t.name from teams t join team_snapshot using (team_id)"
            ).fetchall()
        }
        s.elo = dict(con.execute("select team_id, elo from team_snapshot").fetchall())
        s.champions = {
            c: (wr, pres)
            for c, wr, pres in con.execute(
                "select champion, win_rate, presence from champion_snapshot"
            ).fetchall()
        }
        s.pools = {
            (t, c): (g, wr, bs)
            for t, c, g, wr, bs in con.execute(
                "select team_id, champion, games, win_rate, ban_share from team_pool_snapshot"
            ).fetchall()
        }
        s.recent_win_rates = dict(
            con.execute(
                "select champion, wins / games from champion_snapshot where games >= 1"
            ).fetchall()
        )
        s.season = con.execute("select year(max(started_at)) from game_features").fetchone()[0]
        for team, champ, won, games in con.execute(
            "select p.team_id, p.champion, count(*) filter (p.won), count(*) from pick_features p "
            "join game_features g using (game_id) "
            "where year(g.started_at) = ? and g.winner_team_id is not null group by 1, 2",
            [s.season],
        ).fetchall():
            s.team_records[(team, champ)] = (won, games)
            w, n = s.champion_records.get(champ, (0, 0))
            s.champion_records[champ] = (w + won, n + games)
        has_roles = con.execute(
            "select count(*) from information_schema.tables where table_name = 'champion_roles'"
        ).fetchone()[0]
        if has_roles:
            games: dict[str, dict[str, float]] = {}
            for c, role, n in con.execute(
                "select champion, role, games from champion_roles"
            ).fetchall():
                games.setdefault(c, {})[role] = float(n)
            s.roles = RoleModel(games)
        return s

    def candidate_values(self, team_id: str | None, opp_id: str | None, champ: str) -> dict:
        win_rate, presence = self.champions.get(champ, (0.5, 0.0))
        games, team_wr, _ = self.pools.get((team_id, champ), (0.0, 0.5, 0.0))
        opp_ban_share = self.pools.get((opp_id, champ), (0.0, 0.5, 0.0))[2]
        return {
            "champ_win_rate": win_rate,
            "champ_presence": presence,
            "team_champ_win_rate": team_wr,
            "opp_ban_share": opp_ban_share,
            "comfort": math.log1p(games),
            "unfamiliar": 1.0 if games < 0.5 else 0.0,
            "recent_games": games,
        }


@dataclass(frozen=True)
class Option:
    champion: str
    win_points: float  # change in win probability vs. an average available option, in points
    reasons: dict[str, float]  # per-feature contribution vs. an average option, in points
    recent_games: float  # how much the team has played it recently (time-decayed)
    role: str | None = None  # the role it would take next to the team's picks
    role_share: float | None = None  # how often this champion plays that role
    moves: dict[str, str] = field(default_factory=dict)  # picks that change role to make room


@dataclass(frozen=True)
class PickEdge:
    """What one pick adds to its team's log-odds, against an average pick at that moment."""

    edge: float
    parts: dict[str, float]  # label -> share of `edge`


@dataclass(frozen=True)
class Recommendations:
    team: str
    opponent: str
    base_win_probability: float  # from Elo (+ side, if known): the dominant factor
    options: list[Option]
    known_teams: bool
    open_roles: list[str] = field(default_factory=list)  # empty if roles are unknown
    team_roles: dict[str, str] = field(default_factory=dict)  # the team's picks -> likely role
    note: str = NOTE


def _sigmoid(x: float) -> float:
    return 1.0 / (1.0 + math.exp(-x))


class DraftScorer:
    def __init__(self, weights: ScorerWeights, snapshot: Snapshot) -> None:
        self.weights = weights
        self.snapshot = snapshot

    @classmethod
    def from_files(cls, scorer_path: Path, warehouse_path: Path) -> DraftScorer:
        if not warehouse_path.exists():  # DuckDB would raise its own error type
            raise FileNotFoundError(warehouse_path)
        with duckdb.connect(str(warehouse_path), read_only=True) as con:
            snapshot = Snapshot.load(con)
        return cls(ScorerWeights.load(scorer_path), snapshot)

    def contributions(self, team_id: str | None, opp_id: str | None, champ: str) -> dict:
        """Log-odds contribution of each feature if `team` picks `champ`."""
        values = self.snapshot.candidate_values(team_id, opp_id, champ)
        out = {}
        for feature, (key, divisor) in _FEATURES.items():
            weight = self.weights.weights.get(feature, 0.0)
            out[feature] = weight * values[key] / divisor
        return out

    def base_log_odds(self, team: str, opponent: str, side: str | None) -> float:
        s = self.snapshot
        elo_t = s.elo.get(s.team_ids.get(team, ""), 1500.0)
        elo_o = s.elo.get(s.team_ids.get(opponent, ""), 1500.0)
        p = 1.0 / (1.0 + 10 ** ((elo_o - elo_t) / 400.0))  # Elo: the best win predictor we have
        side_edge = {"blue": 1.0, "red": -1.0}.get(
            side or "", 0.0
        ) * self.weights.blue_side_log_odds
        return math.log(p / (1 - p)) + side_edge

    def _fits(self, picked: list[str], candidates, role: str | None = None) -> dict:
        """Candidates that can play a role still open next to `picked`."""
        slots = self.snapshot.roles.slots(picked)
        found = {c: self.snapshot.roles.fit(picked, c, role, slots) for c in candidates}
        return {c: f for c, f in found.items() if f is not None}

    def pick_edge(
        self, team: str, opponent: str, champion: str, available, picked: list[str]
    ) -> PickEdge:
        """Compare a pick with the average champion the team could have picked instead.

        Same comparison as `rank`, so a suggestion's points are what the pick then adds.
        """
        ids = self.snapshot.team_ids.get(team), self.snapshot.team_ids.get(opponent)
        others = self._fits(picked, available) if self.snapshot.roles is not None else available
        scored = [self.contributions(*ids, c) for c in others]
        mine = self.contributions(*ids, champion)
        parts = {
            LABELS[f]: mine[f] - sum(s[f] for s in scored) / len(scored) if scored else 0.0
            for f in _FEATURES
        }
        return PickEdge(sum(parts.values()), parts)

    def rank(
        self,
        team: str,
        opponent: str,
        candidates: set[str] | frozenset[str],
        side: str | None = None,
        limit: int = 10,
        picked: list[str] | tuple[str, ...] = (),
        role: str | None = None,
        draft_log_odds: float = 0.0,
    ) -> Recommendations:
        """`picked`: the team's picks so far in this game. `role`: only suggest for this role.
        `draft_log_odds`: what the picks so far add for `team` (see `fearless.planner.odds`).

        With role data, candidates must fit a role still open next to `picked`; options are
        compared with an average candidate that fits.
        """
        team_id = self.snapshot.team_ids.get(team)
        opp_id = self.snapshot.team_ids.get(opponent)
        picked = list(picked)
        roles = self.snapshot.roles
        fits = {}
        current = roles.assign(picked)[0] if roles is not None else {}
        if roles is not None:
            fits = self._fits(picked, candidates, role)
            candidates = set(fits)
        base = self.base_log_odds(team, opponent, side)
        now = base + draft_log_odds
        p0 = _sigmoid(now)
        scored = {c: self.contributions(team_id, opp_id, c) for c in candidates}
        totals = {c: sum(parts.values()) for c, parts in scored.items()}
        n = len(scored) or 1
        feature_avg = {f: sum(parts[f] for parts in scored.values()) / n for f in _FEATURES}
        average = sum(feature_avg.values())
        slope = p0 * (1 - p0) * 100  # points per unit of log-odds, around p0
        options = [
            Option(
                champion=c,
                win_points=round((_sigmoid(now + totals[c] - average) - p0) * 100, 2),
                reasons={
                    LABELS[f]: round((v - feature_avg[f]) * slope, 2)
                    for f, v in scored[c].items()
                    if round((v - feature_avg[f]) * slope, 2)
                },
                recent_games=round(
                    self.snapshot.candidate_values(team_id, opp_id, c)["recent_games"], 1
                ),
                role=fits[c].role if fits else None,
                role_share=round(fits[c].share, 2) if fits else None,
                moves={
                    pick: r
                    for pick, r in (fits[c].assignment.items() if fits else ())
                    if pick in current and current[pick] != r
                },
            )
            for c in candidates
        ]
        options.sort(key=lambda o: (-o.win_points, o.champion))
        return Recommendations(
            team=team,
            opponent=opponent,
            base_win_probability=round(_sigmoid(base), 3),
            options=options[:limit],
            known_teams=team_id is not None and opp_id is not None,
            open_roles=roles.open_roles(picked) if roles is not None else [],
            team_roles=current,
        )
