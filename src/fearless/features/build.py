"""Build feature tables in the warehouse from validated drafts.

Tables written (all rebuilt on every run):
- `game_features`: one row per game, features as of just before the game (Elo, series score, ...)
- `win_features`: one row per game, the patch, player, synergy and opponent features of the draft
- `pick_features`: one row per pick, champion and team-pool features as of just before the game
- `champion_snapshot`, `team_snapshot`, `team_pool_snapshot`: state after the last game, for the
  planner and scouting
"""

from __future__ import annotations

import heapq
from collections import defaultdict
from collections.abc import Iterator
from dataclasses import dataclass, replace
from datetime import datetime, timedelta

import duckdb

from fearless.features.candidates import GameBlocks
from fearless.features.state import (
    DraftStep,
    FeatureConfig,
    FeatureState,
    GameRecord,
    PlayerLine,
    log_loss,
)
from fearless.features.win import WIN_FEATURES, win_features

USABLE_STATUSES = ("ok", "unverified")  # complete drafts
USUAL_LENGTH = timedelta(minutes=33)  # for the rare game whose end time is missing or wrong
LONGEST = timedelta(hours=3)  # from start to end, pauses included


def load_games(
    con: duckdb.DuckDBPyConnection,
) -> tuple[list[GameRecord], dict[str, list[DraftStep]]]:
    rows = con.execute(
        f"""
        select g.game_id, g.series_id, g.game_number, coalesce(g.started_at, s.scheduled_start),
               g.patch, g.blue_team_id, g.red_team_id, g.first_pick_team_id, g.winner_team_id,
               g.ended_at, d.released_at
        from games g join series s using (series_id) left join patch_dates d using (patch)
        where g.status in {USABLE_STATUSES}
        order by 4, g.series_id, g.game_number
        """
    ).fetchall()
    steps: dict[str, list[DraftStep]] = defaultdict(list)
    for game_id, step, slot, typ, team, champ in con.execute(
        "select game_id, step, slot, type, team_id, champion_name from draft_actions order by 1, 2"
    ).fetchall():
        steps[game_id].append(DraftStep(step, slot, typ, team, champ))

    players: dict[tuple[str, str], list[PlayerLine]] = defaultdict(list)
    for game_id, team, *line in con.execute(
        "select game_id, p.team_id, player_id, player_name, nullif(champion, ''), game_role, "
        "gold_15 from player_games p left join player_stats using (game_id, player_id) "
        "order by 1, 2, 3"
    ).fetchall():
        players[(game_id, team)].append(PlayerLine(*line))

    games = []
    for gid, sid, num, started, patch, blue, red, first, winner, ended, released in rows:
        picks: dict[str, list[str]] = {blue: [], red: []}
        bans: dict[str, list[str]] = {blue: [], red: []}
        for s in steps[gid]:
            if s.champion is not None:
                (picks if s.type == "pick" else bans)[s.team_id].append(s.champion)
        games.append(
            GameRecord(
                game_id=gid,
                series_id=sid,
                game_number=num,
                started_at=started,
                patch=patch,
                blue_team=blue,
                red_team=red,
                first_pick_team=first,
                winner=winner,
                picks={t: tuple(c) for t, c in picks.items()},
                bans={t: tuple(c) for t, c in bans.items()},
                ended_at=ended,
                # A few feeds list players that don't match the draft: unusable
                players={
                    t: tuple(players[(gid, t)])
                    for t in (blue, red)
                    if sorted(p.champion or "" for p in players[(gid, t)]) == sorted(picks[t])
                },
                actions=tuple(steps[gid]),
                patch_released=released,
            )
        )
    return _with_end_times(games), steps


def _with_end_times(games: list[GameRecord]) -> list[GameRecord]:
    """Every game gets an end: never before its start or after the series' next game began."""
    starts: dict[str, list[tuple[int, datetime]]] = defaultdict(list)
    for g in games:
        starts[g.series_id].append((g.game_number, g.started_at))
    out = []
    for g in games:
        end = g.ended_at
        if end is None or not g.started_at <= end <= g.started_at + LONGEST:
            end = g.started_at + USUAL_LENGTH
        later = [t for n, t in starts[g.series_id] if n > g.game_number]
        out.append(replace(g, ended_at=max(min([end, *later]), g.started_at)))
    return out


def iter_with_state(
    games: list[GameRecord], config: FeatureConfig | None = None, freeze_at: datetime | None = None
) -> Iterator[tuple[GameRecord, FeatureState]]:
    """Yield each game with the state as it was when the game started: it knows every game that had
    finished by then, and no other. Once the loop ends, the state knows all of them.

    This is the only safe way to build training rows. Games of different leagues overlap, so "every
    earlier game" isn't enough: one that is still being played has no result yet.
    From `freeze_at` on, the state stops learning, like an app whose data isn't refreshed.
    """
    state = FeatureState(config)
    playing: list[tuple[datetime, int, GameRecord]] = []  # by end time

    def learn(until: datetime | None) -> None:
        while playing and (until is None or playing[0][0] <= until):
            state.update(heapq.heappop(playing)[2])

    for i, game in enumerate(games):
        learn(game.started_at)
        yield game, state
        if freeze_at is None or game.started_at < freeze_at:
            heapq.heappush(playing, (game.ended_at or game.started_at, i, game))
    learn(None)


def current_state(games: list[GameRecord], config: FeatureConfig | None = None) -> FeatureState:
    """The state after every game: what the live app knows."""
    state = FeatureState(config)
    for _, state in iter_with_state(games, config):  # noqa: B007
        pass
    return state


@dataclass
class EloReport:
    games: int = 0
    log_loss: float = 0.0
    accuracy: float = 0.0
    baseline_log_loss: float = 0.0  # always predict 50%


def build(con: duckdb.DuckDBPyConnection, config: FeatureConfig | None = None) -> EloReport:
    games, steps = load_games(con)
    game_rows, pick_rows, win_rows = [], [], []
    names = sorted({s.champion for game in steps.values() for s in game if s.champion})
    series_wins: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    report = EloReport()
    ll_sum = acc_sum = 0.0
    state = FeatureState(config)

    # After the loop, `state` includes every game (the generator updates it on its last resume).
    for game, state in iter_with_state(games, config):  # noqa: B007
        now = game.started_at
        blue, red = game.blue_team, game.red_team
        p_blue = state.elo_win_probability(blue, red)
        wins = series_wins[game.series_id]
        blue_win = int(game.winner == blue)
        game_rows.append(
            (
                game.game_id, game.series_id, game.game_number, now, game.patch,
                blue, red, game.first_pick_team, game.winner, blue_win,
                game.first_pick_team == blue,
                state.elo(blue), state.elo(red), state.elo(blue) - state.elo(red), p_blue,
                state.team_games(blue), state.team_games(red),
                wins[blue], wins[red],
                10 * (game.game_number - 1),  # champions locked by hard Fearless so far
            )
        )  # fmt: skip
        lineups = {t: state.lineup(game, t) for t in (blue, red)}
        blocks = GameBlocks(names, state, now, game.patch, lineups, game.patch_released)
        win_rows.append((game.game_id, *win_features(blocks, game)))
        for s in steps[game.game_id]:
            if s.type != "pick" or s.champion is None:
                continue
            opp = game.opponent(s.team_id)
            champ = state.champion(s.champion, now)
            mine = state.team_champion(s.team_id, s.champion, now)
            theirs = state.team_champion(opp, s.champion, now)
            pick_rows.append(
                (
                    game.game_id, s.team_id, "blue" if s.team_id == blue else "red", s.slot,
                    s.step, s.champion, int(game.winner == s.team_id),
                    champ.games, champ.win_rate, champ.presence, champ.ban_rate,
                    mine.games, mine.win_rate, mine.pick_share,
                    theirs.ban_share, theirs.pick_share,
                )
            )  # fmt: skip

        if state.team_games(blue) >= 10 and state.team_games(red) >= 10:
            report.games += 1
            ll_sum += log_loss(p_blue, blue_win)
            acc_sum += int((p_blue > 0.5) == bool(blue_win))
        if game.winner:
            wins[game.winner] += 1

    if report.games:
        report.log_loss = ll_sum / report.games
        report.accuracy = acc_sum / report.games
        report.baseline_log_loss = log_loss(0.5, 1)

    _write(con, game_rows, pick_rows, win_rows, state, games)
    return report


def _write(
    con, game_rows, pick_rows, win_rows, state: FeatureState, games: list[GameRecord]
) -> None:
    now = state.last_update
    champ_rows = []
    for name in sorted(state.champions_seen()):
        c = state.champion(name, now)
        champ_rows.append((name, c.games, c.wins, c.bans, c.win_rate, c.pick_rate, c.ban_rate,
                           c.presence))  # fmt: skip
    teams = sorted({g.blue_team for g in games} | {g.red_team for g in games})
    team_rows = [(t, state.elo(t), state.team_games(t)) for t in teams]
    pool_rows = [
        (t, c, s.games, s.wins, s.bans, s.win_rate, s.pick_share, s.ban_share)
        for t in teams
        for c, s in sorted(state.team_pool(t, now).items())
    ]

    role_rows = [
        (c, r, n, n / sum(by_role.values()))
        for c, by_role in sorted(state.roles.games.items())
        for r, n in sorted(by_role.items(), key=lambda kv: -kv[1])
    ]

    con.execute("begin")
    con.execute(
        """
        create or replace table game_features (
            game_id varchar primary key, series_id varchar, game_number integer,
            started_at timestamptz, patch varchar, blue_team_id varchar, red_team_id varchar,
            first_pick_team_id varchar, winner_team_id varchar, blue_win integer,
            first_pick_is_blue boolean, blue_elo double, red_elo double, elo_diff double,
            elo_blue_win_prob double, blue_games_before integer, red_games_before integer,
            blue_series_wins integer, red_series_wins integer, fearless_locked integer
        );
        create or replace table pick_features (
            game_id varchar, team_id varchar, side varchar, slot varchar, step integer,
            champion varchar, won integer,
            champ_games double, champ_win_rate double, champ_presence double, champ_ban_rate double,
            team_champ_games double, team_champ_win_rate double, team_pick_share double,
            opp_ban_share double, opp_pick_share double,
            primary key (game_id, step)
        );
        create or replace table champion_snapshot (
            champion varchar primary key, games double, wins double, bans double,
            win_rate double, pick_rate double, ban_rate double, presence double
        );
        create or replace table champion_roles (
            champion varchar, role varchar, games double, share double,
            primary key (champion, role)
        );
        create or replace table team_snapshot (
            team_id varchar primary key, elo double, games integer
        );
        create or replace table team_pool_snapshot (
            team_id varchar, champion varchar, games double, wins double, bans double,
            win_rate double, pick_share double, ban_share double,
            primary key (team_id, champion)
        );
        """
    )
    columns = ", ".join(f"{f} double" for f in WIN_FEATURES)
    con.execute(f"create or replace table win_features (game_id varchar primary key, {columns})")
    for table, rows in (
        ("game_features", game_rows),
        ("win_features", win_rows),
        ("pick_features", pick_rows),
        ("champion_snapshot", champ_rows),
        ("champion_roles", role_rows),
        ("team_snapshot", team_rows),
        ("team_pool_snapshot", pool_rows),
    ):
        if rows:
            marks = ", ".join("?" * len(rows[0]))
            con.executemany(f"insert into {table} values ({marks})", rows)
    con.execute("commit")
