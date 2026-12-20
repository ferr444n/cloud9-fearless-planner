"""Write ingested drafts to a local DuckDB warehouse.

Every run rebuilds the tables from scratch, so ingestion is idempotent.
The warehouse contains licensed data: it lives under `data/` and is never committed.
"""

from __future__ import annotations

from pathlib import Path

import duckdb

from fearless.draft import DRAFT_ORDER
from fearless.ingest.drafts import SeriesDrafts
from fearless.ingest.roles import PlayerRole
from fearless.ingest.stats import FeedStats

SCHEMA = """
create or replace table series (
    series_id varchar primary key,
    event varchar,
    stage varchar,
    scheduled_start timestamptz,
    best_of integer
);
create or replace table games (
    game_id varchar primary key,
    series_id varchar,
    game_number integer,
    patch varchar,
    started_at timestamptz,
    blue_team_id varchar,
    red_team_id varchar,
    first_pick_team_id varchar,
    winner_team_id varchar,
    ended_at timestamptz,   -- null if the feed doesn't say
    grid_valid boolean,
    status varchar,
    error varchar
);
create or replace table draft_actions (
    game_id varchar,
    step integer,          -- 1..20
    slot varchar,          -- first | second
    type varchar,          -- ban | pick
    team_id varchar,
    champion_id varchar,   -- null = skipped ban
    champion_name varchar,
    primary key (game_id, step)
);
create or replace table teams (team_id varchar primary key, name varchar);
create or replace table champions (champion_id varchar primary key, name varchar);
create or replace table player_games (
    game_id varchar,
    team_id varchar,
    player_id varchar,
    player_name varchar,
    champion varchar,
    role varchar,          -- TOP | JUNGLE | MID | BOT | SUPPORT; inferred (see ingest/roles.py)
    game_role varchar,     -- this game's own guess from map positions
    role_source varchar,   -- player (usual role) | game | unknown
    primary key (game_id, player_id)
);
create or replace table player_stats (
    game_id varchar,
    team_id varchar,
    player_id varchar,
    kills integer, deaths integer, assists integer, cs integer,
    damage double, vision double, gold double,
    gold_15 double,        -- gold earned at 15:00 on the game clock; null if it ended earlier
    cs_15 double,          -- interpolated between snapshots: approximate
    primary key (game_id, player_id)
);
create or replace table patch_dates (patch varchar primary key, released_at timestamptz);
"""

# Share of each champion's games in each role, over all games with a known role.
CHAMPION_ROLES = """
create or replace table champion_roles as
select champion, role, count(*) as games,
       count(*) / sum(count(*)) over (partition by champion) as share
from player_games
where role is not null and champion is not null
group by champion, role
order by champion, games desc
"""


def write(
    path: Path,
    series_index: list[dict[str, str]],
    drafts: list[SeriesDrafts],
    teams: list[tuple[str, str]],
    champions: list[tuple[str, str]],
    players: list[PlayerRole] = (),
    stats: list[FeedStats] = (),
    dates: dict[str, str] | None = None,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    best_of = {d.series_id: d.best_of for d in drafts}
    series_rows = [
        (
            s["series_id"],
            s["event"],
            s["stage"],
            s["scheduled_start"] or None,
            best_of.get(s["series_id"]),
        )
        for s in series_index
    ]
    ended = {gid: at for s in stats for gid, at in s.ended.items()}
    game_rows, action_rows = [], []
    for d in drafts:
        for g in d.games:
            m = g.meta
            game_rows.append(
                (
                    m.game_id,
                    m.series_id,
                    m.game_number,
                    m.patch,
                    m.started_at,
                    m.blue_team_id,
                    m.red_team_id,
                    g.first_pick_team_id,
                    m.winner_team_id,
                    ended.get(m.game_id),
                    m.valid,
                    g.status.value,
                    g.error,
                )
            )
            if not g.steps:
                continue
            second = m.red_team_id if g.first_pick_team_id == m.blue_team_id else m.blue_team_id
            for i, ((slot, action_type), step) in enumerate(zip(DRAFT_ORDER, g.steps, strict=True)):
                team = g.first_pick_team_id if slot.value == "first" else second
                action_rows.append(
                    (
                        m.game_id,
                        i + 1,
                        slot.value,
                        action_type.value,
                        team,
                        step.champion_id if step else None,
                        step.champion_name if step else None,
                    )
                )

    with duckdb.connect(str(path)) as con:
        con.execute("begin")
        con.execute(SCHEMA)
        _insert(con, "series", series_rows)
        _insert(con, "games", game_rows)
        _insert(con, "draft_actions", action_rows)
        _insert(con, "teams", teams)
        _insert(con, "champions", champions)
        _insert(
            con,
            "player_games",
            [
                (
                    p.game_id,
                    p.team_id,
                    p.player_id,
                    p.player_name,
                    p.champion,
                    p.role,
                    p.game_role,
                    p.source,
                )  # fmt: skip
                for p in players
            ],
        )
        _insert(
            con,
            "player_stats",
            [
                (p.game_id, p.team_id, p.player_id, p.kills, p.deaths, p.assists, p.cs,
                 p.damage, p.vision, p.gold, p.gold_15, p.cs_15)
                for s in stats
                for p in s.players
            ],
        )  # fmt: skip
        _insert(con, "patch_dates", sorted((dates or {}).items()))
        con.execute(CHAMPION_ROLES)
        con.execute("commit")


def _insert(con: duckdb.DuckDBPyConnection, table: str, rows: list[tuple]) -> None:
    """Bulk insert: one list per column, expanded with unnest (executemany is row by row)."""
    if not rows:
        return
    columns = [list(col) for col in zip(*rows, strict=True)]
    selects = ", ".join(f"unnest(${i + 1})" for i in range(len(columns)))
    con.execute(f"insert into {table} select {selects}", columns)
