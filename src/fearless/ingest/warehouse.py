"""Write ingested drafts to a local DuckDB warehouse.

Every run rebuilds the tables from scratch, so ingestion is idempotent.
The warehouse contains licensed data: it lives under `data/` and is never committed.
"""

from __future__ import annotations

from pathlib import Path

import duckdb

from fearless.draft import DRAFT_ORDER
from fearless.ingest.drafts import SeriesDrafts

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
"""


def write(
    path: Path,
    series_index: list[dict[str, str]],
    drafts: list[SeriesDrafts],
    teams: list[tuple[str, str]],
    champions: list[tuple[str, str]],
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
        con.execute("commit")


def _insert(con: duckdb.DuckDBPyConnection, table: str, rows: list[tuple]) -> None:
    if not rows:
        return
    placeholders = ", ".join("?" * len(rows[0]))
    con.executemany(f"insert into {table} values ({placeholders})", rows)
