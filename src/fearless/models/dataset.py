"""Per-game training table for the win model, built from the feature tables.

Every column is known before the game starts (features are as-of, see `fearless.features`),
except the label `blue_win`. Draft features are blue minus red, so a positive value favors blue.
"""

from __future__ import annotations

import duckdb
import numpy as np
import pandas as pd

LABEL = "blue_win"

ELO_FEATURES = ["elo_diff"]
DRAFT_FEATURES = [
    "champ_win_rate_diff",  # recent strength of the five champions
    "champ_presence_diff",  # how contested they are (pick + ban rate)
    "comfort_diff",  # how much the team has played them recently (log scale)
    "team_champ_win_rate_diff",  # how the team does with them
    "new_picks_diff",  # champions the team hasn't played recently
    "opp_ban_share_diff",  # how often the opponent bans them: respect, or a weak spot
]
CONTEXT_FEATURES = [
    "first_pick_is_blue",  # First Selection (2026): blue doesn't always draft first
    "game_number",  # later games: more Fearless locks, more unfamiliar picks
]
ALL_FEATURES = ELO_FEATURES + DRAFT_FEATURES + CONTEXT_FEATURES
CHAMPION_PREFIX = (
    "champ::"  # per-champion columns: +1 picked by blue, -1 picked by red, 0 not picked
)

_QUERY = """
with per_team as (
    select game_id, side,
           avg(champ_win_rate) as champ_win_rate,
           avg(champ_presence) as champ_presence,
           sum(ln(1 + team_champ_games)) as comfort,
           avg(team_champ_win_rate) as team_champ_win_rate,
           sum(case when team_champ_games < 0.5 then 1 else 0 end) as new_picks,
           avg(opp_ban_share) as opp_ban_share
    from pick_features
    group by game_id, side
)
select g.game_id, g.series_id, g.started_at, g.patch, g.game_number,
       g.blue_team_id, g.red_team_id, g.blue_win, g.elo_diff,
       cast(g.first_pick_is_blue as integer) as first_pick_is_blue,
       least(g.blue_games_before, g.red_games_before) as min_games_before,
       b.champ_win_rate - r.champ_win_rate as champ_win_rate_diff,
       b.champ_presence - r.champ_presence as champ_presence_diff,
       b.comfort - r.comfort as comfort_diff,
       b.team_champ_win_rate - r.team_champ_win_rate as team_champ_win_rate_diff,
       b.new_picks - r.new_picks as new_picks_diff,
       b.opp_ban_share - r.opp_ban_share as opp_ban_share_diff,
       w.* exclude (game_id)
from game_features g
join per_team b on b.game_id = g.game_id and b.side = 'blue'
join per_team r on r.game_id = g.game_id and r.side = 'red'
join win_features w on w.game_id = g.game_id
where g.winner_team_id is not null
order by g.started_at, g.series_id, g.game_number
"""


def load(con: duckdb.DuckDBPyConnection, champions: bool = True) -> pd.DataFrame:
    df = con.execute(_QUERY).df()
    df["started_at"] = pd.to_datetime(df["started_at"], utc=True)
    df["month"] = df["started_at"].dt.strftime("%Y-%m")
    if champions:
        df = df.join(_champion_matrix(con), on="game_id").fillna(
            {c: 0 for c in champion_columns_of(con)}
        )
    return df


def _champion_matrix(con: duckdb.DuckDBPyConnection) -> pd.DataFrame:
    picks = con.execute("select game_id, side, champion from pick_features").df()
    picks["value"] = np.where(picks["side"] == "blue", 1, -1)
    matrix = picks.pivot_table(
        index="game_id", columns="champion", values="value", aggfunc="sum", fill_value=0
    )
    matrix.columns = [CHAMPION_PREFIX + c for c in matrix.columns]
    return matrix


def champion_columns_of(con: duckdb.DuckDBPyConnection) -> list[str]:
    names = con.execute("select distinct champion from pick_features order by 1").fetchall()
    return [CHAMPION_PREFIX + n for (n,) in names]


def champion_columns(df: pd.DataFrame) -> list[str]:
    return [c for c in df.columns if c.startswith(CHAMPION_PREFIX)]
