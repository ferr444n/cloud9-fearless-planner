from datetime import UTC, datetime, timedelta

import duckdb
import pytest

from fearless.features.build import build, iter_with_state
from fearless.features.state import (
    Decayed,
    FeatureConfig,
    FeatureState,
    GameRecord,
    smoothed,
)
from fearless.ingest.warehouse import SCHEMA

T0 = datetime(2026, 1, 20, 18, 0, tzinfo=UTC)
A, B = "100", "200"


def game(gid, day, winner, picks_a, picks_b, bans_a=(), bans_b=(), series="s1", n=1):
    return GameRecord(
        game_id=gid,
        series_id=series,
        game_number=n,
        started_at=T0 + timedelta(days=day),
        patch="16.1",
        blue_team=A,
        red_team=B,
        first_pick_team=A,
        winner=winner,
        picks={A: tuple(picks_a), B: tuple(picks_b)},
        bans={A: tuple(bans_a), B: tuple(bans_b)},
    )


# --- building blocks ------------------------------------------------------------


def test_decay_halves_after_one_half_life():
    d = Decayed()
    d.add(8.0, T0, half_life_days=10)
    assert d.get(T0 + timedelta(days=10), 10) == pytest.approx(4.0)
    assert d.get(T0 + timedelta(days=20), 10) == pytest.approx(2.0)


def test_smoothing_pulls_small_samples_toward_half():
    assert smoothed(1, 1, prior_games=10) == pytest.approx(6 / 11)
    assert smoothed(0, 0, prior_games=0) == 0.5
    assert smoothed(0, 0, prior_games=10) == 0.5


# --- state updates --------------------------------------------------------------


def test_update_tracks_champions_pools_and_elo():
    s = FeatureState(FeatureConfig(prior_games=0))
    s.update(game("g1", 0, A, ["Azir", "Vi"], ["Ezreal"], bans_a=["Rumble"]))
    azir = s.champion("Azir", T0)
    assert (azir.games, azir.wins, azir.win_rate) == (1.0, 1.0, 1.0)
    assert s.champion("Rumble", T0).ban_rate == 1.0
    assert s.team_champion(A, "Azir", T0).pick_share == 1.0
    assert s.team_champion(A, "Rumble", T0).ban_share == 1.0
    assert s.elo(A) > 1500 > s.elo(B)
    assert s.elo(A) + s.elo(B) == pytest.approx(3000)
    assert set(s.team_pool(A, T0)) == {"Azir", "Vi", "Rumble"}


def test_unknown_champion_and_team_have_neutral_features():
    s = FeatureState()
    c = s.champion("Nobody", T0)
    assert (c.games, c.win_rate, c.presence) == (0.0, 0.5, 0.0)
    assert s.elo_win_probability(A, B) == 0.5
    assert s.champions_seen() == set()


def test_out_of_order_update_is_rejected():
    s = FeatureState()
    s.update(game("g2", 5, A, ["Azir"], ["Vi"]))
    with pytest.raises(ValueError, match="finished"):
        s.update(game("g1", 1, A, ["Azir"], ["Vi"]))


def test_iter_with_state_never_includes_the_current_game():
    games = [game("g1", 0, A, ["Azir"], ["Vi"]), game("g2", 1, B, ["Azir"], ["Vi"])]
    seen = []
    for g, state in iter_with_state(games):
        seen.append((g.game_id, state.games_seen, state.champion("Azir", g.started_at).games))
    one_day_decay = 0.5 ** (1 / FeatureConfig().champion_half_life_days)  # g2 is a day later
    assert seen[0] == ("g1", 0, 0.0)
    assert seen[1][:2] == ("g2", 1)
    assert seen[1][2] == pytest.approx(one_day_decay)


# --- build on a tiny warehouse ----------------------------------------------------


def make_warehouse() -> duckdb.DuckDBPyConnection:
    con = duckdb.connect(":memory:")
    con.execute(SCHEMA)
    con.execute("insert into series values ('s1', 'LEC', 'Playoffs', ?, 3)", [T0])
    for gid, n, winner, champs in (("g1", 1, A, "abcdefghij"), ("g2", 2, B, "klmnopqrst")):
        con.execute(
            "insert into games values (?, 's1', ?, '16.1', ?, ?, ?, ?, ?, null, true, 'ok', null)",
            [gid, n, T0 + timedelta(hours=n), A, B, A, winner],
        )
        # 10 picks: first drafter A takes steps 7, 10, 11, 18, 19; B the rest
        pick_steps = [7, 8, 9, 10, 11, 12, 17, 18, 19, 20]
        a_steps = {7, 10, 11, 18, 19}
        for step, champ in zip(pick_steps, champs, strict=True):
            team = A if step in a_steps else B
            slot = "first" if team == A else "second"
            con.execute(
                "insert into draft_actions values (?, ?, ?, 'pick', ?, ?, ?)",
                [gid, step, slot, team, f"id-{champ}", champ],
            )
    return con


def test_build_writes_as_of_features_and_snapshots():
    con = make_warehouse()
    build(con, FeatureConfig(prior_games=0))

    rows = con.execute(
        "select game_id, blue_elo, blue_series_wins, red_series_wins, fearless_locked "
        "from game_features order by game_number"
    ).fetchall()
    assert rows[0] == ("g1", 1500.0, 0, 0, 0)
    assert rows[1][1] > 1500  # A won game 1
    assert rows[1][2:] == (1, 0, 10)

    # No leakage: game 1's picks see no history at all
    assert con.execute(
        "select max(champ_games), max(team_champ_games) from pick_features where game_id = 'g1'"
    ).fetchone() == (0.0, 0.0)
    assert con.execute("select count(*) from pick_features").fetchone() == (20,)
    assert con.execute("select count(*) from champion_snapshot").fetchone() == (20,)
    assert con.execute("select count(*) from team_snapshot").fetchone() == (2,)
