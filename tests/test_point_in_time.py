"""No feature may know a game's own result, or anything that hadn't finished when it started."""

import shutil
from dataclasses import replace
from datetime import datetime, timedelta

import duckdb
import numpy as np
import pytest

from fearless.features.build import build, current_state, iter_with_state, load_games
from fearless.features.groups.player import PlayerGroup
from fearless.features.state import GameRecord, PlayerLine
from fearless.models.picks import build_decisions

MIDDLE = "g040"


def everything(path) -> dict[str, np.ndarray]:
    """game id -> every feature of every decision and of the game, one after the other."""
    with duckdb.connect(str(path)) as con:
        build(con)
        out: dict[str, list[np.ndarray]] = {}
        for d in build_decisions(con).values():
            for i, game in enumerate(d.meta["game_id"]):
                out.setdefault(game, []).append(d.x[d.starts[i] : d.starts[i + 1]].ravel())
        for game, *values in con.execute(
            "select w.*, blue_elo, red_elo, blue_games_before, red_games_before "
            "from win_features w join game_features using (game_id)"
        ).fetchall():
            out[game].append(np.array(values))
        for game, *values in con.execute(
            "select game_id, champ_games, champ_win_rate, champ_presence, team_champ_games, "
            "team_champ_win_rate, opp_ban_share from pick_features order by game_id, step"
        ).fetchall():
            out[game].append(np.array(values))
    return {g: np.concatenate(v) for g, v in out.items()}


@pytest.fixture(scope="module")
def original(warehouse, tmp_path_factory):
    return everything(shutil.copy(warehouse, tmp_path_factory.mktemp("pit") / "original.duckdb"))


def changed(warehouse, folder, *statements) -> dict[str, np.ndarray]:
    path = shutil.copy(warehouse, folder / "changed.duckdb")
    with duckdb.connect(str(path)) as con:
        for s in statements:
            con.execute(s)
    return everything(path)


FLIP = (
    "update games set winner_team_id = case when winner_team_id = blue_team_id then red_team_id "
    f"else blue_team_id end where game_id = '{MIDDLE}'"
)
STATS = f"update player_stats set gold_15 = gold_15 * random() where game_id = '{MIDDLE}'"


def test_a_result_only_changes_later_games(warehouse, original, tmp_path):
    after = changed(warehouse, tmp_path, FLIP, STATS)
    assert after.keys() == original.keys()
    for game in original:
        same = np.allclose(original[game], after[game], rtol=1e-6)
        assert same == (game <= MIDDLE), game


def test_features_are_the_same_without_the_later_games(warehouse, original, tmp_path):
    later = f"game_id > '{MIDDLE}'"
    tables = ("games", "draft_actions", "player_games", "player_stats")
    after = changed(warehouse, tmp_path, *(f"delete from {t} where {later}" for t in tables))
    assert set(after) == {g for g in original if g <= MIDDLE}
    for game, values in after.items():
        assert np.allclose(original[game], values, rtol=1e-6), game


def test_a_game_still_being_played_has_no_result_yet(warehouse, tmp_path):
    """g041 starts ten minutes into g040, in another series."""
    overlap = (
        "update games set started_at = (select started_at from games where game_id = 'g040') "
        "+ interval 10 minute, ended_at = (select ended_at from games where game_id = 'g040') "
        "+ interval 10 minute where game_id = 'g041'"
    )
    before = changed(warehouse, tmp_path, overlap)
    after = changed(warehouse, tmp_path, overlap, FLIP)
    assert np.allclose(before["g041"], after["g041"])
    assert not np.allclose(before["g042"], after["g042"])


def test_wrong_end_times_dont_hide_a_game(warehouse, tmp_path):
    path = shutil.copy(warehouse, tmp_path / "w.duckdb")
    with duckdb.connect(str(path)) as con:
        con.execute(
            "update games set ended_at = ended_at + interval 185 day where game_id = 'g010'"
        )
        con.execute("update games set ended_at = null where game_id = 'g011'")
        games, _ = load_games(con)
    for g in games:
        assert g.started_at <= g.ended_at <= g.started_at + timedelta(hours=3)
    seen = {g.game_id: state.games_seen for g, state in iter_with_state(games)}
    assert seen["g012"] == 12


def _game(day: int, team: str, players: list[PlayerLine], won: bool = True) -> GameRecord:
    t = datetime(2026, 1, 1) + timedelta(days=day)
    return GameRecord(f"g{day}", f"s{day}", 1, t, "16.1", team, "other", team,
                      team if won else "other", {team: tuple(p.champion for p in players)}, {},
                      players={team: tuple(players)})  # fmt: skip


def test_comfort_follows_the_player_to_a_new_team():
    roles = ("TOP", "JUNGLE", "MID", "BOT", "SUPPORT")
    old = [PlayerLine(f"p{i}", f"P{i}", f"C{i}", r) for i, r in enumerate(roles)]
    games = [_game(d, "first", old) for d in range(6)]
    state = current_state(games)
    now = games[-1].started_at + timedelta(days=1)
    moved = _game(9, "second", [old[0], *(PlayerLine(f"n{i}", "N", None, None) for i in range(4))])
    lineup = state.lineup(moved, "second")
    assert lineup == {"TOP": "p0"}  # four newcomers: their roles stay unknown
    c = state.player.comfort("p0", "TOP", np.full(256, 0.5), now)
    assert c.games[state.columns["C0"]] == 6


def test_ratings_move_with_the_players():
    roles = ("TOP", "JUNGLE", "MID", "BOT", "SUPPORT")
    a, b = ([PlayerLine(f"{t}{i}", t, f"{t}{i}", r) for i, r in enumerate(roles)] for t in "ab")
    g = _game(0, "first", a)
    both = {"first": tuple(a), "other": tuple(b)}
    picks = {t: tuple(p.champion for p in x) for t, x in both.items()}
    state = current_state([replace(g, players=both, picks=picks)])
    won, lost = ({r: f"{t}{i}" for i, r in enumerate(roles)} for t in "ab")
    assert state.player.elo(won.values()) > 1500 > state.player.elo(lost.values())
    assert state.player.elo([*list(won.values())[1:], "b0"]) < state.player.elo(won.values())


def test_a_single_newcomer_gets_the_role_left_over():
    group = PlayerGroup(180)
    for i, r in enumerate(("TOP", "JUNGLE", "MID", "BOT")):
        group.role_counts[f"p{i}"][r] += 3
    assert group.lineup(("p0", "p1", "p2", "p3", "new"))["SUPPORT"] == "new"


def test_a_lane_swap_is_corrected_once_the_real_roles_show():
    """In the first game, top and bot swapped lanes. Later games tell who plays what."""
    roles = ("TOP", "JUNGLE", "MID", "BOT", "SUPPORT")
    swapped = ("BOT", "JUNGLE", "MID", "TOP", "SUPPORT")

    def line(seen, champions):
        return [PlayerLine(f"p{i}", "P", c, r)
                for i, (r, c) in enumerate(zip(seen, champions, strict=True))]  # fmt: skip

    first = ("KSante", "Vi", "Azir", "Jinx", "Rakan")
    after_one = current_state([_game(0, "a", line(swapped, first))])
    assert set(after_one.roles.games["Jinx"]) == {"TOP"}  # all we could know then
    others = ("Ornn", "Sejuani", "Ahri", "Ezreal", "Leona")
    games = [_game(0, "a", line(swapped, first))]
    games += [_game(d, "a", line(roles, others)) for d in (1, 2)]
    state = current_state(games)
    assert state.roles.games["Jinx"] == {"BOT": 1}
    assert state.roles.games["KSante"] == {"TOP": 1}
    assert (
        state.synergy.games.row(("with", "BOT", "SUPPORT", "Rakan"), games[-1].started_at)[
            state.columns["Jinx"]
        ]
        == 1
    )


def test_small_samples_stay_near_the_average():
    roles = ("TOP", "JUNGLE", "MID", "BOT", "SUPPORT")
    state = current_state([_game(0, "a", [PlayerLine(f"p{i}", "P", f"C{i}", r)
                                          for i, r in enumerate(roles)])])  # fmt: skip
    c = state.player.comfort("p0", "TOP", np.full(256, 0.5), datetime(2026, 1, 2))
    assert 0 < c.win_edge[state.columns["C0"]] < 0.06  # 1-0 is not a 100% win rate
