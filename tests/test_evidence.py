"""Records about players, pairs and bans, and changing who plays. Made-up league, no real data."""

from datetime import datetime

import duckdb
import pytest
from fastapi.testclient import TestClient

from fearless import api
from fearless.draft import Series
from fearless.features.build import current_state
from fearless.features.state import GameRecord, PlayerLine
from fearless.planner.evidence import evidence, pockets
from fearless.planner.predict import PickPredictor, is_test_account, replace_test_accounts
from fearless.planner.roles import ROLES
from league_fixtures import CHAMPS

ALPHA, BETA = ("1", "Alpha"), ("2", "Beta")


@pytest.fixture(scope="module")
def predictor(warehouse, model_path):
    return PickPredictor.from_files(model_path, warehouse)


@pytest.fixture
def client(monkeypatch, predictor):
    def missing():
        raise FileNotFoundError("not trained")

    monkeypatch.setattr(api, "get_scorer", missing)
    monkeypatch.setattr(api, "get_predictor", lambda: predictor)
    return TestClient(api.app)


def test_the_players_record_is_the_plain_count(warehouse, predictor):
    with duckdb.connect(str(warehouse), read_only=True) as con:
        won, games = con.execute(
            "select count(*) filter (g.winner_team_id = p.team_id), count(*) from player_games p "
            "join games g using (game_id) where player_id = '1-TOP' and champion = 'Top0'"
        ).fetchone()
        bans, met = con.execute(
            "select (select count(*) from draft_actions a join games using (game_id) where "
            "a.type = 'ban' and a.team_id = '2' and champion_name = 'Top0' and "
            "'1' in (blue_team_id, red_team_id)), (select count(*) from games where "
            "'1' in (blue_team_id, red_team_id) and '2' in (blue_team_id, red_team_id))"
        ).fetchone()
    found = evidence(predictor.blocks, "Top0", "TOP", ALPHA, BETA)
    assert found.lines[0] == f"p: won {won} of {games} on it since 2026"
    assert f"Beta banned it in {bans} of {met} games against Alpha" in found.lines


def test_pairs_and_lanes_show_how_many_games(predictor):
    state, now = predictor.state, predictor.blocks.now
    key = ("with", "BOT", "SUPPORT", "Support0")
    games = state.synergy.games.row(key, now)
    champion = max((c for c, r in CHAMPS.items() if r == "BOT"),
                   key=lambda c: games[state.columns[c]])  # fmt: skip
    n = int(games[state.columns[champion]])
    assert n >= 5
    lines = evidence(predictor.blocks, champion, "BOT", ALPHA, BETA, mates=("Support0",)).lines
    assert any(x.startswith("With Support0: won") and f"of {n}" in x for x in lines)


def test_a_rare_favourite_is_a_pocket_pick(predictor):
    """Player 1-TOP gets a champion nobody else plays."""
    state, now = predictor.state, predictor.blocks.now
    player = state.player
    column = state.columns["Top9"]
    for table in (player.games, player.wins, player.recent):
        table.add("pocket-top", column, 6.0, now)
        table.add("pocket-top", state.columns["Top0"], 8.0, now)
    player.names["pocket-top"] = "Pocket"
    blocks = predictor.blocks_for({"2": player.lineups["2"] | {"TOP": "pocket-top"}})
    presence = blocks.presence[blocks.where["Top9"]]
    blocks.presence[blocks.where["Top9"]] = 0.02
    found = pockets(blocks, "2", frozenset(CHAMPS))
    assert found[0].champion == "Top9"
    assert (found[0].player, found[0].won, found[0].games) == ("Pocket", 6, 6)
    assert evidence(blocks, "Top9", "TOP", BETA, ALPHA).pocket
    assert pockets(blocks, "2", frozenset(CHAMPS) - {"Top9"}) == []  # banned or locked
    blocks.presence[blocks.where["Top9"]] = presence


def test_changing_a_player_changes_the_prediction(predictor):
    s = Series("Alpha", "Beta", best_of=3).start_game("Alpha")
    for c in ["Top0", "Top1", "Jungle0", "Mid0", "Bot0", "Support0", "Mid1"]:
        s = s.act(c)
    usual = predictor.predict(s, "Beta", limit=50)
    other = predictor.lineups({"Beta": {r: f"3-{r}" for r in ROLES}})
    assert other["2"]["TOP"] == "3-TOP"
    changed = predictor.predict(s, "Beta", limit=50, lineups=other)
    assert [o.probability for o in usual.options] != [o.probability for o in changed.options]


def test_the_board_lists_the_lineup_and_takes_changes(client):
    sid = client.post("/series", json={"team_a": "Alpha", "team_b": "Beta"}).json()["id"]
    client.post(f"/series/{sid}/games", json={"blue_team": "Alpha"})

    def board():
        return client.get(f"/series/{sid}/board").json()

    before = board()
    assert before["lineups"]["teams"]["Beta"][0] == {"role": "Top", "id": "2-TOP"}
    assert {p["id"] for p in before["lineups"]["players"]["Top"]} == {"1-TOP", "2-TOP", "3-TOP"}
    change = {"team": "Beta", "role": "TOP", "player": "3-TOP", "at": before["version"]}
    url = f"/series/{sid}/lineup"
    assert client.post(url, json=change).status_code == 200
    after = board()
    assert after["lineups"]["teams"]["Beta"][0]["id"] == "3-TOP"
    assert after["lineups"]["teams"]["Alpha"][0]["id"] == "1-TOP"
    assert after["version"] != before["version"]  # so other screens reload
    assert client.get(f"/series/{sid}/version").json()["version"] == after["version"]
    assert client.post(url, json=change).status_code == 409  # decided on the old board
    wrong = {"team": "Beta", "role": "MID", "player": "3-TOP"}
    assert client.post(url, json=wrong).status_code == 422
    assert client.post(url, json=wrong | {"team": "Gamma"}).status_code == 422


def test_a_test_account_is_not_the_current_player():
    """GRID recorded one series of a real player under "LECTest1"."""
    names = ("Solo", "Jungler", "Midlaner", "Carry", "Helper")

    def game(day, top):
        players = tuple(
            PlayerLine(n, n, f"C{i}", r)
            for i, (n, r) in enumerate(zip((top, *names[1:]), ROLES, strict=True))
        )
        return GameRecord(
            f"g{day}", f"s{day}", 1, datetime(2026, 1, 1 + day), "16.1", "a", "b", "a", "a",
            {"a": tuple(p.champion for p in players)}, {}, players={"a": players},
        )  # fmt: skip

    games = [*(game(d, "Solo") for d in range(3)), *(game(d, "LECTest1") for d in (3, 4))]
    state = current_state(games)
    assert state.player.lineups["a"]["TOP"] == "LECTest1"
    replace_test_accounts(state, games)
    assert state.player.lineups["a"] == dict(zip(ROLES, names, strict=True))
    assert not any(is_test_account(n) for n in ("Contest", "Tester", "Faker", "113"))
