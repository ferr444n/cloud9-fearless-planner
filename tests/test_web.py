"""The coach board's data, and serving the app and its images."""

import json
from dataclasses import asdict

import duckdb
import pytest
from fastapi.testclient import TestClient

from fearless import api
from fearless.assets import image_key
from fearless.patches import Change
from fearless.planner.predict import PickPredictor
from fearless.planner.scorer import DraftScorer, ScorerWeights, Snapshot
from league_fixtures import CHAMPS

WEIGHTS = {"champ_win_rate_diff": 1.7, "team_champ_win_rate_diff": 1.9, "comfort_diff": 0.05}


@pytest.fixture(autouse=True)
def no_local_files(monkeypatch, tmp_path):
    """Never read the real patch notes or draft check on this computer."""
    monkeypatch.setenv("FEARLESS_PATCHES", str(tmp_path / "changes.json"))
    monkeypatch.setenv("FEARLESS_DRAFT_CHECK", str(tmp_path / "none.json"))


@pytest.fixture
def client(monkeypatch, warehouse, model_path):
    with duckdb.connect(str(warehouse), read_only=True) as con:
        scorer = DraftScorer(ScorerWeights(WEIGHTS, 0.12, {}), Snapshot.load(con))
    predictor = PickPredictor.from_files(model_path, warehouse)
    monkeypatch.setattr(api, "get_scorer", lambda: scorer)
    monkeypatch.setattr(api, "get_predictor", lambda: predictor)
    return TestClient(api.app)


@pytest.fixture
def untrained(monkeypatch):
    def missing():
        raise FileNotFoundError("not trained")

    monkeypatch.setattr(api, "get_scorer", missing)
    monkeypatch.setattr(api, "get_predictor", missing)
    return TestClient(api.app)


class Coach:
    """Does what the web app does: send an action with the board's version, then reload."""

    def __init__(self, client, team="Alpha", opponent="Beta", best_of=3):
        self.client = client
        body = {"team_a": team, "team_b": opponent, "best_of": best_of}
        self.id = client.post("/series", json=body).json()["id"]
        self.load()

    def load(self, us="a"):
        self.board = self.client.get(f"/series/{self.id}/board", params={"us": us}).json()
        return self.board

    def do(self, path, at=None, **body):
        answer = self.client.post(
            f"/series/{self.id}/{path}", json={"at": at or self.board["version"], **body}
        )
        self.load()
        return answer

    def start(self, blue="Alpha", first="Alpha"):
        assert self.do("games", blue_team=blue, first_pick_team=first).status_code == 200

    def play(self, champions):
        for c in champions:
            assert self.do("actions", champion=c).status_code == 200


FULL_DRAFT = [f"{r}{i}" for i in range(4) for r in ("Top", "Jungle", "Mid", "Bot", "Support")]


def states(board):
    return {c["name"]: c["state"] for c in board["champions"]}


def test_a_whole_series(client):
    coach = Coach(client)
    assert (coach.board["status"], coach.board["game_number"]) == ("setup", 1)
    assert not coach.board["can_undo"]
    coach.start(blue="Beta", first="Alpha")  # First Selection: red side drafts first
    assert coach.board["turn"] == {"team": "Alpha", "kind": "ban", "step": 1}
    assert coach.board["cells"][0]["side"] == "red"
    coach.play(FULL_DRAFT)
    assert coach.board["status"] == "result"
    coach.do("result", winner="Alpha")
    assert (coach.board["status"], coach.board["score"]) == ("setup", [1, 0])
    assert len(coach.board["past"][0]["ours"]) == len(coach.board["past"][0]["theirs"]) == 5
    coach.start(first="Beta")
    assert states(coach.board)["Top0"] == "open"  # only banned in game 1
    assert states(coach.board)["Mid1"] == "locked"  # picked in game 1 (step 8)
    coach.play(["Top0"] + [c for c in CHAMPS if c.endswith(("5", "6", "7", "8", "9"))][:19])
    coach.do("result", winner="Alpha")
    assert (coach.board["status"], coach.board["winner"]) == ("over", "Alpha")


def test_each_team_sees_its_own_side(client):
    coach = Coach(client)
    coach.start()
    ours, theirs = coach.load("a"), coach.load("b")
    assert (ours["us"], ours["them"]) == (theirs["them"], theirs["us"]) == ("Alpha", "Beta")
    for when in ("before", "now"):
        both = ours["win_chance"][when] + theirs["win_chance"][when]
        assert both == pytest.approx(100, abs=0.11)  # rounding


def test_win_chance_moves_by_the_points_of_the_suggestion(client):
    coach = Coach(client)
    coach.start()
    coach.play(FULL_DRAFT[:6])
    assert coach.board["win_chance"]["now"] == coach.board["win_chance"]["before"]  # only bans
    best = coach.board["ours"]["rows"][0]
    before = coach.board["win_chance"]["now"]
    coach.play([best["champion"]])
    assert coach.board["win_chance"]["now"] - before == pytest.approx(best["points"], abs=0.11)
    assert coach.board["cells"][6]["points"] == pytest.approx(best["points"], abs=0.06)


def test_reasons_add_up_and_quote_real_records(client, warehouse):
    coach = Coach(client)
    coach.start()
    coach.play(FULL_DRAFT[:6])
    with duckdb.connect(str(warehouse), read_only=True) as con:
        records = con.execute(
            "select champion, count(*) filter (won), count(*) from pick_features p "
            "join teams t using (team_id) join game_features g using (game_id) "
            "where t.name = 'Alpha' and year(g.started_at) = "
            "(select year(max(started_at)) from game_features) group by 1"
        ).fetchall()
    records = {c: (won, games) for c, won, games in records}
    checked = 0
    for row in coach.board["ours"]["rows"]:
        assert sum(f["points"] for f in row["why"]) == pytest.approx(row["points"], abs=0.35)
        for fact in row["why"]:
            if fact["text"].startswith("Alpha won"):
                won, games = records[row["champion"]]
                assert fact["text"].startswith(f"Alpha won {won} of {games} with it")
                checked += 1
    assert checked


def test_board_warns_when_the_game_moved_on(client, monkeypatch, tmp_path):
    coach = Coach(client)
    coach.start()
    assert coach.board["data"]["patch"] == "16.1"
    assert coach.board["data"]["behind"] is None
    likely = coach.board["theirs"]["rows"][0]["champion"]
    changes = {"16.2": {likely: [asdict(Change("Q", "Damage", "10", "20", 1))]}}
    (tmp_path / "changes.json").write_text(json.dumps(changes))  # no restart needed
    newer = coach.load()
    assert newer["data"]["behind"] == "16.2"
    assert newer["theirs"]["rows"][0]["news"]["word"] == "buffed"


def test_board_says_how_the_win_chance_did_on_past_games(client, monkeypatch, tmp_path):
    path = tmp_path / "check.json"
    monkeypatch.setenv("FEARLESS_DRAFT_CHECK", str(path))
    coach = Coach(client)
    assert coach.board["check"] is None
    for low, proven in ((-0.003, False), (0.001, True)):
        path.write_text(json.dumps({"games": 100, "log_loss_gain_95": [low, 0.01]}))
        assert coach.load()["check"] == {"games": 100, "proven": proven}


def test_suggestions_are_clickable_only_for_the_team_on_the_clock(client):
    coach = Coach(client)
    coach.start()
    assert coach.board["ours"]["title"] == "Worth banning"
    assert coach.board["ours"]["clickable"] and not coach.board["theirs"]["clickable"]
    coach.play(["Top0"])
    assert not coach.board["ours"]["clickable"] and coach.board["theirs"]["clickable"]


def test_ban_ideas_only_include_champions_that_help_the_opponent(client):
    coach = Coach(client)
    coach.start()
    points = [r["points"] for r in coach.board["ours"]["rows"]]
    assert points and min(points) > 0


def test_stale_screen_or_double_click_changes_nothing(client):
    coach = Coach(client)
    coach.start()
    old = coach.board["version"]
    coach.play(["Top0"])
    again = coach.do("actions", at=old, champion="Top1")
    assert again.status_code == 409
    assert "nothing was changed" in again.json()["detail"]
    assert coach.board["turn"]["step"] == 2


def test_version_tells_a_replaced_pick_from_the_original(client):
    coach = Coach(client)
    coach.start()
    empty = coach.board["version"]
    coach.play(["Top0"])
    first = coach.board["version"]
    coach.do("undo")
    assert coach.board["version"] == empty
    coach.play(["Top1"])
    assert coach.board["version"] != first
    assert client.get(f"/series/{coach.id}/version").json()["version"] == coach.board["version"]


def test_skipped_ban_and_refused_champion(client):
    coach = Coach(client)
    coach.start()
    coach.play(["Top0", None])
    assert coach.board["cells"][1] | {"state": "done", "champion": None} == coach.board["cells"][1]
    answer = coach.do("actions", champion="Top0")
    assert answer.status_code == 422
    assert "already" in answer.json()["detail"]


def test_recent_series_and_missing_series(client):
    coach = Coach(client)
    assert client.get("/series").json()[0]["id"] == coach.id
    for path in ("board", "version"):
        assert client.get(f"/series/nope/{path}").status_code == 404


def test_board_works_without_models(untrained):
    coach = Coach(untrained, team="Us", opponent="Them")
    coach.start("Us", "Us")
    assert "Train it first" in coach.board["ours"]["empty"]
    assert coach.board["champions"] == []  # the app then offers a plain text box
    coach.play(FULL_DRAFT)
    assert coach.board["status"] == "result"


def test_no_warehouse_at_all(monkeypatch, tmp_path, model_path):
    """The real loaders, with weights but no warehouse: the board works, the API explains itself."""
    monkeypatch.setenv("FEARLESS_WAREHOUSE", str(tmp_path / "none.duckdb"))
    monkeypatch.setenv("FEARLESS_PICK_MODEL", str(model_path))
    monkeypatch.setenv("FEARLESS_SCORER", str(model_path))
    api.get_scorer.cache_clear()
    api.get_predictor.cache_clear()
    client = TestClient(api.app)
    assert client.get("/teams").status_code == 503
    coach = Coach(client)
    coach.start()
    assert coach.board["status"] == "draft"
    answer = client.get(f"/series/{coach.id}/predictions", params={"team": "Beta"})
    assert answer.status_code == 503


def test_app_files_are_served_with_a_strict_policy(monkeypatch, tmp_path):
    client = TestClient(api.app)
    monkeypatch.setenv("FEARLESS_WEB", str(tmp_path))
    assert client.get("/").status_code == 503  # not built: says how
    assert "npm run build" in client.get("/").text
    (tmp_path / "static").mkdir()
    (tmp_path / "static" / "app.js").write_text("1")
    (tmp_path / "index.html").write_text("<!doctype html>app")
    for path in ("/", "/board/abc"):
        page = client.get(path)
        assert page.status_code == 200
        policy = page.headers["content-security-policy"]
        assert policy.startswith("default-src 'none'") and "unsafe" not in policy
        assert "http" not in policy
    assert "immutable" in client.get("/static/app.js").headers["cache-control"]
    assert client.get("/static/nope.js").status_code == 404


def test_images_are_served_only_from_their_folder(monkeypatch, tmp_path):
    client = TestClient(api.app)
    monkeypatch.setenv("FEARLESS_IMAGES", str(tmp_path))
    assert client.get("/images").json() == {"champions": {}, "event": {}}
    (tmp_path / "secret.txt").write_text("no")
    (tmp_path / "champions").mkdir()
    (tmp_path / "champions" / "Azir.png").write_bytes(b"image")
    assert client.get("/images/champions/Azir.png").content == b"image"
    for path in ("champions/..%2Fsecret.txt", "champions/.hidden", "other/secret.txt"):
        assert client.get(f"/images/{path}").status_code in (404, 422)


def test_image_key_ignores_how_a_name_is_written():
    assert image_key("Kai'Sa") == image_key("KaiSa") == "kaisa"
    assert image_key("Dr. Mundo") == "drmundo"
