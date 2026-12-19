"""Coach pages, used the way a browser without JavaScript uses them: links and form posts."""

import re
from pathlib import Path

import duckdb
import pytest
from fastapi.testclient import TestClient

import fearless.web
from fearless import api
from fearless.planner.predict import PickPredictor
from fearless.planner.scorer import DraftScorer, ScorerWeights, Snapshot
from fearless.web.board import find_champion
from league_fixtures import CHAMPS

WEIGHTS = {"champ_win_rate_diff": 1.7, "team_champ_win_rate_diff": 1.9, "comfort_diff": 0.05}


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
    """Fills in the forms on the current page, like a browser would."""

    def __init__(self, client, team="Alpha", opponent="Beta", best_of=3):
        self.client = client
        form = {"team": team, "opponent": opponent, "best_of": best_of}
        self.page = client.post("/board", data=form)
        self.url = str(self.page.url).split("?")[0]

    @property
    def at(self) -> str:
        return re.search(r'name="at" value="([^"]+)"', self.page.text).group(1)

    def post(self, action: str, at: str | None = None, **form):
        data = {"at": at or self.at, **form}
        self.page = self.client.post(f"{self.url}/{action}?us=a", data=data)
        return self.page

    def heading(self) -> str:
        return re.search(r"<h1>(.*?)</h1>", self.page.text).group(1)

    def section(self, name: str) -> str:
        found = re.search(rf'<section class="panel {name}.*?</section>', self.page.text, re.S)
        return found.group(0) if found else ""

    def play(self, champions):
        for c in champions:
            assert self.post("act", champion=c).status_code == 200


FULL_DRAFT = [f"{r}{i}" for i in range(4) for r in ("Top", "Jungle", "Mid", "Bot", "Support")]


def test_pages_have_no_javascript(client):
    coach = Coach(client)
    coach.post("game", blue="a", first="a")
    for page in (client.get("/"), coach.page):
        assert "<script" not in page.text.lower()
        assert not re.search(r"\son\w+=|javascript:", page.text, re.I)
        assert "style=" not in page.text
        csp = page.headers["content-security-policy"]
        assert csp.startswith("default-src 'none'") and "script-src" not in csp
    assert not list(Path(fearless.web.__file__).parent.rglob("*.js"))


def test_a_whole_series_through_the_forms(client):
    coach = Coach(client)
    assert coach.heading() == "Set up game 1"
    coach.post("game", blue="b", first="a")  # First Selection: red side drafts first
    assert coach.heading() == "Alpha bans"
    assert "Red side, drafts first" in coach.page.text
    coach.play(FULL_DRAFT)
    assert coach.heading() == "Who won game 1?"
    coach.post("result", winner="a")
    assert "Locked by Fearless" in coach.page.text
    coach.post("game", blue="a", first="b")
    assert coach.heading() == "Beta bans"
    offered = set(re.findall(r'name="champion" value="(\w+)"', coach.page.text))
    assert "Top0" in offered  # only banned in game 1
    assert "Mid1" not in offered  # picked in game 1 (step 8)
    coach.play(["Top0"] + [c for c in CHAMPS if c.endswith(("5", "6", "7", "8", "9"))][:19])
    coach.post("result", winner="a")
    assert coach.heading() == "Alpha won the series"


def test_suggestions_are_buttons_only_for_the_team_on_the_clock(client):
    coach = Coach(client)
    coach.post("game", blue="a", first="a")
    assert "Worth banning" in coach.section("ours")
    assert "<button" in coach.section("ours")
    assert "<button" not in coach.section("theirs")
    coach.play(["Top0"])
    assert "<button" not in coach.section("ours")
    assert "<button" in coach.section("theirs")


def test_ban_ideas_only_include_champions_that_help_the_opponent(client):
    coach = Coach(client)
    coach.post("game", blue="a", first="a")
    points = re.findall(r'class="points">(.)', coach.section("ours"))
    assert points
    assert set(points) == {"+"}


def test_stale_page_or_double_click_changes_nothing(client):
    coach = Coach(client)
    coach.post("game", blue="a", first="a")
    old = coach.at
    coach.play(["Top0"])
    again = coach.post("act", at=old, champion="Top1")
    assert again.status_code == 409
    assert "nothing was changed" in again.text
    assert coach.heading() == "Beta bans"  # still step 2


def test_typed_names_errors_skip_and_undo(client):
    coach = Coach(client)
    coach.post("game", blue="a", first="a")
    assert coach.post("act", champion="nobody").status_code == 422
    assert "No single champion matches" in coach.page.text
    assert coach.post("act", champion="top").status_code == 422  # fits ten champions
    assert coach.post("act", champion=" TOP 0 ").status_code == 200
    assert "Top0 is already banned or picked" in coach.post("act", champion="top0").text
    coach.post("act", skip="true")
    assert "No ban</span>" in coach.page.text
    coach.post("undo")
    assert coach.heading() == "Beta bans"


def test_find_champion():
    names = ["Kai'Sa", "Jarvan IV", "Vi", "Viktor", "Rell", "Renekton"]
    assert find_champion("kaisa", names) == "Kai'Sa"
    assert find_champion("jarvan", names) == "Jarvan IV"
    assert find_champion("vi", names) == "Vi"  # an exact name beats a longer one
    assert find_champion("re", names) is None
    assert find_champion("'", names) is None


def test_team_choice_is_checked(client):
    for team, opponent in (("Alpha", "Alpha"), ("Alpha", ""), ("Alpha", "Nobody")):
        page = client.post("/board", data={"team": team, "opponent": opponent})
        assert page.status_code == 422
        assert 'role="alert"' in page.text


def test_missing_series_shows_the_home_page(client):
    for page in (client.get("/board/nope"), client.post("/board/nope/undo", data={"at": "0"})):
        assert page.status_code == 404
        assert "That series is gone" in page.text


def test_board_works_without_models_and_escapes_names(untrained):
    coach = Coach(untrained, team="<b>Us</b>", opponent="Them")
    assert "<b>Us</b>" not in coach.page.text.replace("<b>&lt;", "")
    assert "&lt;b&gt;Us" in coach.page.text
    coach.post("game", blue="a", first="a")
    assert "Train it first" in coach.page.text
    coach.play(FULL_DRAFT)
    assert coach.heading() == "Who won game 1?"


def test_no_warehouse_at_all(monkeypatch, tmp_path, model_path):
    """The real loaders, with weights but no warehouse: pages work, the API explains itself."""
    monkeypatch.setenv("FEARLESS_WAREHOUSE", str(tmp_path / "none.duckdb"))
    monkeypatch.setenv("FEARLESS_PICK_MODEL", str(model_path))
    monkeypatch.setenv("FEARLESS_SCORER", str(model_path))
    api.get_scorer.cache_clear()
    api.get_predictor.cache_clear()
    client = TestClient(api.app)
    assert client.get("/").status_code == 200
    assert client.get("/teams").status_code == 503
    coach = Coach(client)
    coach.post("game", blue="a", first="a")
    series_id = coach.url.rsplit("/", 1)[1]
    answer = client.get(f"/series/{series_id}/predictions", params={"team": "Beta"})
    assert answer.status_code == 503
