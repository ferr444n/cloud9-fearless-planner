import pytest
from fastapi.testclient import TestClient

from fearless import api
from fearless.planner.roles import RoleModel
from fearless.planner.scorer import NOTE, DraftScorer, ScorerWeights, Snapshot

WEIGHTS = ScorerWeights(
    weights={
        "champ_win_rate_diff": 1.7,
        "champ_presence_diff": -1.0,
        "team_champ_win_rate_diff": 1.9,
        "opp_ban_share_diff": 1.3,
        "comfort_diff": 0.05,
        "new_picks_diff": -0.01,
    },
    blue_side_log_odds=0.12,
    meta={},
)


def make_scorer() -> DraftScorer:
    snap = Snapshot(
        team_ids={"C9": "1", "TL": "2"},
        elo={"1": 1600.0, "2": 1500.0},
        champions={
            "Azir": (0.55, 0.2),
            "Vi": (0.50, 0.2),
            "Yuumi": (0.42, 0.2),
            "Ezreal": (0.5, 0.2),
        },
        pools={
            ("1", "Azir"): (6.0, 0.65, 0.0),  # C9 comfort pick, wins with it
            ("2", "Vi"): (0.0, 0.5, 0.6),  # TL often bans Vi
        },
    )
    return DraftScorer(WEIGHTS, snap)


def test_comfort_and_strength_rank_above_weak_unfamiliar_pick():
    r = make_scorer().rank("C9", "TL", {"Azir", "Vi", "Yuumi", "Ezreal"}, limit=10)
    names = [o.champion for o in r.options]
    assert names[0] == "Azir"
    assert names[-1] == "Yuumi"
    assert "team comfort" in r.options[0].reasons


def test_effects_are_relative_to_an_average_option_and_small():
    r = make_scorer().rank("C9", "TL", {"Azir", "Vi", "Yuumi", "Ezreal"}, limit=10)
    points = [o.win_points for o in r.options]
    assert min(points) < 0 < max(points)
    assert max(abs(p) for p in points) < 10  # a few points, not dozens
    for o in r.options:  # reasons add up to roughly the headline number (linearized)
        assert sum(o.reasons.values()) == pytest.approx(o.win_points, abs=0.3)
    assert r.note == NOTE


def test_base_probability_uses_elo_and_side():
    s = make_scorer()
    neutral = s.rank("C9", "TL", {"Azir"}).base_win_probability
    blue = s.rank("C9", "TL", {"Azir"}, side="blue").base_win_probability
    red = s.rank("C9", "TL", {"Azir"}, side="red").base_win_probability
    assert red < neutral < blue
    assert neutral == pytest.approx(1 / (1 + 10 ** (-100 / 400)), abs=1e-3)


def test_unknown_teams_get_neutral_features():
    r = make_scorer().rank("Nobody", "Someone", {"Azir", "Yuumi"})
    assert r.known_teams is False
    assert r.base_win_probability == 0.5


def test_limit_and_empty_candidates():
    s = make_scorer()
    assert len(s.rank("C9", "TL", {"Azir", "Vi", "Yuumi"}, limit=2).options) == 2
    assert s.rank("C9", "TL", set()).options == []


# --- API ------------------------------------------------------------------------


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setattr(api, "get_scorer", make_scorer)
    return TestClient(api.app)


def test_teams_endpoint(client):
    assert client.get("/teams").json() == [{"name": "C9", "elo": 1600}, {"name": "TL", "elo": 1500}]


def test_recommendations_respect_fearless_and_current_draft(client):
    sid = client.post("/series", json={"team_a": "C9", "team_b": "TL", "best_of": 3}).json()["id"]
    client.post(f"/series/{sid}/games", json={"blue_team": "C9"})
    picks = ["b1", "b2", "b3", "b4", "b5", "b6", "Azir"] + [f"x{i}" for i in range(13)]
    for champ in picks:  # C9 picks Azir at step 7 (first pick)
        client.post(f"/series/{sid}/actions", json={"champion": champ})
    client.post(f"/series/{sid}/result", json={"winner": "C9"})
    client.post(f"/series/{sid}/games", json={"blue_team": "TL"})
    client.post(f"/series/{sid}/actions", json={"champion": "Yuumi"})  # TL bans Yuumi in game 2

    r = client.get(f"/series/{sid}/recommendations", params={"team": "C9"}).json()
    names = {o["champion"] for o in r["options"]}
    assert "Azir" not in names  # locked by hard Fearless
    assert "Yuumi" not in names  # banned in the current game
    assert names == {"Vi", "Ezreal"}
    assert r["opponent"] == "TL"
    assert r["note"] == NOTE


def test_recommendations_unknown_team_is_422(client):
    sid = client.post("/series", json={"team_a": "C9", "team_b": "TL"}).json()["id"]
    assert client.get(f"/series/{sid}/recommendations", params={"team": "G2"}).status_code == 422


def test_recommendations_without_scorer_is_503(monkeypatch):
    def missing():
        raise FileNotFoundError("no scorer")

    monkeypatch.setattr(api, "get_scorer", missing)
    c = TestClient(api.app)
    sid = c.post("/series", json={"team_a": "C9", "team_b": "TL"}).json()["id"]
    r = c.get(f"/series/{sid}/recommendations", params={"team": "C9"})
    assert r.status_code == 503
    assert "fearless-train-win" in r.json()["detail"]


ROLE_GAMES = {
    "Azir": {"MID": 100},
    "Vi": {"JUNGLE": 100},
    "Yuumi": {"SUPPORT": 100},
    "Ezreal": {"BOT": 100},
}


def make_scorer_with_roles() -> DraftScorer:
    s = make_scorer()
    s.snapshot.roles = RoleModel(ROLE_GAMES)
    return s


def test_roles_filter_candidates_and_are_reported():
    r = make_scorer_with_roles().rank(
        "C9", "TL", {"Vi", "Yuumi", "Ezreal"}, picked=["Azir"], limit=10
    )
    assert r.team_roles == {"Azir": "MID"}
    assert r.open_roles == ["TOP", "JUNGLE", "BOT", "SUPPORT"]
    assert {o.champion: o.role for o in r.options} == {
        "Vi": "JUNGLE", "Yuumi": "SUPPORT", "Ezreal": "BOT"
    }  # fmt: skip
    r = make_scorer_with_roles().rank("C9", "TL", {"Vi", "Yuumi"}, picked=["Azir"], role="JUNGLE")
    assert [o.champion for o in r.options] == ["Vi"]


def test_filled_role_is_not_suggested_again():
    r = make_scorer_with_roles().rank("C9", "TL", {"Azir", "Vi"}, picked=["Yuumi"])
    assert "Yuumi" not in {o.champion for o in r.options}
    r = make_scorer_with_roles().rank("C9", "TL", {"Vi"}, picked=["Ezreal"], role="BOT")
    assert r.options == []


@pytest.fixture
def role_client(monkeypatch):
    monkeypatch.setattr(api, "get_scorer", make_scorer_with_roles)
    return TestClient(api.app)


def test_recommendations_use_the_current_picks_for_roles(role_client):
    c = role_client
    sid = c.post("/series", json={"team_a": "C9", "team_b": "TL", "best_of": 3}).json()["id"]
    c.post(f"/series/{sid}/games", json={"blue_team": "C9"})
    for champ in ["b1", "b2", "b3", "b4", "b5", "b6", "Azir"]:  # C9 first-picks Azir
        c.post(f"/series/{sid}/actions", json={"champion": champ})
    r = c.get(f"/series/{sid}/recommendations", params={"team": "C9"}).json()
    assert r["team_roles"] == {"Azir": "MID"}
    assert "MID" not in r["open_roles"]
    assert {o["role"] for o in r["options"]} <= set(r["open_roles"])
    r = c.get(f"/series/{sid}/recommendations", params={"team": "C9", "role": "SUPPORT"}).json()
    assert [o["champion"] for o in r["options"]] == ["Yuumi"]
    bad = c.get(f"/series/{sid}/recommendations", params={"team": "C9", "role": "ADC"})
    assert bad.status_code == 422


def test_option_reports_a_flex_pick_moving_role():
    s = make_scorer()
    s.snapshot.roles = RoleModel({**ROLE_GAMES, "Poppy": {"SUPPORT": 55, "JUNGLE": 45}})
    r = s.rank("C9", "TL", {"Yuumi", "Vi"}, picked=["Poppy"])
    assert r.team_roles == {"Poppy": "SUPPORT"}
    by_name = {o.champion: o for o in r.options}
    assert by_name["Yuumi"].moves == {"Poppy": "JUNGLE"}
    assert by_name["Vi"].moves == {}
