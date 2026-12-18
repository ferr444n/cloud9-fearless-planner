from fastapi.testclient import TestClient

from fearless.api import app

client = TestClient(app)


def test_health():
    assert client.get("/health").json() == {"status": "ok"}


def test_full_game_flow_and_fearless_lock():
    s = client.post("/series", json={"team_a": "C9", "team_b": "TL", "best_of": 3}).json()
    sid = s["id"]
    client.post(f"/series/{sid}/games", json={"blue_team": "C9"})
    for i in range(20):
        r = client.post(f"/series/{sid}/actions", json={"champion": f"c{i:02d}"})
        assert r.status_code == 200
    s = client.post(f"/series/{sid}/result", json={"winner": "C9"}).json()
    assert s["score"] == {"C9": 1, "TL": 0}
    assert "c06" in s["locked"]["TL"]  # C9's first pick, locked for both teams in hard mode

    client.post(f"/series/{sid}/games", json={"blue_team": "TL"})
    for _ in range(6):
        client.post(f"/series/{sid}/actions", json={"champion": None})
    r = client.post(f"/series/{sid}/actions", json={"champion": "c06"})
    assert r.status_code == 422
    assert "locked" in r.json()["detail"]


def test_unknown_series_is_404():
    assert client.get("/series/nope").status_code == 404


def test_invalid_series_is_422():
    r = client.post("/series", json={"team_a": "C9", "team_b": "C9"})
    assert r.status_code == 422


def test_first_selection_via_api():
    sid = client.post("/series", json={"team_a": "C9", "team_b": "TL"}).json()["id"]
    s = client.post(
        f"/series/{sid}/games", json={"blue_team": "C9", "first_pick_team": "TL"}
    ).json()
    assert s["games"][0]["first_pick_team"] == "TL"
    assert s["next"] == {"team": "TL", "side": "red", "slot": "first", "type": "ban"}
    s = client.post(f"/series/{sid}/actions", json={"champion": "c00"}).json()
    assert s["games"][0]["actions"][0] == {
        "team": "TL",
        "side": "red",
        "slot": "first",
        "type": "ban",
        "champion": "c00",
    }
    assert s["next"]["team"] == "C9"


def test_first_pick_team_outside_series_is_422():
    sid = client.post("/series", json={"team_a": "C9", "team_b": "TL"}).json()["id"]
    r = client.post(f"/series/{sid}/games", json={"blue_team": "C9", "first_pick_team": "G2"})
    assert r.status_code == 422
