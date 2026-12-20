"""Pick/ban model: training data, conditional logit, export, live predictions and API."""

import json

import duckdb
import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from fearless import api
from fearless.draft import Series
from fearless.features.candidates import FEATURES, RATE_FLOOR, DraftView
from fearless.models import picks as pm
from fearless.planner.predict import PickPredictor, next_step_for
from league_fixtures import CHAMPS, make_warehouse


@pytest.fixture(scope="module")
def decisions(warehouse):
    with duckdb.connect(str(warehouse), read_only=True) as con:
        return pm.build_decisions(con)


# --- training data ----------------------------------------------------------------------------


def rows_of(d: pm.Decisions, game_id: str, step: int) -> np.ndarray:
    i = d.meta.index[(d.meta["game_id"] == game_id) & (d.meta["step"] == step)][0]
    return d.x[d.starts[i] : d.starts[i + 1]]


def test_every_decision_has_exactly_one_choice(decisions):
    for d in decisions.values():
        assert len(d.meta) == 72 * 10
        assert (np.add.reduceat(d.chosen.astype(int), d.starts[:-1]) == 1).all()


def test_candidates_exclude_used_and_fearless_locked_champions(decisions):
    bans = decisions["ban"].meta.set_index(["game_id", "step"])["candidates"]
    assert bans["g999a", 1] == 50
    assert bans["g999a", 2] == 49  # one champion already banned
    assert bans["g999b", 1] == 40  # ten champions picked in game 1 are locked


def test_first_game_sees_no_history(decisions):
    """Nothing about a game may leak into its own features."""
    x = rows_of(decisions["ban"], "g000", 1)
    assert np.allclose(x[:, FEATURES.index("log_pick_rate")], np.log(RATE_FLOOR))
    assert np.allclose(x, x[0])  # no history yet: every champion looks the same


# --- model ------------------------------------------------------------------------------------


def synthetic_choices(n: int = 1500, k: int = 12, seed: int = 1):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(n * k, len(FEATURES)))
    true = np.zeros(len(FEATURES))
    true[0], true[1] = 1.5, -0.8
    starts = np.arange(0, n * k + 1, k)
    p = pm.group_softmax(x @ true, starts)
    chosen = np.zeros(n * k, dtype=bool)
    for a in starts[:-1]:
        chosen[a + rng.choice(k, p=p[a : a + k])] = True
    return pm.Decisions("pick", x, chosen, starts, pd.DataFrame({"i": range(n)})), true


def test_conditional_logit_recovers_known_weights():
    d, true = synthetic_choices()
    weights = np.array(list(pm.ConditionalLogit().fit(d).raw_weights().values()))
    assert np.allclose(weights, true, atol=0.15)


def test_ties_earn_only_the_chance_score():
    d, _ = synthetic_choices(n=50, k=10)
    m = pm.pick_metrics(d, pm.uniform(d, d))
    assert (m.top1, m.top5, m.top10) == pytest.approx((0.1, 0.5, 1.0))
    assert m.log_loss == pytest.approx(np.log(10))
    assert m.top5_expected == pytest.approx(0.5)


def test_popularity_baseline_uses_plain_presence(decisions):
    """The log floor must not leak in: it would flatten, and so weaken, the baseline."""
    d = decisions["pick"]
    x = rows_of(d, "g060", 7)
    i = d.meta.index[(d.meta["game_id"] == "g060") & (d.meta["step"] == 7)][0]
    p = pm.popularity(d, d)[d.starts[i] : d.starts[i + 1]]
    rates = np.exp(x[:, [FEATURES.index("log_pick_rate"), FEATURES.index("log_ban_rate")]])
    presence = (rates - RATE_FLOOR).sum(axis=1)
    assert np.allclose(p, (presence + 1e-3) / (presence + 1e-3).sum())


def test_walk_forward_trains_only_on_earlier_months(decisions):
    seen = []

    def spy(train, test):
        seen.append((train.meta["month"].max(), test.meta["month"].min()))
        return pm.uniform(train, test)

    pm.walk_forward(decisions["pick"], {"spy": spy}, min_train_decisions=100)
    assert seen
    assert all(train < test for train, test in seen)


# --- export and live predictions --------------------------------------------------------------


def test_training_exports_weights_that_beat_popularity(model_path):
    model = json.loads(model_path.read_text())
    assert set(model["kinds"]) == {"pick", "ban"}
    for kind in model["kinds"].values():
        assert list(kind["weights"]) == kind["features"]
        assert set(kind["features"]) <= set(FEATURES)
        results = kind["walk_forward"]
        assert results["conditional_logit"]["log_loss"] < results["popularity"]["log_loss"]


def test_live_features_equal_training_features(decisions, model_path, tmp_path):
    """No train/serve skew: the API, knowing all games but the last, must see what training saw."""
    before = make_warehouse(tmp_path / "before.duckdb", drop_last_game=True)
    predictor = PickPredictor.from_files(model_path, before)
    with duckdb.connect(str(before), read_only=True) as con:
        locked = {
            c
            for (c,) in con.execute(
                "select champion_name from draft_actions where game_id = 'g999a' and type = 'pick'"
            ).fetchall()
        }
    bans = decisions["ban"].meta
    first = bans.loc[(bans["game_id"] == "g999b") & (bans["step"] == 1), "team_id"].iloc[0]
    bans = bans[bans["game_id"] == "g999a"]
    for kind, d in decisions.items():
        last = d.meta[d.meta["game_id"] == "g999b"]
        history = pd.concat([x.meta.assign(kind=k) for k, x in decisions.items()])
        history = history[history["game_id"] == "g999b"].sort_values("step")
        for _, row in last.iterrows():
            past = history[history["step"] < row["step"]]
            past_picks = past[past["kind"] == "pick"]
            mine = past_picks["team_id"] == row["team_id"]
            opponent = next(t for t in history["team_id"].unique() if t != row["team_id"])
            view = DraftView(
                team=row["team_id"],
                opponent=opponent,
                kind=kind,
                step=row["step"],
                team_picks=tuple(past_picks[mine]["champion"]),
                opp_picks=tuple(past_picks[~mine]["champion"]),
                unavailable=frozenset(locked | set(past["champion"])),
                slot="first" if row["team_id"] == first else "second",
                team_series_bans=tuple(bans[bans["team_id"] == row["team_id"]]["champion"]),
                opp_series_bans=tuple(bans[bans["team_id"] == opponent]["champion"]),
            )
            live, _ = predictor.blocks.candidates(view)
            assert np.allclose(live, rows_of(d, "g999b", row["step"]))


def play(s: Series, champions: list[str]) -> Series:
    for c in champions:
        s = s.act(c)
    return s


def test_predicts_open_roles_and_legal_champions(warehouse, model_path):
    predictor = PickPredictor.from_files(model_path, warehouse)
    s = Series("Alpha", "Beta", best_of=3).start_game("Alpha")
    s = play(s, ["Top0", "Top1", "Jungle0", "Mid0", "Bot0", "Support0", "Mid1"])  # Alpha: mid
    beta = predictor.predict(s, "Beta", limit=50)
    assert (beta.kind, beta.step, beta.on_the_clock, beta.known_team) == ("pick", 8, True, True)
    assert sum(o.probability for o in beta.options) == pytest.approx(1, abs=0.01)
    assert not {"Top0", "Mid1"} & {o.champion for o in beta.options}

    alpha = predictor.predict(s, "Alpha", limit=50)  # steps 8 and 9 (Beta) come first
    assert (alpha.step, alpha.on_the_clock) == (10, False)
    mid = sum(o.probability for o in alpha.options if CHAMPS[o.champion] == "MID")
    assert mid < 0.05  # Alpha already has a mid laner
    assert "MID" not in {o.role for o in alpha.options[:5]}


def test_unknown_team_still_gets_predictions(warehouse, model_path):
    predictor = PickPredictor.from_files(model_path, warehouse)
    s = Series("Alpha", "New Team").start_game("Alpha")
    result = predictor.predict(s, "New Team")
    assert result.known_team is False
    assert len(result.options) == 10


def test_next_step_is_none_when_the_draft_is_done():
    s = Series("Alpha", "Beta").start_game("Alpha")
    assert next_step_for(s.current_game, "Beta") == (2, "ban")
    s = play(s, list(CHAMPS)[:20])
    assert next_step_for(s.current_game, "Beta") is None


def test_outdated_weights_are_rejected(warehouse, model_path, tmp_path):
    model = json.loads(model_path.read_text())
    del model["kinds"]["pick"]["weights"]["win_rate"]
    old = tmp_path / "old.json"
    old.write_text(json.dumps(model))
    with pytest.raises(ValueError, match="retrain"):
        PickPredictor.from_files(old, warehouse)


# --- API --------------------------------------------------------------------------------------


@pytest.fixture
def client(monkeypatch, warehouse, model_path):
    predictor = PickPredictor.from_files(model_path, warehouse)
    monkeypatch.setattr(api, "get_predictor", lambda: predictor)
    return TestClient(api.app)


def test_predictions_endpoint(client):
    sid = client.post("/series", json={"team_a": "Alpha", "team_b": "Beta"}).json()["id"]
    url = f"/series/{sid}/predictions"
    assert client.get(url, params={"team": "Beta"}).status_code == 409  # no game yet
    client.post(f"/series/{sid}/games", json={"blue_team": "Alpha"})
    assert client.get(url, params={"team": "Nobody"}).status_code == 422
    r = client.get(url, params={"team": "Beta", "limit": 3}).json()
    assert (r["team"], r["kind"], r["step"], r["on_the_clock"]) == ("Beta", "ban", 2, False)
    assert len(r["options"]) == 3
    for champion in list(CHAMPS)[:20]:
        client.post(f"/series/{sid}/actions", json={"champion": champion})
    assert client.get(url, params={"team": "Beta"}).status_code == 409  # draft complete


def test_predictions_without_model_is_503(monkeypatch):
    def missing():
        raise FileNotFoundError("no model")

    monkeypatch.setattr(api, "get_predictor", missing)
    c = TestClient(api.app)
    sid = c.post("/series", json={"team_a": "Alpha", "team_b": "Beta"}).json()["id"]
    c.post(f"/series/{sid}/games", json={"blue_team": "Alpha"})
    r = c.get(f"/series/{sid}/predictions", params={"team": "Beta"})
    assert r.status_code == 503
    assert "fearless-train-picks" in r.json()["detail"]
