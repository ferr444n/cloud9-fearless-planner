import pytest

from fearless.planner.roles import ROLES, RoleModel

GAMES = {
    "Azir": {"MID": 400},
    "Sylas": {"MID": 130, "JUNGLE": 8, "TOP": 6},
    "Poppy": {"SUPPORT": 110, "JUNGLE": 90, "TOP": 20},
    "Lee Sin": {"JUNGLE": 65, "MID": 3},
    "Rell": {"SUPPORT": 100},
    "Jinx": {"BOT": 60},
    "K'Sante": {"TOP": 300},
}
model = RoleModel(GAMES)


def test_share_is_smoothed_and_unseen_champions_fit_anywhere():
    assert model.share("Azir", "MID") == pytest.approx((400 + 0.2) / 401)
    assert 0 < model.share("Azir", "SUPPORT") < 0.001
    assert all(model.share("Brand New", r) == pytest.approx(0.2) for r in ROLES)


def test_assign_picks_most_likely_roles():
    assignment, _ = model.assign(["Azir", "Jinx", "Rell"])
    assert assignment == {"Azir": "MID", "Jinx": "BOT", "Rell": "SUPPORT"}
    assert model.open_roles(["Azir", "Jinx", "Rell"]) == ["TOP", "JUNGLE"]
    assert model.open_roles([]) == list(ROLES)


def test_flex_pick_adapts_to_the_rest_of_the_draft():
    assert model.assign(["Poppy"])[0] == {"Poppy": "SUPPORT"}
    assert model.assign(["Poppy", "Rell"])[0] == {"Poppy": "JUNGLE", "Rell": "SUPPORT"}


def test_fit_blocks_a_second_champion_for_a_filled_role():
    assert model.fit(["Azir"], "Sylas") is None  # Sylas only plays jungle/top in <10% of games
    fit = model.fit(["Azir"], "Lee Sin")
    assert fit.role == "JUNGLE"
    assert fit.assignment == {"Azir": "MID", "Lee Sin": "JUNGLE"}


def test_fit_moves_a_flex_pick_to_make_room():
    fit = model.fit(["Poppy"], "Rell")
    assert fit.role == "SUPPORT"
    assert fit.assignment["Poppy"] == "JUNGLE"


def test_fit_with_a_requested_role():
    assert model.fit([], "Poppy", role="JUNGLE").role == "JUNGLE"
    assert model.fit([], "Azir", role="SUPPORT") is None


def test_full_team_has_no_fits():
    team = ["Azir", "Lee Sin", "Jinx", "Rell", "K'Sante"]
    assert model.open_roles(team) == []
    assert model.fit(team, "Poppy") is None
    with pytest.raises(ValueError):
        model.assign([*team, "Poppy"])
