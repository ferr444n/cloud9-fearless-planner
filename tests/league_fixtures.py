"""A small made-up league with a full warehouse. No real data."""

from datetime import UTC, datetime, timedelta

import duckdb
import numpy as np

from fearless.draft import DRAFT_ORDER
from fearless.features.build import build
from fearless.ingest.warehouse import CHAMPION_ROLES, SCHEMA
from fearless.planner.roles import ROLES

LENGTH = timedelta(minutes=30)
T0 = datetime(2026, 1, 5, 18, 0, tzinfo=UTC)
CHAMPS = {f"{r.title()}{i}": r for r in ROLES for i in range(10)}  # 50 champions, 10 per role
TEAMS = {"1": "Alpha", "2": "Beta", "3": "Gamma"}


def draft(rng, first: str, second: str, locked: set[str]):
    """Teams fill their open roles and ban champions for the opponent's open roles."""
    used, open_roles, steps = set(locked), {first: list(ROLES), second: list(ROLES)}, []
    for i, (slot, action) in enumerate(DRAFT_ORDER):
        team = first if slot.value == "first" else second
        target = team if action.value == "pick" else (second if team == first else first)
        role = rng.choice(open_roles[target])
        options = [c for c, r in CHAMPS.items() if r == role and c not in used]
        weights = np.array([1 / (1 + int(c[-1])) for c in options])
        champ = str(rng.choice(options, p=weights / weights.sum()))
        used.add(champ)
        if action.value == "pick":
            open_roles[team].remove(role)
        steps.append((i + 1, slot.value, action.value, team, champ))
    return steps


def make_warehouse(path, n_series: int = 70, drop_last_game: bool = False):
    """Bo1 series over about five months, then a Bo3 whose second game starts as the first ends."""
    rng = np.random.default_rng(0)
    plan = [(f"s{i:03d}", [f"g{i:03d}"], T0 + timedelta(days=2 * i)) for i in range(n_series)]
    plan.append(("s999", ["g999a", "g999b"], T0 + timedelta(days=2 * n_series)))
    with duckdb.connect(str(path)) as con:
        con.execute(SCHEMA)
        con.executemany("insert into teams values (?, ?)", list(TEAMS.items()))
        con.executemany("insert into champions values (?, ?)", [(c, c) for c in CHAMPS])
        for sid, gids, start in plan:
            blue, red = (str(t) for t in rng.choice(list(TEAMS), size=2, replace=False))
            con.execute("insert into series values (?, 'e', 's', ?, 3)", [sid, start])
            locked: set[str] = set()
            for n, gid in enumerate(gids, start=1):
                steps = draft(rng, blue, red, locked)
                picked = [(t, c) for _, _, kind, t, c in steps if kind == "pick"]
                locked |= {c for _, c in picked}
                if drop_last_game and gid == "g999b":
                    continue
                begin = start + (n - 1) * LENGTH
                con.execute(
                    "insert into games values "
                    "(?, ?, ?, '16.1', ?, ?, ?, ?, ?, ?, true, 'ok', null)",
                    [gid, sid, n, begin, blue, red, blue, str(rng.choice([blue, red])),
                     begin + LENGTH],
                )  # fmt: skip
                con.executemany(
                    "insert into draft_actions values (?, ?, ?, ?, ?, ?, ?)",
                    [(gid, i, slot, kind, t, c, c) for i, slot, kind, t, c in steps],
                )
                con.executemany(
                    "insert into player_games values (?, ?, ?, ?, ?, ?, ?, 'player')",
                    [(gid, t, f"{t}-{CHAMPS[c]}", "p", c, CHAMPS[c], CHAMPS[c]) for t, c in picked],
                )
        con.execute(
            "insert into player_stats select game_id, team_id, player_id, 1, 1, 1, 200, 1, 1, "
            "9000, 4000 + hash(game_id || player_id) % 2000, 120 from player_games"
        )
        con.execute(CHAMPION_ROLES)
        build(con)
    return path
