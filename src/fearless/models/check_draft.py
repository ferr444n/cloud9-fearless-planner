"""`fearless-check-draft`: is the win chance we show for a draft any good?

Replays every past game as if it were live: the features, roles and draft weights only use games
from before it (weights are refitted each month). It compares two predictions of the winner:
team strength and side alone, and the same plus the finished draft, exactly as the board shows it.

uv run --group ml fearless-check-draft
"""

from __future__ import annotations

import argparse
import json
import sys
import warnings
from collections import defaultdict
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

from fearless.features.build import iter_with_state, load_games
from fearless.ingest import config
from fearless.models import dataset
from fearless.models.evaluate import metrics, walk_forward_folds
from fearless.models.win import MIN_PRIOR_GAMES, features_for, fit_final
from fearless.planner.odds import Pick, draft_odds
from fearless.planner.roles import RoleModel
from fearless.planner.scorer import DraftScorer, ScorerWeights, Snapshot


def fit_weights(train: pd.DataFrame) -> ScorerWeights:
    est = fit_final("logistic", train)
    raw = est[-1].coef_[0] / est[0].scale_
    weights = dict(zip(features_for("logistic", train), raw.tolist(), strict=True))
    return ScorerWeights(weights, float(est[-1].intercept_[0]), {})


def monthly_weights(df: pd.DataFrame, min_train_games: int) -> dict[str, ScorerWeights]:
    """game_id -> weights fitted on earlier months, for games where both teams have history."""
    tested = df[df["min_games_before"] >= MIN_PRIOR_GAMES]
    out = {}
    for month, train, _ in walk_forward_folds(df, min_train_games):
        weights = fit_weights(df.loc[train])
        out |= dict.fromkeys(tested.loc[tested["month"] == month, "game_id"], weights)
    return out


def snapshot(state, game, roles: RoleModel) -> Snapshot:
    now, teams = game.started_at, (game.blue_team, game.red_team)
    champions = {c: state.champion(c, now) for c in state.champions_seen()}
    pools = {(t, c): st for t in teams for c, st in state.team_pool(t, now).items()}
    return Snapshot(
        team_ids={t: t for t in teams},
        elo={t: state.elo(t) for t in teams},
        champions={c: (st.win_rate, st.presence) for c, st in champions.items()},
        pools={k: (st.games, st.win_rate, st.ban_share) for k, st in pools.items()},
        roles=roles,
    )


def replay(con: duckdb.DuckDBPyConnection, weights: dict[str, ScorerWeights]) -> pd.DataFrame:
    """One row per test game: blue won, win chance before the draft, after it, its log-odds."""
    played = defaultdict(list)
    for game_id, champion, role in con.execute(
        "select game_id, champion, role from player_games where role is not null"
    ).fetchall():
        played[game_id].append((champion, role))

    games, steps = load_games(con)
    roles, locked, rows = RoleModel({}), defaultdict(set), []
    for game, state in iter_with_state(games):
        if game.game_id in weights:
            scorer = DraftScorer(weights[game.game_id], snapshot(state, game, roles))
            free, picks = frozenset(state.champions_seen()) - locked[game.series_id], []
            for s in steps[game.game_id]:
                if s.champion and s.type == "pick":
                    picks.append(Pick(s.step, s.team_id, s.champion, free | {s.champion}))
                free -= {s.champion}
            odds = draft_odds(scorer, game.blue_team, game.red_team, "blue", picks)
            won = float(game.winner == game.blue_team)
            rows.append((game.game_id, won, odds.start, odds.now, odds.log_odds))
        for champion, role in played[game.game_id]:
            roles.add(champion, role)
        locked[game.series_id] |= {c for p in game.picks.values() for c in p}
    return pd.DataFrame(rows, columns=["game_id", "won", "start", "now", "log_odds"])


def report(rows: np.ndarray, seed: int = 0) -> dict:
    won, start, now, log_odds = rows.T
    loss = [-(won * np.log(p) + (1 - won) * np.log(1 - p)) for p in (start, now)]
    gain = loss[0] - loss[1]  # positive: the draft helped
    rng = np.random.default_rng(seed)
    means = rng.choice(gain, (4000, len(gain))).mean(axis=1)
    moved = (now - start) * 100
    sign = np.sign(moved)
    groups = []
    for low, high in ((0, 2), (2, 4), (4, 100)):
        m = (np.abs(moved) >= low) & (np.abs(moved) < high)
        if not m.any():
            continue
        # From the side of the team the draft favoured
        expected = np.where(sign > 0, start, 1 - start)[m].mean()
        shown = np.where(sign > 0, now, 1 - now)[m].mean()
        actual = np.where(sign > 0, won, 1 - won)[m].mean()
        groups.append(
            {"moved_at_least": low, "games": int(m.sum()), "before": round(float(expected), 3),
             "with_draft": round(float(shown), 3), "won": round(float(actual), 3)}
        )  # fmt: skip
    return {
        "games": len(rows),
        "before": metrics(won, start).as_dict(),
        "with_draft": metrics(won, now).as_dict(),
        "log_loss_gain": float(gain.mean()),
        "log_loss_gain_95": [float(x) for x in np.quantile(means, (0.025, 0.975))],
        "typical_move": float(np.median(np.abs(moved))),
        "largest_move": float(np.abs(moved).max()),
        "groups": groups,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="fearless-check-draft", description=__doc__.split("\n")[0]
    )
    parser.add_argument("--warehouse", type=Path, default=config.warehouse_path())
    parser.add_argument("--min-train-games", type=int, default=300)
    args = parser.parse_args(argv)
    warnings.filterwarnings("ignore", category=FutureWarning, module="sklearn")
    if not args.warehouse.exists():
        print(f"No warehouse at {args.warehouse}. Run fearless-ingest first.", file=sys.stderr)
        return 2
    with duckdb.connect(str(args.warehouse), read_only=True) as con:
        df = dataset.load(con, champions=False)
        rows = replay(con, monthly_weights(df, args.min_train_games))
    result = report(rows.drop(columns="game_id").to_numpy())
    print(f"{result['games']} past games, each predicted with only what was known before it")
    for name, label in (("before", "strength and side"), ("with_draft", "plus the draft")):
        m = result[name]
        print(f"  {label:18} log loss {m['log_loss']:.4f}  accuracy {m['accuracy']:.1%}")
    low, high = result["log_loss_gain_95"]
    print(f"  Gain from the draft: {result['log_loss_gain']:+.4f} (95%: {low:+.4f} to {high:+.4f})")
    print(f"  The draft moved it {result['typical_move']:.1f} points typically, "
          f"{result['largest_move']:.1f} at most")  # fmt: skip
    print("  Team favoured by the draft:")
    for g in result["groups"]:
        print(
            f"    moved {g['moved_at_least']}+ points: {g['games']:4} games, "
            f"before {g['before']:.1%}, with draft {g['with_draft']:.1%}, won {g['won']:.1%}"
        )
    out = args.warehouse.parent / "models" / "draft_check.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(result, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
