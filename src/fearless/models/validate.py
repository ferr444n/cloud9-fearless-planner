"""`fearless-validate`: an exam on series the models have never seen.

Hides the latest series, trains on everything before them, then replays each hidden draft as if it
were live: before every pick and ban the models only know what had happened by then. Prints one line
per series to read as a case, then the totals against simple rules anyone could use.

uv run --group ml fearless-validate               # the 15 latest series
uv run --group ml fearless-validate --series 30

The exam models are only used here: the served ones are trained on all games.
"""

from __future__ import annotations

import argparse
import json
import sys
import warnings
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

from fearless.ingest import config
from fearless.models import cache, dataset
from fearless.models.check_draft import fit_weights, replay
from fearless.models.picks import KINDS, Decisions, popularity
from fearless.models.served import old_model, served_model


def in_top(d: Decisions, p: np.ndarray, k: int = 5) -> np.ndarray:
    """Per decision: credit for the real champion being in the top k (ties share the credit)."""
    out = []
    for a, b in zip(d.starts[:-1], d.starts[1:], strict=True):
        mine = p[a:b][d.chosen[a:b]][0]
        above, tied = (p[a:b] > mine).sum(), (p[a:b] == mine).sum()
        out.append(np.clip(k - above, 0, tied) / tied)
    return np.array(out)


def claimed_top(d: Decisions, p: np.ndarray, k: int = 5) -> np.ndarray:
    """Per decision: the chance the model itself gives its top k."""
    return np.array(
        [np.sort(p[a:b])[-k:].sum() for a, b in zip(d.starts[:-1], d.starts[1:], strict=True)]
    )


def exam(
    con: duckdb.DuckDBPyConnection, n_series: int, folder: Path
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Timestamp]:
    """(one row per hidden game, one row per hidden pick or ban, start of the exam)."""
    games = con.execute(
        "select g.game_id, g.series_id, g.game_number, g.patch, g.started_at, g.blue_win, "
        "b.name as blue, r.name as red from game_features g "
        "join teams b on b.team_id = g.blue_team_id join teams r on r.team_id = g.red_team_id "
        "where g.winner_team_id is not null order by g.started_at, g.series_id, g.game_number"
    ).df()
    starts = games.groupby("series_id")["started_at"].min().sort_values(kind="stable")
    hidden = games["series_id"].isin(starts.index[-n_series:])
    cut = games.loc[hidden, "started_at"].min()
    hidden |= games["started_at"] >= cut  # nothing from the exam period may be trained on
    test = games[hidden].set_index("game_id")

    live, stale = cache.decisions(con, folder), cache.decisions(con, folder, freeze_at=cut)
    rows = []
    for kind in KINDS:
        d, frozen = live[kind], stale[kind]
        chosen = np.flatnonzero(d.meta["game_id"].isin(test.index))
        train = d.subset(np.flatnonzero(d.meta["started_at"] < cut))
        model, now, old = served_model(kind).fit(train), d.subset(chosen), frozen.subset(chosen)
        p = model.predict(now)
        before = old_model().fit(train).predict(now)
        rows.append(
            now.meta[["game_id", "step", "champion"]].assign(
                kind=kind,
                hit=in_top(now, p),
                claimed=claimed_top(now, p),
                stale=in_top(old, model.predict(old)),
                simple=in_top(now, popularity(train, now)),
                before=in_top(now, before),
            )
        )
    df = dataset.load(con, champions=False)
    weights = fit_weights(df[df["started_at"] < cut].reset_index(drop=True))
    odds = replay(con, dict.fromkeys(test.index, weights)).set_index("game_id")
    return test.join(odds[["start", "now"]]), pd.concat(rows, ignore_index=True), cut


def interval(values: pd.Series, series: pd.Series, seed: int = 0) -> tuple[float, float, float]:
    """Mean and 95% range. Resamples whole series: games of one series aren't independent."""
    g = values.groupby(series.to_numpy()).agg(["sum", "size"]).to_numpy()
    draws = g[np.random.default_rng(seed).integers(0, len(g), (4000, len(g)))].sum(axis=1)
    low, high = np.quantile(draws[:, 0] / draws[:, 1], (0.025, 0.975))
    return float(values.mean()), float(low), float(high)


def verdict(low: float, mean: float) -> str:
    """Better for sure, better but it could be luck, or not better."""
    return "works" if low > 0 else "partly" if mean > 0 else "doesn't"


def checks(games: pd.DataFrame, steps: pd.DataFrame) -> list[dict]:
    out = []
    steps = steps.assign(series=steps["game_id"].map(games["series_id"]))
    for kind in KINDS:
        k = steps[steps["kind"] == kind]
        mean, low, high = interval(k["hit"] - k["simple"], k["series"])
        out.append({
            "check": f"{kind}s: real champion in our top 5",
            "result": f"{k['hit'].mean():.1%}, most popular champions {k['simple'].mean():.1%}",
            "detail": f"{mean:+.1%} better ({low:+.1%} to {high:+.1%})",
            "verdict": verdict(low, mean),
        })  # fmt: skip
        mean, low, high = interval(k["hit"] - k["before"], k["series"])
        out.append({
            "check": f"{kind}s: better than with the old features",
            "result": f"{k['hit'].mean():.1%}, before {k['before'].mean():.1%}",
            "detail": f"{mean:+.1%} better ({low:+.1%} to {high:+.1%})",
            "verdict": verdict(low, mean),
        })  # fmt: skip
        off = abs(k["claimed"].mean() - k["hit"].mean())
        out.append({
            "check": f"{kind}s: our percentages are honest",
            "result": f"said {k['claimed'].mean():.1%}, was {k['hit'].mean():.1%}",
            "detail": f"{off:.1%} off (under 5% works, under 10% partly)",
            "verdict": "works" if off < 0.05 else "partly" if off < 0.10 else "doesn't",
        })  # fmt: skip
        mean, low, high = interval(k["stale"] - k["simple"], k["series"])
        out.append({
            "check": f"{kind}s: the same without refreshing the data",
            "result": f"{k['stale'].mean():.1%} in the top 5",
            "detail": f"{mean:+.1%} against the most popular ({low:+.1%} to {high:+.1%})",
            "verdict": verdict(low, mean),
        })  # fmt: skip
    won = games["blue_win"].astype(float)
    start, now = games["start"], games["now"]

    def loss(p: pd.Series) -> pd.Series:
        return -(won * np.log(p) + (1 - won) * np.log(1 - p))

    mean, low, high = interval(np.log(2) - loss(start), games["series_id"])
    right = ((start > 0.5) == (won == 1)).mean()
    out.append({
        "check": "winner: team strength and side",
        "result": f"the favourite won {right:.1%} of {len(games)} games",
        "detail": f"log loss {mean:+.3f} better than a coin ({low:+.3f} to {high:+.3f})",
        "verdict": verdict(low, mean),
    })  # fmt: skip
    mean, low, high = interval(loss(start) - loss(now), games["series_id"])
    right = ((now > 0.5) == (won == 1)).mean()
    out.append({
        "check": "winner: adding the draft",
        "result": f"the favourite won {right:.1%}",
        "detail": f"log loss {mean:+.3f} better than without it ({low:+.3f} to {high:+.3f})",
        "verdict": verdict(low, mean),
    })  # fmt: skip
    return out


def cases(games: pd.DataFrame, steps: pd.DataFrame) -> list[str]:
    """One line per series, to read next to what really happened."""
    lines = []
    for _, g in games.groupby("series_id", sort=False):
        s = steps[steps["game_id"].isin(g.index)]
        a, b = g["blue"].iloc[0], g["red"].iloc[0]
        a_blue = g["blue"] == a
        a_won = (g["blue_win"].astype(bool) == a_blue).sum()
        before = g["start"].iloc[0]
        favourite, chance = (a, before) if before >= 0.5 else (b, 1 - before)
        hits = "  ".join(
            f"{k}s {s.loc[s['kind'] == k, 'hit'].sum():2.0f}/{(s['kind'] == k).sum()}"
            for k in KINDS
        )
        lines.append(
            f"  {g['started_at'].iloc[0]:%Y-%m-%d} patch {g['patch'].iloc[0]:6} "
            f"{f'{a} {a_won}-{len(g) - a_won} {b}':44} {hits}  favourite {favourite} {chance:.0%}"
        )
    return lines


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="fearless-validate", description=__doc__.split("\n")[0])
    parser.add_argument("--warehouse", type=Path, default=config.warehouse_path())
    parser.add_argument("--series", type=int, default=15, help="how many of the latest to hide")
    args = parser.parse_args(argv)
    warnings.filterwarnings("ignore", category=FutureWarning, module="sklearn")
    if not args.warehouse.exists():
        print(f"No warehouse at {args.warehouse}. Run fearless-ingest first.", file=sys.stderr)
        return 2
    with duckdb.connect(str(args.warehouse), read_only=True) as con:
        games, steps, cut = exam(con, args.series, args.warehouse.parent / "cache")
    print(f"Hidden: {games['series_id'].nunique()} series, {len(games)} games, {len(steps)} picks "
          f"and bans. Trained only on games before {cut:%Y-%m-%d}.\n")  # fmt: skip
    print("Cases (champions that were in our top 5 before they were picked or banned):")
    print("\n".join(cases(games, steps)))
    found = checks(games, steps)
    print("\nTotals:")
    for c in found:
        print(f"  {c['verdict']:8} {c['check']:46} {c['result']}\n{'':11}{c['detail']}")
    out = args.warehouse.parent / "models" / "validation.json"
    out.parent.mkdir(exist_ok=True)
    summary = {"series": int(games["series_id"].nunique()), "games": len(games)}
    out.write_text(
        json.dumps(summary | {"trained_before": cut.isoformat(), "checks": found}, indent=1)
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
