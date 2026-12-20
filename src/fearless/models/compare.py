"""`fearless-compare`: does each feature group help? Old features against new, on the same games.

Trains on everything before each month and predicts that month, for each version: the old features,
the old ones plus one group, all groups, and all groups but one. A gain only counts if its 95%
range, resampled by whole series, stays above zero.

uv run --group ml fearless-compare

Only games before August 15, 2026 are used: later ones are kept for `fearless-validate`.
"""

from __future__ import annotations

import argparse
import json
import sys
import warnings
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

from fearless.features.candidates import FEATURES, GROUPS
from fearless.features.win import WIN_GROUPS
from fearless.ingest import config
from fearless.models import cache, dataset
from fearless.models.evaluate import metrics, walk_forward_predict
from fearless.models.picks import KINDS, ConditionalLogit, Decisions
from fearless.models.win import MIN_PRIOR_GAMES, make_estimator

UNTIL = pd.Timestamp("2026-08-15", tz="UTC")
NEW = [g for g in GROUPS if g != "base"]
_DATA: dict[str, Decisions] = {}  # shared with the worker processes


def versions() -> dict[str, list[str]]:
    """name -> groups used."""
    out = {"old": ["base"]}
    out |= {f"old + {g}": ["base", g] for g in NEW}
    out["all"] = ["base", *NEW]
    out |= {f"all - {g}": ["base", *(x for x in NEW if x != g)] for g in NEW}
    return out


def score(d: Decisions, p: np.ndarray) -> pd.DataFrame:
    """One row per decision."""
    sizes = d.sizes
    mine = p[d.chosen]
    each = np.repeat(mine, sizes)
    above = np.add.reduceat((p > each).astype(int), d.starts[:-1])
    tied = np.add.reduceat((p == each).astype(int), d.starts[:-1])
    squares = np.add.reduceat(p**2, d.starts[:-1])
    top5 = [np.sort(p[a:b])[-5:].sum() for a, b in zip(d.starts[:-1], d.starts[1:], strict=True)]
    out = d.meta[["game_id", "series_id", "month"]].copy()
    out["log_loss"] = -np.log(np.clip(mine, 1e-12, None))
    out["brier"] = squares - 2 * mine + 1
    for k in (1, 5, 10):
        out[f"top{k}"] = np.clip(k - above, 0, tied) / tied
    out["said5"] = top5
    return out


def _run(job: tuple[str, str, tuple[str, ...], int]) -> tuple[str, str, pd.DataFrame]:
    from threadpoolctl import threadpool_limits

    kind, name, groups, min_train = job
    d = _DATA[kind]
    columns = [FEATURES.index(f) for g in groups for f in GROUPS[g]]
    months = d.meta["month"].to_numpy()
    parts, start = [], None
    with threadpool_limits(2):
        for month in sorted(set(months)):
            n = int((months < month).sum())  # decisions are in order of time
            end = int((months <= month).sum())
            if n < min_train or end == n:
                continue
            model = ConditionalLogit(columns=columns)
            start = model.fit(d.between(0, n), start).coef_
            test = d.between(n, end)
            parts.append(score(test, model.predict(test)))
    return kind, name, pd.concat(parts, ignore_index=True)


def gain(old: pd.Series, new: pd.Series, series: pd.Series, seed: int = 0) -> list[float]:
    """Average of old - new with its 95% range. Whole series are resampled."""
    g = (old - new).groupby(series.to_numpy()).agg(["sum", "size"]).to_numpy()
    rng = np.random.default_rng(seed)
    draws = g[rng.integers(0, len(g), (4000, len(g)))].sum(axis=1)
    low, high = np.quantile(draws[:, 0] / draws[:, 1], (0.025, 0.975))
    return [float((old - new).mean()), float(low), float(high)]


def compare_decisions(data: dict[str, Decisions], min_train: int, workers: int) -> dict:
    _DATA.clear()
    _DATA.update(data)
    jobs = [(k, n, tuple(g), min_train) for k in KINDS for n, g in versions().items()]
    found: dict[str, dict[str, pd.DataFrame]] = {k: {} for k in KINDS}
    # fork: the workers read the parent's table instead of copying it
    with ProcessPoolExecutor(workers, mp_context=get_context("fork")) as pool:
        for kind, name, rows in pool.map(_run, jobs):
            found[kind][name] = rows
    return {k: summary(v, ("log_loss", "brier", "top1", "top5", "top10", "said5"))
            for k, v in found.items()}  # fmt: skip


def summary(rows: dict[str, pd.DataFrame], columns: tuple[str, ...]) -> dict:
    out = {}
    for name, r in rows.items():
        out[name] = {c: float(r[c].mean()) for c in columns} | {"n": len(r)}
        if name == "all" or name.startswith("old +"):
            out[name]["gain"] = gain(rows["old"]["log_loss"], r["log_loss"], r["series_id"])
        elif name.startswith("all -"):  # what removing the group costs
            out[name]["gain"] = gain(r["log_loss"], rows["all"]["log_loss"], r["series_id"])
    return out


def compare_wins(df: pd.DataFrame, min_train: int) -> dict:
    """Team strength alone, the old draft features, and the old ones with each group."""
    chosen = {"strength": dataset.ELO_FEATURES}
    for name, groups in versions().items():
        extra = [f for g in groups if g != "base" for f in WIN_GROUPS[g]]
        chosen[name] = dataset.ALL_FEATURES + extra
    for g in NEW:
        chosen[f"strength + {g}"] = dataset.ELO_FEATURES + WIN_GROUPS[g]
    chosen["strength + player rating"] = [*dataset.ELO_FEATURES, "player_elo_diff"]

    def model(features: list[str]):
        def run(train: pd.DataFrame, test: pd.DataFrame) -> np.ndarray:
            simple = features == dataset.ELO_FEATURES
            est = make_estimator("elo_logistic" if simple else "logistic")
            return est.fit(train[features], train[dataset.LABEL]).predict_proba(test[features])[
                :, 1
            ]

        return run

    found, extra = {}, {}
    for name, features in chosen.items():
        p = walk_forward_predict(df, model(features), min_train)
        keep = p.notna() & (df["min_games_before"] >= MIN_PRIOR_GAMES)
        y, p = df.loc[keep, dataset.LABEL].to_numpy(), p[keep].to_numpy()
        m = metrics(y, p)
        found[name] = pd.DataFrame({
            "series_id": df.loc[keep, "series_id"].to_numpy(),
            "log_loss": -np.log(np.where(y == 1, p, 1 - p)),
            "brier": (p - y) ** 2,
            "accuracy": ((p > 0.5) == (y == 1)).astype(float),
        })  # fmt: skip
        extra[name] = m.calibration_error
    out = summary(found, ("log_loss", "brier", "accuracy"))
    for name, r in found.items():
        out[name]["calibration_error"] = extra[name]
        out[name]["gain_on_strength"] = gain(
            found["strength"]["log_loss"], r["log_loss"], r["series_id"]
        )
    return out


def _range(g: list[float] | None) -> str:
    if not g:
        return ""
    sure = "helps" if g[1] > 0 else "hurts" if g[2] < 0 else "could be luck"
    return f"{g[0]:+.4f} ({g[1]:+.4f} to {g[2]:+.4f}) {sure}"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="fearless-compare", description=__doc__.split("\n")[0])
    parser.add_argument("--warehouse", type=Path, default=config.warehouse_path())
    parser.add_argument("--min-train-decisions", type=int, default=3000)
    parser.add_argument("--min-train-games", type=int, default=300)
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args(argv)
    warnings.filterwarnings("ignore", category=FutureWarning, module="sklearn")
    if not args.warehouse.exists():
        print(f"No warehouse at {args.warehouse}. Run fearless-ingest first.", file=sys.stderr)
        return 2
    with duckdb.connect(str(args.warehouse), read_only=True) as con:
        data = cache.decisions(con, args.warehouse.parent / "cache")
        df = dataset.load(con, champions=False)
    data = {k: d.between(0, int((d.meta["started_at"] < UNTIL).sum())) for k, d in data.items()}
    df = df[df["started_at"] < UNTIL].reset_index(drop=True)

    result = compare_decisions(data, args.min_train_decisions, args.workers)
    for kind in KINDS:
        print(f"\nNext {kind}, {result[kind]['old']['n']} decisions:")
        print(f"  {'version':16} {'log loss':>8} {'brier':>6} {'top 1':>6} {'top 5':>6} "
              f"{'said':>6} {'top 10':>6}  log loss gain (95%)")  # fmt: skip
        for name, m in result[kind].items():
            print(f"  {name:16} {m['log_loss']:8.4f} {m['brier']:6.4f} {m['top1']:6.1%} "
                  f"{m['top5']:6.1%} {m['said5']:6.1%} {m['top10']:6.1%}  "
                  f"{_range(m.get('gain'))}")  # fmt: skip
    result["win"] = compare_wins(df, args.min_train_games)
    print(f"\nWinner, {result['win']['old']['n']} games (gain over team strength alone):")
    for name, m in result["win"].items():
        print(f"  {name:26} {m['log_loss']:8.4f} {m['brier']:6.4f} {m['accuracy']:6.1%} "
              f"calibration error {m['calibration_error']:.3f}  "
              f"{_range(m['gain_on_strength'])}")  # fmt: skip
    out = args.warehouse.parent / "models" / "comparison.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(result, indent=1))
    print(f"\nFor 'old + group' the gain is over 'old'; for 'all - group' it's what the group adds "
          f"to the others.\n→ {out}")  # fmt: skip
    return 0


if __name__ == "__main__":
    sys.exit(main())
