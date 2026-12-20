"""`fearless-train-picks`: evaluate pick and ban models walk-forward, export the one we serve.

uv run fearless-train-picks                  # all models, about 6 minutes
uv run fearless-train-picks --skip-boosted   # without the boosted-trees benchmark, faster
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import duckdb

from fearless.ingest import config
from fearless.models import cache
from fearless.models.picks import (
    KINDS,
    MODELS,
    champion_names,
    export,
    walk_forward,
)
from fearless.models.served import old_model, served_model
from fearless.models.tracking import start_mlflow

SERVED = "conditional_logit"
BASELINE = "popularity"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="fearless-train-picks", description=__doc__.split("\n")[0]
    )
    parser.add_argument("--warehouse", type=Path, default=config.warehouse_path())
    parser.add_argument("--min-train-decisions", type=int, default=3000)
    parser.add_argument("--skip-boosted", action="store_true", help="skip the slow benchmark")
    parser.add_argument("--no-mlflow", action="store_true", help="don't track runs")
    args = parser.parse_args(argv)

    if not args.warehouse.exists():
        print(f"No warehouse at {args.warehouse}. Run fearless-ingest first.", file=sys.stderr)
        return 2
    start = time.perf_counter()
    with duckdb.connect(str(args.warehouse), read_only=True) as con:
        decisions = cache.decisions(con, args.warehouse.parent / "cache")
        champions = champion_names(con)
    data_dir = args.warehouse.parent
    mlflow = None if args.no_mlflow else start_mlflow("pick-model", data_dir)
    models = {n: f for n, f in MODELS.items() if not (args.skip_boosted and n == "boosted")}
    models["old_features"] = lambda train, test: old_model().fit(train).predict(test)
    models[SERVED] = lambda train, test: served_model(train.kind).fit(train).predict(test)

    results, final = {}, {}
    for kind in KINDS:
        d = decisions[kind]
        results[kind] = walk_forward(d, models, args.min_train_decisions)
        if not results[kind]:
            print(f"Not enough {kind} decisions to evaluate.", file=sys.stderr)
            return 1
        n = results[kind][SERVED].decisions
        print(f"\nNext {kind}, walk-forward on {n} decisions (monthly folds):")
        print(
            f"  {'model':18} {'log loss':>9} {'top 1':>7} {'top 5':>7} {'expect':>7} {'top 10':>7}"
        )
        for name, m in results[kind].items():
            print(
                f"  {name:18} {m.log_loss:9.3f} {m.top1:7.1%} {m.top5:7.1%} "
                f"{m.top5_expected:7.1%} {m.top10:7.1%}"
            )
            if mlflow:
                with mlflow.start_run(run_name=f"{kind}-{name}"):
                    mlflow.log_params({"model": name, "kind": kind})
                    mlflow.log_metrics(m.as_dict("wf_"))
        final[kind] = served_model(kind).fit(d)
        print(f"  {SERVED} weights per standard deviation:")
        weights = final[kind].standardized_weights()
        for feature, w in sorted(weights.items(), key=lambda kv: -abs(kv[1])):
            print(f"    {feature:28} {w:+.2f}")

    path = data_dir / "models" / "pick_model.json"
    if any(r[SERVED].log_loss >= r[BASELINE].log_loss for r in results.values()):
        print(f"\nNot exported: {SERVED} doesn't beat {BASELINE} on both picks and bans.")
        return 1
    until = max(d.meta["started_at"].max() for d in decisions.values()).isoformat()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(export(final, results, champions, until), indent=2))
    print(f"\nExported {SERVED} → {path}\nDone in {time.perf_counter() - start:.0f}s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
