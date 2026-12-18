"""`fearless-train-win`: evaluate win models walk-forward, track runs in MLflow, promote the best.

uv run --group ml fearless-train-win
uv run --group ml fearless-train-win --no-mlflow
uv run --group ml mlflow ui --backend-store-uri sqlite:///data/mlflow.db   # browse runs
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
import warnings
from pathlib import Path

import duckdb
import joblib

from fearless.ingest import config
from fearless.models import dataset
from fearless.models.win import (
    ELO_MODELS,
    calibration_table,
    draft_scorer_export,
    evaluate_all,
    features_for,
    fit_final,
    logistic_coefficients,
)


def _mlflow(enabled: bool, data_dir: Path):
    if not enabled:
        return None
    os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
    import mlflow

    mlflow.set_tracking_uri(f"sqlite:///{data_dir / 'mlflow.db'}")
    name = "win-model"
    if mlflow.get_experiment_by_name(name) is None:
        mlflow.create_experiment(name, artifact_location=(data_dir / "mlartifacts").as_uri())
    mlflow.set_experiment(name)
    return mlflow


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="fearless-train-win", description=__doc__.split("\n")[0])
    parser.add_argument("--warehouse", type=Path, default=config.warehouse_path())
    parser.add_argument("--min-train-games", type=int, default=300)
    parser.add_argument("--no-mlflow", action="store_true", help="don't track runs")
    args = parser.parse_args(argv)
    # scikit-learn 1.10 warns about its own internal use of the deprecated `C` parameter
    warnings.filterwarnings("ignore", category=FutureWarning, module="sklearn")

    if not args.warehouse.exists():
        print(f"No warehouse at {args.warehouse}. Run fearless-ingest and fearless-features.",
              file=sys.stderr)  # fmt: skip
        return 2
    with duckdb.connect(str(args.warehouse), read_only=True) as con:
        df = dataset.load(con)

    start = time.perf_counter()
    results = evaluate_all(df, args.min_train_games)
    by_name = {r.name: r for r in results}
    data_dir = args.warehouse.parent
    mlflow = _mlflow(not args.no_mlflow, data_dir)

    print(f"Walk-forward evaluation on {results[0].metrics.games} games "
          f"({df['month'].min()} – {df['month'].max()}, monthly folds):")  # fmt: skip
    print(f"  {'model':14} {'log loss':>9} {'brier':>7} {'accuracy':>9} {'calib err':>10}")
    for r in results:
        m = r.metrics
        print(f"  {r.name:14} {m.log_loss:9.4f} {m.brier:7.4f} {m.accuracy:9.1%} "
              f"{m.calibration_error:10.3f}")  # fmt: skip
        if mlflow:
            with mlflow.start_run(run_name=r.name):
                feats = features_for(r.name, df)
                mlflow.log_params({"model": r.name, "n_features": len(feats),
                                   "features": ",".join(feats)[:500],
                                   "min_train_games": args.min_train_games})  # fmt: skip
                mlflow.log_metrics(r.metrics.as_dict("wf_"))

    baseline = min((by_name[n] for n in ELO_MODELS), key=lambda r: r.metrics.log_loss)
    best = min((r for r in results if r.name not in ELO_MODELS), key=lambda r: r.metrics.log_loss)
    print(f"\nBest Elo model: {baseline.name} ({baseline.metrics.log_loss:.4f}); "
          f"best other: {best.name} ({best.metrics.log_loss:.4f})")  # fmt: skip
    y = df.loc[best.predictions.index, dataset.LABEL].to_numpy()
    print(f"Calibration of {best.name} (predicted vs actual blue win rate, 5 equal-size bins):")
    print(calibration_table(y, best.predictions.to_numpy()).to_string(index=False))

    explained = fit_final("logistic", df)
    print("\nWhat the logistic model learned (log-odds per standard deviation; + favors blue):")
    coefs = logistic_coefficients(explained, features_for("logistic", df))
    for feat, c in sorted(coefs.items(), key=lambda kv: -abs(kv[1])):
        print(f"  {feat:26} {c:+.3f}")
    print(f"  {'(intercept: blue side)':26} {explained[-1].intercept_[0]:+.3f}")
    print(f"  regularization chosen by time-ordered CV: alpha = {explained[-1].alpha_:.3g}")

    # The planner ranks options within one game, where team strength is fixed, so it uses the
    # logistic model's draft weights even though the model doesn't beat Elo at predicting winners.
    scorer = draft_scorer_export(explained, features_for("logistic", df), df,
                                 by_name["logistic"], baseline)  # fmt: skip
    scorer_path = data_dir / "models" / "draft_scorer.json"
    scorer_path.parent.mkdir(parents=True, exist_ok=True)
    scorer_path.write_text(json.dumps(scorer, indent=2))
    print(f"\nDraft scorer weights (ranking only) → {scorer_path}")

    if best.metrics.log_loss < baseline.metrics.log_loss:
        final = fit_final(best.name, df)
        path = data_dir / "models" / "win_model.joblib"
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump({"name": best.name, "features": features_for(best.name, df),
                     "estimator": final, "metrics": best.metrics.as_dict()}, path)  # fmt: skip
        print(f"\nPromoted {best.name} → {path}")
        if mlflow:
            with mlflow.start_run(run_name=f"promoted-{best.name}"):
                mlflow.log_metrics(best.metrics.as_dict("wf_"))
                mlflow.log_artifact(str(path))
    else:
        print(f"\nNot promoted: no model beats {baseline.name}. The planner keeps using Elo.")
    print(f"Done in {time.perf_counter() - start:.1f}s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
