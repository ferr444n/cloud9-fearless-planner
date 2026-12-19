"""Local MLflow tracking: a SQLite file and artifacts under `data/` (git-ignored)."""

from __future__ import annotations

import os
from pathlib import Path


def start_mlflow(experiment: str, data_dir: Path):
    """The mlflow module, set to log runs to `experiment`. Imported here because it is slow."""
    os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
    import mlflow

    mlflow.set_tracking_uri(f"sqlite:///{data_dir / 'mlflow.db'}")
    if mlflow.get_experiment_by_name(experiment) is None:
        mlflow.create_experiment(experiment, artifact_location=(data_dir / "mlartifacts").as_uri())
    mlflow.set_experiment(experiment)
    return mlflow
