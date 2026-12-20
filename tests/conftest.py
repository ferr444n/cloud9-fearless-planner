import pytest

from fearless.models.train_picks import main as train_picks
from league_fixtures import make_warehouse


@pytest.fixture(scope="session")
def warehouse(tmp_path_factory):
    return make_warehouse(tmp_path_factory.mktemp("wh") / "warehouse.duckdb")


@pytest.fixture(scope="session")
def model_path(warehouse):
    args = ["--warehouse", str(warehouse), "--no-mlflow", "--skip-boosted"]
    assert train_picks([*args, "--min-train-decisions", "150"]) == 0
    return warehouse.parent / "models" / "pick_model.json"
