import json

import numpy as np
import pandas as pd

from fearless.models.picks import build_decisions
from fearless.models.validate import interval, main, verdict


def test_exam_hides_the_latest_series(warehouse, capsys):
    assert main(["--warehouse", str(warehouse), "--series", "12"]) == 0
    result = json.loads((warehouse.parent / "models" / "validation.json").read_text())
    assert result["series"] == 12
    assert {c["verdict"] for c in result["checks"]} <= {"works", "partly", "doesn't"}
    assert capsys.readouterr().out.count("favourite") >= 12


def test_frozen_predictions_ignore_everything_after_the_freeze(warehouse):
    import duckdb

    with duckdb.connect(str(warehouse), read_only=True) as con:
        live = build_decisions(con)["pick"]
        cut = live.meta["started_at"].iloc[len(live.meta) // 2]
        frozen = build_decisions(con, freeze_at=cut)["pick"]
    before = (live.meta["started_at"] < cut).to_numpy()
    rows = np.repeat(before, live.sizes)
    assert np.allclose(live.x[rows], frozen.x[rows])
    assert not np.allclose(live.x[~rows], frozen.x[~rows])


def test_verdicts_need_more_than_luck():
    rng = np.random.default_rng(0)
    series = pd.Series(np.repeat(np.arange(15), 60))
    for gain, expected in ((0.3, "works"), (-0.3, "doesn't")):
        mean, low, _ = interval(pd.Series(rng.normal(gain, 0.5, 900)), series)
        assert verdict(low, mean) == expected
    assert verdict(-0.01, 0.02) == "partly"
