import json

import numpy as np

from fearless.models.check_draft import main, report


def test_replays_past_games(warehouse, capsys):
    assert main(["--warehouse", str(warehouse), "--min-train-games", "20"]) == 0
    result = json.loads((warehouse.parent / "models" / "draft_check.json").read_text())
    assert 0 < result["games"] < 72
    assert sum(g["games"] for g in result["groups"]) == result["games"]
    assert "Gain from the draft" in capsys.readouterr().out


def test_report_tells_a_useful_draft_from_a_useless_one():
    rng = np.random.default_rng(1)
    start = np.full(3000, 0.5)
    shift = rng.normal(0, 0.8, 3000)
    now = 1 / (1 + np.exp(-shift))
    for truth, proven in ((now, True), (start, False)):
        won = (rng.random(3000) < truth).astype(float)
        low = report(np.column_stack([won, start, now, shift]))["log_loss_gain_95"][0]
        assert (low > 0) is proven
