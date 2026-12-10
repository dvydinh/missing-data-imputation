"""Check the actual Colab work allocation against the archived Tier A scores."""

import json
import runpy
import sys
from pathlib import Path
from types import ModuleType

ROOT = Path(__file__).resolve().parents[2]


def test_tier_a_schedule_matches_completed_runs(monkeypatch):
    # The schedule is pure Python. Importing the study itself would require Colab and Drive.
    monkeypatch.setitem(sys.modules, "study", ModuleType("study"))
    worker = runpy.run_path(str(ROOT / "notebooks/workers/tier_a.py"))
    sources = json.loads((ROOT / "evidence/sources.json").read_text())
    runs = sources["core_and_grid_and_controls"]["runs"]
    panels = json.loads((ROOT / "evidence/tier_a_crps.json").read_text())["scores"]
    recorded = {
        (part, dataset, case, seed, method)
        for part, datasets in panels.items()
        for dataset, cases in datasets.items()
        for case, seeds in cases.items()
        for seed, methods in seeds.items()
        for method in methods
    }
    assert worker["BRANCH"] == {
        5: ("23A", ("24C", "24D", "24E", "24F")),
        10: ("23B", ("24A", "25A")),
    }
    scheduled = set()
    for lane in range(1, 11):
        jobs = [
            (part, dataset, case, str(seed), method)
            for dataset, seed, part, case, methods in worker["plan"](lane)
            for method in methods
        ]
        assert len(jobs) == runs[f"A{lane:02d}"]["score_count"]
        assert len(set(jobs)) == len(jobs)
        assert scheduled.isdisjoint(jobs)
        scheduled.update(jobs)

    assert len(scheduled) == 1320
    assert scheduled == recorded
