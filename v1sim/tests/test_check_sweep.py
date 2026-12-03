"""The run validator passes on real runs and fails on corrupted ones; sweep."""

import csv
import json

from v1sim import check, sweep
from v1sim.config import SimConfig
from v1sim.run import run
from v1sim.tests.conftest import DEMO_CONFIG


def test_check_passes_then_catches_tampering(tmp_path):
    for blocks in (10000, 150):
        cfg = SimConfig(num_blocks=blocks, task_config=str(DEMO_CONFIG))
        _, out = run(cfg, tmp_path / str(blocks), step_log=True)
        assert check.main([str(out)]) == 0

    path = tmp_path / "10000" / "requests.jsonl"
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    rows[3]["cached_tokens"] += 32
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    assert check.main([str(tmp_path / "10000")]) == 1


def test_sweep_writes_monotone_table(tmp_path):
    out = tmp_path / "sweep"
    sweep.main(
        [
            "--task-config",
            str(DEMO_CONFIG),
            "--num-blocks",
            "150",
            "1000",
            "--out",
            str(out),
        ]
    )
    with open(out / "sweep.csv") as f:
        rows = list(csv.DictReader(f))
    assert [int(r["blocks"]) for r in rows] == [150, 1000]
    assert float(rows[0]["hit_rate"]) < float(rows[1]["hit_rate"])
    assert (out / "sweep.md").read_text().startswith("| blocks |")
    assert (out / "150" / "summary.json").exists()
