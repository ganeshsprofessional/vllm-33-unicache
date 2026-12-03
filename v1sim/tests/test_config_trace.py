"""S1: task configs, block-size rule and trace loading."""

import pytest

from v1sim.config import REPO_ROOT, SimConfig, load_tasks
from v1sim.tests.conftest import DEMO_CONFIG
from v1sim.trace import load_sessions, parse_session


def test_demo_trace_loads():
    (task,) = load_tasks(DEMO_CONFIG)
    assert task.name == "ShareGPT-Multi-Turn" and task.max_record == 20
    sessions = load_sessions(task)
    assert len(sessions) == 20
    assert sum(len(s.turns) for s in sessions.values()) == 82
    first = next(iter(sessions.values()))
    assert first.id == "ShareGPT-multi-turn-QWJhYvA_0"
    assert len(first.turns) == 6
    assert len(first.turns[0].input_ids) == 70
    assert len(first.turns[0].response_ids) == 245


def test_hybrid_config_loads():
    path = REPO_ROOT / "UniCache/TaskData/Hybrid/test1/tasks_config.yaml"
    tasks = load_tasks(path)
    assert len(tasks) == 6
    chat = next(t for t in tasks if t.name.startswith("ShareGPT"))
    assert (chat.mu, chat.sigma) == (4.15, 0.971)


def test_unknown_key_rejected(tmp_path):
    p = tmp_path / "c.yaml"
    p.write_text(
        "tasks:\n  - {name: x, task_id: 0, data_path: d, lambda_rate: 1, mu: 0,"
        " sigma: 0, max_trace_duration: -1, seed: 1, max_record: 1, bogus: 2}\n"
    )
    with pytest.raises(ValueError, match="bogus"):
        load_tasks(p)


@pytest.mark.parametrize("bs", [8, 16, 48, 0])
def test_block_size_must_be_multiple_of_32(bs):
    with pytest.raises(ValueError, match="multiple of 32"):
        SimConfig(num_blocks=100, block_size=bs)


@pytest.mark.parametrize("bs", [32, 64, 128])
def test_block_size_multiples_accepted(bs):
    assert SimConfig(num_blocks=100, block_size=bs).block_size == bs


def test_inconsistent_session_rejected():
    raw = {"id": "s", "num_turns": 2, "turn_1": {"input_ids": [1], "response_ids": [2]}}
    with pytest.raises(ValueError, match="missing turn_2"):
        parse_session("s", raw, "t")
    raw = {"id": "s", "num_turns": 1, "turn_1": {"input_ids": [1], "response_ids": []}}
    with pytest.raises(ValueError, match="empty"):
        parse_session("s", raw, "t")
