"""Test 4: arrivals, session order and think times equal v0's."""

import hashlib

import numpy as np

from v1sim.config import load_tasks
from v1sim.tests.conftest import DEMO_CONFIG, make_task
from v1sim.trace import Session, Turn, load_sessions
from v1sim.workload import Workload


def test_first_turns_match_v0_transcription():
    tasks = load_tasks(DEMO_CONFIG)
    (task,) = tasks
    sessions = load_sessions(task)

    # Direct transcription of UniCache/vllm/simulator/simulator.py:221-229
    # and utils.py:61-70.
    data = list(sessions.values())
    np.random.default_rng(task.seed + task.task_id).shuffle(data)
    gen = np.random.default_rng(task.seed + task.task_id)
    expected_times = np.cumsum(gen.exponential(scale=1 / task.lambda_rate, size=20))

    wl = Workload(tasks, sessions)
    due = wl.pop_due(float("inf"))
    assert [d.session_id for d in due] == [s.id for s in data]
    assert [d.time for d in due] == [float(t) for t in expected_times]
    assert all(d.turn == 1 for d in due)


def test_think_time_matches_v0():
    task = make_task(mu=4.15, sigma=0.971, seed=42, task_id=3)
    turns = [Turn([1], [2]), Turn([1, 2, 3], [4]), Turn([1, 2, 3, 4, 5], [6])]
    sessions = {"s1": Session("s1", task.name, turns)}
    wl = Workload([task], sessions)
    wl.pop_due(float("inf"))

    # UniCache/vllm/simulator/simulator.py:128-131, :177-185, :391-399.
    h = int(hashlib.sha256(b"s1").hexdigest(), 16)
    rng = np.random.default_rng((h + 42 + 3 * 1000) % (2**32 - 1))
    w1 = rng.lognormal(mean=4.15, sigma=0.971)
    w2 = rng.lognormal(mean=4.15, sigma=0.971)

    d = wl.on_finished("s1", 1, now=10.0)
    assert (d.turn, d.time) == (2, 10.0 + w1)
    d = wl.on_finished("s1", 2, now=500.0)
    assert (d.turn, d.time) == (3, 500.0 + w2)
    assert wl.on_finished("s1", 3, now=900.0) is None


def test_zero_think_time():
    task = make_task()
    sessions = {"s": Session("s", task.name, [Turn([1], [2]), Turn([1, 2], [3])])}
    wl = Workload([task], sessions)
    wl.pop_due(float("inf"))
    assert wl.on_finished("s", 1, now=7.5).time == 7.5
