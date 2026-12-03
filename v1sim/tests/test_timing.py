"""S3 and test 5: clock, timing model, and timing of a lone request."""

import pytest

from v1sim.clock import VirtualClock
from v1sim.config import SimConfig
from v1sim.tests.conftest import make_task, run_sim, seq
from v1sim.timing import TimingModel
from v1sim.trace import Session, Turn


def test_clock():
    c = VirtualClock()
    c.advance(1.5)
    c.jump_to(2.0)
    assert c.now() == 2.0
    with pytest.raises(ValueError):
        c.advance(-1)
    with pytest.raises(ValueError):
        c.jump_to(1.0)


def test_step_time():
    tm = TimingModel(a=1.0, b=1.0, c=1.0, tpot=0.5)
    assert tm.step_time([(100, 10), (50, 50)], has_decode=True) == 2 * 100
    assert tm.step_time([], has_decode=True) == 0.5
    assert tm.step_time([], has_decode=False) == 0.0
    sched = TimingModel(a=1.0, b=1.0, c=1.0, prefill_len="scheduled")
    assert sched.step_time([(100, 10), (50, 50)], has_decode=False) == 2 * 50


def test_lone_request_timing():
    prompt_len, resp_len = 70, 5
    task = make_task()
    sessions = {
        "s": Session("s", task.name, [Turn(seq(100, prompt_len), seq(9, resp_len))])
    }
    cfg = SimConfig(num_blocks=64)
    sim = run_sim(cfg, [task], sessions)
    (rec,) = sim.records
    tm = cfg.timing
    prefill = tm.a * 1**tm.b * prompt_len**tm.c
    assert rec.first_token == pytest.approx(rec.arrival + prefill)
    assert rec.finish == pytest.approx(rec.arrival + prefill + (resp_len - 1) * tm.tpot)
    assert sim.worker.stats.num_steps == resp_len
