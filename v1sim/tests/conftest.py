import os

import pytest

os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"

from v1sim.config import REPO_ROOT, SimConfig, TaskSpec  # noqa: E402
from v1sim.trace import Session, Turn  # noqa: E402

DEMO_CONFIG = REPO_ROOT / "UniCache" / "demo" / "tasks_config.yaml"
BLOCK = 32


def make_task(name: str = "t", task_id: int = 0, **kw) -> TaskSpec:
    params = dict(
        data_path="unused",
        lambda_rate=0.01,
        mu=0,
        sigma=0,
        max_trace_duration=-1,
        seed=42,
        max_record=None,
    )
    params.update(kw)
    return TaskSpec(name=name, task_id=task_id, **params)


def seq(start: int, n: int) -> list[int]:
    return list(range(start, start + n))


def run_sim(cfg: SimConfig, tasks, sessions):
    from v1sim.driver import Simulator

    sim = Simulator(cfg, tasks, sessions)
    sim.run()
    return sim


@pytest.fixture(scope="session")
def golden_sessions() -> dict[str, Session]:
    """Three sessions: A and B share a 70-token system prompt, C is unrelated.

    A has two turns; turn 2 extends turn 1's prompt and response.
    """
    system = seq(1000, 70)
    a1 = system + seq(2000, 20)  # 90 tokens
    ra1 = seq(3000, 10)
    a2 = a1 + ra1 + seq(4000, 30)  # 130 tokens
    b1 = system + seq(5000, 25)  # 95 tokens
    c1 = seq(6000, 50)
    return {
        "A": Session("A", "t", [Turn(a1, ra1), Turn(a2, seq(3100, 5))]),
        "B": Session("B", "t", [Turn(b1, seq(5100, 8))]),
        "C": Session("C", "t", [Turn(c1, seq(6100, 4))]),
    }
