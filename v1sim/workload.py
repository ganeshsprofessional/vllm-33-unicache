"""Session arrivals and think times, identical to v0 (doc 03 §4.3)."""

import hashlib
import heapq
import itertools
from dataclasses import dataclass

import numpy as np

from v1sim.config import TaskSpec
from v1sim.trace import Session


def session_seed(session_id: str, base_seed: int) -> int:
    """v0's `stable_seed_from_str` (UniCache/vllm/simulator/simulator.py:128-131)."""
    h = hashlib.sha256(session_id.encode()).hexdigest()
    return (int(h, 16) + base_seed) % (2**32 - 1)


def poisson_arrivals(lambda_rate: float, n: int, seed: int) -> np.ndarray:
    """v0's `generate_poisson_requests` (UniCache/vllm/simulator/utils.py:61-70)."""
    rng = np.random.default_rng(seed)
    return np.cumsum(rng.exponential(scale=1 / lambda_rate, size=n))


@dataclass(frozen=True)
class Due:
    time: float
    session_id: str
    turn: int  # 1-based, as in v0's request ids


class Workload:
    """A heap of turns that are due, fed by session arrivals and completions."""

    def __init__(self, tasks: list[TaskSpec], sessions: dict[str, Session]) -> None:
        self.tasks = {t.name: t for t in tasks}
        self.sessions = sessions
        self._heap: list[tuple[float, int, str, int]] = []
        self._counter = itertools.count()
        self._rngs: dict[str, np.random.Generator] = {}
        for task in tasks:
            base = task.seed + task.task_id * 1000
            for sid, s in sessions.items():
                if s.task == task.name:
                    self._rngs[sid] = np.random.default_rng(session_seed(sid, base))
        self.first_arrivals: dict[str, float] = {}
        self._init_heap(tasks)

    def _init_heap(self, tasks: list[TaskSpec]) -> None:
        # UniCache/vllm/simulator/simulator.py:210-248.
        for task in tasks:
            task_sessions = [s for s in self.sessions.values() if s.task == task.name]
            rng = np.random.default_rng(task.seed + task.task_id)
            rng.shuffle(task_sessions)
            arrivals = poisson_arrivals(
                task.lambda_rate, len(task_sessions), task.seed + task.task_id
            )
            for s, t in zip(task_sessions, arrivals):
                self.first_arrivals[s.id] = float(t)
                self._push(float(t), s.id, 1)

    def _push(self, t: float, session_id: str, turn: int) -> None:
        heapq.heappush(self._heap, (t, next(self._counter), session_id, turn))

    def has_pending(self) -> bool:
        return bool(self._heap)

    def next_due(self) -> float | None:
        return self._heap[0][0] if self._heap else None

    def pop_due(self, now: float) -> list[Due]:
        """Pops every turn due at or before `now`, in heap order."""
        out = []
        while self._heap and self._heap[0][0] <= now:
            t, _, sid, turn = heapq.heappop(self._heap)
            out.append(Due(t, sid, turn))
        return out

    def think_time(self, session_id: str) -> float:
        task = self.tasks[self.sessions[session_id].task]
        if task.mu == 0.0 and task.sigma == 0.0:
            return 0.0
        return float(self._rngs[session_id].lognormal(mean=task.mu, sigma=task.sigma))

    def on_finished(self, session_id: str, turn: int, now: float) -> Due | None:
        """Schedules the next turn of a session; v0's `_maybe_schedule_next_turn`.

        `max_trace_duration` is ignored, as in v0 (simulator.py:400-402).
        """
        if turn >= len(self.sessions[session_id].turns):
            return None
        t = now + self.think_time(session_id)
        self._push(t, session_id, turn + 1)
        return Due(t, session_id, turn + 1)
