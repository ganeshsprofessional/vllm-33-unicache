"""Per-request records, run summary and engine prefix-cache totals."""

import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from vllm.config import VllmConfig
from vllm.v1.metrics.loggers import StatLoggerBase


@dataclass
class RequestRecord:
    request_id: str
    session_id: str
    task: str
    turn: int
    prompt_len: int
    response_len: int
    cached_tokens: int
    arrival: float
    first_token: float
    finish: float
    num_admissions: int

    @property
    def qttft(self) -> float:
        return self.first_token - self.arrival


@dataclass
class PrefixTotals:
    requests: int = 0
    queries: int = 0
    hits: int = 0
    preempted_requests: int = 0
    preempted_queries: int = 0
    preempted_hits: int = 0


class PrefixStatsLogger(StatLoggerBase):
    """Sums the scheduler's `PrefixCacheStats` (vllm/v1/metrics/stats.py:122).

    Installed through `LLMEngine.from_engine_args(stat_loggers=...)`; the
    engine calls `record` once per step with that step's stats.
    """

    def __init__(self, vllm_config: VllmConfig, engine_index: int = 0) -> None:
        self.totals = PrefixTotals()
        self.last_scheduler_stats = None

    def record(
        self,
        scheduler_stats,
        iteration_stats,
        mm_cache_stats=None,
        engine_idx: int = 0,
    ) -> None:
        if scheduler_stats is None:
            return
        self.last_scheduler_stats = scheduler_stats
        s = scheduler_stats.prefix_cache_stats
        t = self.totals
        t.requests += s.requests
        t.queries += s.queries
        t.hits += s.hits
        t.preempted_requests += s.preempted_requests
        t.preempted_queries += s.preempted_queries
        t.preempted_hits += s.preempted_hits

    def log_engine_initialized(self) -> None:
        pass


def _dist(values: list[float]) -> dict:
    if not values:
        return {}
    a = np.asarray(values, dtype=float)
    return {
        "mean": float(a.mean()),
        "min": float(a.min()),
        "max": float(a.max()),
        "std": float(a.std()),
        "p50": float(np.percentile(a, 50)),
        "p90": float(np.percentile(a, 90)),
        "p99": float(np.percentile(a, 99)),
    }


def _hit_stats(records: list[RequestRecord]) -> dict:
    prompt = sum(r.prompt_len for r in records)
    cached = sum(r.cached_tokens for r in records)
    per_req = [r.cached_tokens / r.prompt_len for r in records]
    return {
        "num_requests": len(records),
        "prompt_tokens": prompt,
        "cached_tokens": cached,
        "hit_rate": cached / prompt if prompt else 0.0,
        "per_request_hit_rate": _dist(per_req),
    }


def summarize(
    records: list[RequestRecord],
    *,
    final_time: float,
    num_steps: int,
    wall_time: float,
    engine_prefix: PrefixTotals | None,
    num_evictions: int | None = None,
    block_size: int | None = None,
) -> dict:
    """Run summary with v0-like keys (UniCache/vllm/simulator/simulator.py:445-481)."""
    tasks = sorted({r.task for r in records})
    out = {
        "global": _hit_stats(records),
        "per_task": {t: _hit_stats([r for r in records if r.task == t]) for t in tasks},
        "qttft": _dist([r.qttft for r in records]),
        "qttft_per_task": {
            t: _dist([r.qttft for r in records if r.task == t]) for t in tasks
        },
        "num_preempted_requests": sum(r.num_admissions > 1 for r in records),
        "final_virtual_time": final_time,
        "num_steps": num_steps,
        "num_evictions": num_evictions,
        "block_size": block_size,
        "wall_time_s": wall_time,
    }
    if engine_prefix is not None:
        out["engine_prefix_cache"] = asdict(engine_prefix)
    return out


def write_requests(path: Path, records: list[RequestRecord]) -> None:
    with open(path, "w") as f:
        for r in records:
            f.write(json.dumps(asdict(r)) + "\n")
