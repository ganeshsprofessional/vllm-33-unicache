"""The simulation loop (paper §3, Algorithm 3; doc 03 §4.8)."""

import time
from dataclasses import dataclass

from v1sim.config import SimConfig, TaskSpec
from v1sim.engine import build_engine, effective_max_model_len, sim_worker
from v1sim.metrics import PrefixStatsLogger, RequestRecord
from v1sim.trace import Session
from v1sim.worker import REQUEST_ID_KEY, RESPONSE_KEY
from v1sim.workload import Workload
from vllm import SamplingParams
from vllm.sampling_params import RequestOutputKind


def request_id(session_id: str, turn: int) -> str:
    """v0's request id (UniCache/vllm/simulator/simulator.py:85)."""
    return f"id_{session_id}_turn_{turn}"


@dataclass
class _Pending:
    session_id: str
    turn: int
    arrival: float
    prompt_len: int
    response_len: int


class Simulator:
    """Replays sessions through a lock-step `LLMEngine` on a virtual clock."""

    def __init__(
        self,
        cfg: SimConfig,
        tasks: list[TaskSpec],
        sessions: dict[str, Session],
        step_log: bool = False,
    ) -> None:
        self.cfg = cfg
        self.tasks = {t.name: t for t in tasks}
        self.sessions = sessions
        self.max_len = effective_max_model_len(cfg)
        self._check_fits()
        self.workload = Workload(tasks, sessions)
        self._loggers: list[PrefixStatsLogger] = []

        def factory(vllm_config, engine_index=0):
            logger = PrefixStatsLogger(vllm_config, engine_index)
            self._loggers.append(logger)
            return logger

        self.engine = build_engine(cfg, stat_loggers=[factory])
        self.worker = sim_worker(self.engine)
        self.clock = self.worker.clock
        self.records: list[RequestRecord] = []
        self.wall_time = 0.0
        self._pending: dict[str, _Pending] = {}
        self.step_log: list[dict] | None = [] if step_log else None
        self.num_evictions = 0
        self.block_pool = (
            self.engine.engine_core.engine_core.scheduler.kv_cache_manager.block_pool
        )
        self._count_evictions()

    def _count_evictions(self) -> None:
        """Counts evictions without changing them.

        Wraps this pool instance's `_maybe_evict_cached_block`
        (vllm/v1/core/block_pool.py:765-787), which returns True when a cached
        block loses its hash. It is a private method, so re-check the line if
        vLLM is updated.
        """
        pool = self.block_pool
        evict = pool._maybe_evict_cached_block

        def counting_evict(block):
            evicted = evict(block)
            self.num_evictions += evicted
            return evicted

        pool._maybe_evict_cached_block = counting_evict

    def _log_step(self, finished: list[str]) -> None:
        last = self.worker.last_step
        sched = self.prefix_logger.last_scheduler_stats if self.prefix_logger else None
        self.step_log.append(
            {
                "step": self.worker.stats.num_steps,
                "t": self.clock.now(),
                "dt": last.dt,
                "prefill_reqs": last.num_prefill_reqs,
                "decode_reqs": last.num_decode_reqs,
                "scheduled_tokens": last.num_scheduled_tokens,
                "cached_tokens_admitted": last.num_cached_tokens_admitted,
                "running": sched.num_running_reqs if sched else None,
                "waiting": sched.num_waiting_reqs if sched else None,
                "free_blocks": self.block_pool.get_num_free_blocks(),
                "cached_blocks": len(self.block_pool.cached_block_hash_to_block),
                "evictions_total": self.num_evictions,
                "finished": finished,
            }
        )

    @property
    def prefix_logger(self) -> PrefixStatsLogger | None:
        return self._loggers[0] if self._loggers else None

    def _check_fits(self) -> None:
        for s in self.sessions.values():
            for k, turn in enumerate(s.turns, 1):
                total = len(turn.input_ids) + len(turn.response_ids)
                if total > self.max_len:
                    raise ValueError(
                        f"{request_id(s.id, k)} needs {total} tokens but the "
                        f"engine holds at most {self.max_len} "
                        f"({self.cfg.num_blocks} blocks x {self.cfg.block_size}, "
                        f"max_model_len {self.cfg.max_model_len})"
                    )

    def _params(self, rid: str, session: Session, turn: int) -> SamplingParams:
        response = session.turns[turn - 1].response_ids
        task = self.tasks[session.task]
        return SamplingParams(
            max_tokens=len(response),
            ignore_eos=True,
            temperature=0,
            detokenize=False,
            output_kind=RequestOutputKind.FINAL_ONLY,
            extra_args={
                RESPONSE_KEY: response,
                REQUEST_ID_KEY: rid,
                "task": task.name,
                "task_type": task.task_type,
            },
        )

    def _admit(self, session_id: str, turn: int, t: float) -> None:
        session = self.sessions[session_id]
        data = session.turns[turn - 1]
        rid = request_id(session_id, turn)
        self.engine.add_request(
            rid,
            {"prompt_token_ids": data.input_ids},
            self._params(rid, session, turn),
            arrival_time=t,
            session_id=session_id,
        )
        self._pending[rid] = _Pending(
            session_id, turn, t, len(data.input_ids), len(data.response_ids)
        )

    def _on_finished(self, out) -> None:
        rid = out.request_id
        p = self._pending.pop(rid)
        tokens = list(out.outputs[0].token_ids)
        expected = self.sessions[p.session_id].turns[p.turn - 1].response_ids
        if tokens != expected:
            raise RuntimeError(f"{rid}: replayed tokens differ from the trace")
        wrec = self.worker.take_record(rid)
        cached = out.num_cached_tokens or 0
        if cached != wrec.cached_at_admission:
            raise RuntimeError(
                f"{rid}: engine reports {cached} cached tokens, worker saw "
                f"{wrec.cached_at_admission} at admission"
            )
        now = self.clock.now()
        self.records.append(
            RequestRecord(
                request_id=rid,
                session_id=p.session_id,
                task=self.sessions[p.session_id].task,
                turn=p.turn,
                prompt_len=p.prompt_len,
                response_len=p.response_len,
                cached_tokens=cached,
                arrival=p.arrival,
                first_token=wrec.first_token_time,
                finish=now,
                num_admissions=wrec.num_admissions,
            )
        )
        self.workload.on_finished(p.session_id, p.turn, now)

    def run(self) -> list[RequestRecord]:
        """Runs until every turn of every session has finished."""
        start = time.perf_counter()
        engine, workload, clock = self.engine, self.workload, self.clock
        idle_steps = 0
        while workload.has_pending() or engine.has_unfinished_requests():
            for due in workload.pop_due(clock.now()):
                self._admit(due.session_id, due.turn, due.time)
            if engine.has_unfinished_requests():
                before = (clock.now(), self.worker.stats.num_steps)
                outputs = engine.step()
                finished = [o.request_id for o in outputs if o.finished]
                for out in outputs:
                    if out.finished:
                        self._on_finished(out)
                if self.step_log is not None:
                    self._log_step(finished)
                progressed = outputs or before != (
                    clock.now(),
                    self.worker.stats.num_steps,
                )
                idle_steps = 0 if progressed else idle_steps + 1
                if idle_steps >= 2:
                    raise RuntimeError(
                        f"no progress at t={clock.now()} with "
                        f"{engine.get_num_unfinished_requests()} unfinished "
                        "requests; is a request larger than the cache budget?"
                    )
            else:
                nxt = workload.next_due()
                assert nxt is not None
                clock.jump_to(max(nxt, clock.now()))
        self.wall_time = time.perf_counter() - start
        return self.records
