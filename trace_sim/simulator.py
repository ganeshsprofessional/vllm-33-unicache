import asyncio
import heapq
import itertools
import logging
import time

import numpy as np

from vllm import SamplingParams
from vllm.v1.engine.async_llm import AsyncLLM

from trace_sim.data_parser import load_sessions
from trace_sim.distributions import (
    generate_poisson_arrivals,
    sample_inter_turn_wait,
    stable_seed,
)
from trace_sim.types import RequestResult, TaskConfig, TraceEvent

logger = logging.getLogger("trace_sim.simulator")


class AsyncTraceSimulator:
    """
    Event-driven trace admission simulator targeting vLLM V1 AsyncLLM.
    Uses a min-heap for turn arrivals and fast-forwards idle gaps.
    """

    def __init__(
        self,
        engine: AsyncLLM,
        task_configs: list[TaskConfig],
        max_model_len: int,
        max_tokens_cap: int | None = None,
    ):
        self.engine = engine
        self.max_model_len = max_model_len
        self.max_tokens_cap = max_tokens_cap

        # Min-heap entries: (due_timestamp, tie_breaker, TraceEvent)
        self.heap: list[tuple[float, int, TraceEvent]] = []
        self._counter = itertools.count()

        self.sessions: dict[str, dict] = {}
        self.task_cfgs: dict[str, TaskConfig] = {}
        self.session_rngs: dict[str, np.random.Generator] = {}
        self.results: list[RequestResult] = []

        self._wall_start = 0.0
        self._clock_offset = 0.0

        self._init_heap(task_configs)

    def now(self) -> float:
        """Current simulation time (wall elapsed + fast-forwarded idle offsets)."""
        return (time.perf_counter() - self._wall_start) + self._clock_offset

    def _build_event(
        self, session: dict, turn_id: int, task_name: str
    ) -> TraceEvent | None:
        if turn_id > session["num_turns"]:
            return None

        turn_data = session[f"turn_{turn_id}"]
        session_id = str(session["id"])
        target_tokens = len(turn_data.get("response_ids", [])) or 32

        cap = (
            self.max_tokens_cap
            if self.max_tokens_cap is not None
            else max(1, self.max_model_len // 2)
        )
        max_tokens = min(target_tokens, cap)

        return TraceEvent(
            request_id=f"id_{session_id}_turn_{turn_id}",
            session_id=session_id,
            turn_id=turn_id,
            task_name=task_name,
            prompt=turn_data["input_text"],
            max_tokens=max_tokens,
        )

    def _init_heap(self, task_configs: list[TaskConfig]) -> None:
        for cfg in task_configs:
            self.task_cfgs[cfg.name] = cfg
            sessions = load_sessions(cfg.data_path, cfg.max_record)

            rng = np.random.default_rng(cfg.seed + cfg.task_id)
            rng.shuffle(sessions)

            arrivals = generate_poisson_arrivals(
                lambda_rate=cfg.lambda_rate,
                num_sessions=len(sessions),
                seed=cfg.seed + cfg.task_id,
            )

            for session, ts in zip(sessions, arrivals):
                sid = str(session["id"])
                self.sessions[sid] = session
                self.session_rngs[sid] = np.random.default_rng(
                    stable_seed(sid, base_seed=cfg.seed + cfg.task_id * 1000)
                )
                ev = self._build_event(session, turn_id=1, task_name=cfg.name)
                if ev is not None:
                    heapq.heappush(self.heap, (float(ts), next(self._counter), ev))

            if len(arrivals) > 0:
                logger.info(
                    "Task=%s | sessions=%d | arrival window=[%.2fs, %.2fs]",
                    cfg.name,
                    len(sessions),
                    arrivals[0],
                    arrivals[-1],
                )
        logger.info("Heap initialized with %d turn-1 events.", len(self.heap))

    async def _admit_and_run(
        self, ev: TraceEvent, due_ts: float
    ) -> tuple[TraceEvent, bool]:
        admit_ts = self.now()
        params = SamplingParams(temperature=0.0, max_tokens=ev.max_tokens)

        t0 = time.perf_counter()
        final_text = ""
        try:
            async for output in self.engine.generate(
                prompt=ev.prompt,
                sampling_params=params,
                request_id=ev.request_id,
            ):
                if output.finished:
                    final_text = output.outputs[0].text
        except ValueError as e:
            logger.warning("[SKIP] %s | %s", ev.request_id, e)
            return ev, False

        latency = time.perf_counter() - t0
        finish_ts = self.now()
        self.results.append(
            RequestResult(
                request_id=ev.request_id,
                session_id=ev.session_id,
                turn_id=ev.turn_id,
                due_time=due_ts,
                admit_time=admit_ts,
                finish_time=finish_ts,
                latency_s=latency,
                output_text=final_text,
            )
        )
        logger.info(
            "[DONE] %s | lat=%.3fs | sim_t=%.2fs | out=%r",
            ev.request_id,
            latency,
            finish_ts,
            final_text[:50],
        )
        return ev, True

    def _schedule_next_turn(self, ev: TraceEvent) -> None:
        session = self.sessions[ev.session_id]
        next_ev = self._build_event(session, ev.turn_id + 1, ev.task_name)
        if next_ev is None:
            logger.debug("Session %s completed all turns.", ev.session_id)
            return

        cfg = self.task_cfgs[ev.task_name]
        wait_time = sample_inter_turn_wait(
            self.session_rngs[ev.session_id], cfg.mu, cfg.sigma
        )
        next_ts = self.now() + wait_time

        if cfg.max_trace_duration > 0 and next_ts > cfg.max_trace_duration:
            logger.debug(
                "[DROP] %s | next_ts=%.2fs exceeds max_trace_duration=%.2fs",
                next_ev.request_id,
                next_ts,
                cfg.max_trace_duration,
            )
            return

        heapq.heappush(self.heap, (next_ts, next(self._counter), next_ev))
        logger.debug(
            "[PUSH] %s | due=%.2fs (wait=%.2fs)",
            next_ev.request_id,
            next_ts,
            wait_time,
        )

    async def run(self) -> list[RequestResult]:
        self._wall_start = time.perf_counter()
        in_flight: set[asyncio.Task] = set()

        while self.heap or in_flight:
            # 1. Admit all events whose timestamp <= current sim time
            while self.heap and self.heap[0][0] <= self.now():
                due_ts, _, ev = heapq.heappop(self.heap)
                logger.info(
                    "[ADMIT] %s | due=%.2fs | sim_t=%.2fs | in_flight=%d | heap=%d",
                    ev.request_id,
                    due_ts,
                    self.now(),
                    len(in_flight) + 1,
                    len(self.heap),
                )
                task = asyncio.create_task(self._admit_and_run(ev, due_ts))
                in_flight.add(task)

            # 2. Fast-forward clock if idle and future events remain
            if not in_flight and self.heap:
                next_ts = self.heap[0][0]
                jump = next_ts - self.now()
                if jump > 0:
                    logger.info(
                        "[JUMP] Idle -> advancing clock by %.2fs to sim_t=%.2fs",
                        jump,
                        next_ts,
                    )
                    self._clock_offset += jump
                continue

            # 3. Wait for either a completion or the next heap arrival
            timeout = max(0.0, self.heap[0][0] - self.now()) if self.heap else None
            done, in_flight = await asyncio.wait(
                in_flight, timeout=timeout, return_when=asyncio.FIRST_COMPLETED
            )

            # 4. Schedule follow-up turns for completed requests
            for task in done:
                ev, ok = task.result()
                if ok:
                    self._schedule_next_turn(ev)

        return self.results