import os

# Must be set before importing vllm to force single-process (InprocClient) mode
os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"
os.environ.setdefault("VLLM_CPU_KVCACHE_SPACE", "2")  # GiB

import argparse
import asyncio
import hashlib
import heapq
import itertools
import json
import logging
import time
from dataclasses import dataclass

import numpy as np
import yaml

from vllm import SamplingParams
from vllm.engine.arg_utils import AsyncEngineArgs
from vllm.v1.engine.async_llm import AsyncLLM

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-5s | %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("trace_scheduler")


@dataclass
class TraceEvent:
    session_id: str
    turn_id: int
    task_name: str
    prompt: str
    max_tokens: int


def generate_poisson_requests(lambda_rate: float, num_sessions: int, seed=None):
    """Generate session arrival times using a Poisson process."""
    rng = np.random.default_rng(seed)
    inter_arrival_times = rng.exponential(scale=1.0 / lambda_rate,
                                          size=num_sessions)
    return np.cumsum(inter_arrival_times)


def stable_seed(s: str, base_seed: int = 0) -> int:
    h = hashlib.sha256(s.encode()).hexdigest()
    return (int(h, 16) + base_seed) % (2**32 - 1)


def load_sessions(data_path: str, max_record: int = -1) -> list[dict]:
    sessions = []
    with open(data_path, "r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            sessions.append(list(json.loads(line).values())[0])
            if max_record > 0 and len(sessions) >= max_record:
                break
    return sessions


class MiniTraceScheduler:
    def __init__(self, engine: AsyncLLM, task_configs: list[dict], max_model_len: int):
        self.engine = engine
        self.max_model_len = max_model_len

        self.heap: list[tuple[float, int, TraceEvent]] = []
        self._counter = itertools.count()

        self.sessions: dict[str, dict] = {}
        self.task_cfgs: dict[str, dict] = {}
        self.session_rngs: dict[str, np.random.Generator] = {}
        self.results: list[dict] = []

        # Simulation clock offset: sim_time = (perf_counter() - t0) + clock_offset
        self._wall_start = 0.0
        self._clock_offset = 0.0

        self._init_heap(task_configs)

    def now(self) -> float:
        return (time.perf_counter() - self._wall_start) + self._clock_offset

    def _build_event(self, session: dict, turn_id: int, task_name: str) -> TraceEvent | None:
        if turn_id > session["num_turns"]:
            return None
        turn_data = session[f"turn_{turn_id}"]
        target_tokens = len(turn_data.get("response_ids", [])) or 32
        max_tokens = min(target_tokens, max(1, self.max_model_len // 2))
        return TraceEvent(
            session_id=str(session["id"]),
            turn_id=turn_id,
            task_name=task_name,
            prompt=turn_data["input_text"],
            max_tokens=max_tokens,
        )

    def _init_heap(self, task_configs: list[dict]):
        for task_cfg in task_configs:
            task_name = task_cfg["name"]
            self.task_cfgs[task_name] = task_cfg

            sessions = load_sessions(
                task_cfg["data_path"], task_cfg.get("max_record", -1)
            )
            rng = np.random.default_rng(task_cfg["seed"] + task_cfg["task_id"])
            rng.shuffle(sessions)

            arrivals = generate_poisson_requests(
                lambda_rate=task_cfg["lambda_rate"],
                num_sessions=len(sessions),
                seed=task_cfg["seed"] + task_cfg["task_id"],
            )

            for session, ts in zip(sessions, arrivals):
                sid = str(session["id"])
                self.sessions[sid] = session
                self.session_rngs[sid] = np.random.default_rng(
                    stable_seed(sid, task_cfg["seed"] + task_cfg["task_id"] * 1000)
                )
                ev = self._build_event(session, turn_id=1, task_name=task_name)
                if ev is not None:
                    heapq.heappush(self.heap, (float(ts), next(self._counter), ev))

            logger.info(
                "Loaded task=%s | sessions=%d | first_ts=%.2fs | last_ts=%.2fs",
                task_name, len(sessions), arrivals[0], arrivals[-1],
            )
        logger.info("Heap initialized with %d turn-1 events.", len(self.heap))

    async def _execute_event(self, ev: TraceEvent) -> tuple[TraceEvent, bool]:
        req_id = f"id_{ev.session_id}_turn_{ev.turn_id}"
        params = SamplingParams(temperature=0.0, max_tokens=ev.max_tokens)

        t0 = time.perf_counter()
        final_text = ""
        try:
            async for output in self.engine.generate(
                prompt=ev.prompt,
                sampling_params=params,
                request_id=req_id,
            ):
                if output.finished:
                    final_text = output.outputs[0].text
        except ValueError as e:
            logger.warning("[SKIP] %s | %s", req_id, e)
            return ev, False

        latency = time.perf_counter() - t0
        self.results.append({
            "request_id": req_id,
            "latency_s": round(latency, 4),
            "output": final_text,
        })
        logger.info(
            "[DONE] %s | lat=%.3fs | sim_t=%.2fs | out=%r",
            req_id, latency, self.now(), final_text[:50],
        )
        return ev, True

    def _schedule_next_turn(self, ev: TraceEvent):
        session = self.sessions[ev.session_id]
        next_ev = self._build_event(session, ev.turn_id + 1, ev.task_name)
        if next_ev is None:
            logger.debug("Session %s finished all turns.", ev.session_id)
            return

        cfg = self.task_cfgs[ev.task_name]
        mu, sigma = cfg.get("mu", 0.0), cfg.get("sigma", 0.0)
        wait_time = (
            float(self.session_rngs[ev.session_id].lognormal(mean=mu, sigma=sigma))
            if (mu != 0.0 or sigma != 0.0)
            else 0.0
        )
        next_ts = self.now() + wait_time
        heapq.heappush(self.heap, (next_ts, next(self._counter), next_ev))
        logger.debug(
            "[PUSH] id_%s_turn_%d | scheduled_t=%.2fs (wait=%.2fs)",
            next_ev.session_id, next_ev.turn_id, next_ts, wait_time,
        )

    async def run(self):
        self._wall_start = time.perf_counter()
        in_flight: set[asyncio.Task] = set()

        while self.heap or in_flight:
            # 1. Dispatch all due events from the min-heap
            while self.heap and self.heap[0][0] <= self.now():
                ts, _, ev = heapq.heappop(self.heap)
                logger.info(
                    "[FEED] id_%s_turn_%d | due=%.2fs | sim_t=%.2fs | in_flight=%d | heap=%d",
                    ev.session_id, ev.turn_id, ts, self.now(), len(in_flight) + 1, len(self.heap),
                )
                task = asyncio.create_task(self._execute_event(ev))
                in_flight.add(task)

            # 2. If engine is idle, fast-forward clock to the next heap event
            if not in_flight and self.heap:
                next_ts = self.heap[0][0]
                jump = next_ts - self.now()
                if jump > 0:
                    logger.info(
                        "[JUMP] Idle -> fast-forwarding clock by %.2fs (to sim_t=%.2fs)",
                        jump, next_ts,
                    )
                    self._clock_offset += jump
                continue

            # 3. Wait for either a running request to finish OR next heap event to be due
            timeout = max(0.0, self.heap[0][0] - self.now()) if self.heap else None
            done, in_flight = await asyncio.wait(
                in_flight, timeout=timeout, return_when=asyncio.FIRST_COMPLETED
            )

            # 4. Schedule next turns for completed requests
            for task in done:
                ev, ok = task.result()
                if ok:
                    self._schedule_next_turn(ev)


async def main(task_config_path: str):
    with open(task_config_path, "r", encoding="utf-8") as f:
        task_configs = yaml.safe_load(f)["tasks"]

    engine_args = AsyncEngineArgs(
        model="facebook/opt-125m",
        # model="google/gemma-4-E2B-it",
        max_model_len=2**9,
        enforce_eager=True,
        max_num_seqs=4,
        block_size=32,
        enable_prefix_caching=True,
    )
    engine = AsyncLLM.from_engine_args(engine_args)
    scheduler = MiniTraceScheduler(engine, task_configs, engine_args.max_model_len)

    t0 = time.perf_counter()
    try:
        await scheduler.run()
    finally:
        engine.shutdown()

    wall_time = time.perf_counter() - t0
    results = scheduler.results
    avg_lat = sum(r["latency_s"] for r in results) / len(results) if results else 0.0

    print("=" * 60)
    print(f"Completed requests : {len(results)}")
    print(f"Wall-clock time    : {wall_time:.3f}s")
    print(f"Simulated time     : {scheduler.now():.3f}s")
    print(f"Avg req latency    : {avg_lat:.3f}s")
    print("=" * 60)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--task-config", type=str, required=True)
    parser.add_argument("--log-level", type=str, default="INFO",
                        choices=["DEBUG", "INFO", "WARNING"])
    args = parser.parse_args()
    logger.setLevel(getattr(logging, args.log_level))
    asyncio.run(main(args.task_config))