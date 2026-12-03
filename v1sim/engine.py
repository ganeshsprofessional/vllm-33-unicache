"""Builds the in-process `LLMEngine` driven by the simulator (doc 03 §4.7)."""

import os

from v1sim.config import SimConfig
from v1sim.executor import SimExecutor
from v1sim.worker import SimWorker
from vllm.engine.arg_utils import EngineArgs
from vllm.v1.engine.llm_engine import LLMEngine
from vllm.v1.metrics.loggers import StatLoggerFactory


def effective_max_model_len(cfg: SimConfig) -> int:
    """`cfg.max_model_len`, capped at what the cache budget can hold.

    The engine refuses to start unless one request of `max_model_len` tokens
    fits in the usable blocks (vllm/v1/core/kv_cache_planning.py:1416-1431);
    one block is the null block.
    """
    return min(cfg.max_model_len, (cfg.num_blocks - 1) * cfg.block_size)


def engine_args(cfg: SimConfig) -> EngineArgs:
    max_model_len = effective_max_model_len(cfg)
    return EngineArgs(
        model=cfg.model,
        skip_tokenizer_init=True,
        distributed_executor_backend=SimExecutor,
        block_size=cfg.block_size,
        num_gpu_blocks_override=cfg.num_blocks,
        enable_prefix_caching=True,
        enable_chunked_prefill=cfg.chunked_prefill,
        # With chunked prefill off, a prompt must fit in one step.
        max_num_batched_tokens=None if cfg.chunked_prefill else max_model_len,
        max_num_seqs=cfg.max_num_seqs,
        max_model_len=max_model_len,
        async_scheduling=False,
        disable_log_stats=False,
        enforce_eager=True,
        additional_config={"v1sim": {"timing": cfg.timing.to_dict()}},
    )


def build_engine(
    cfg: SimConfig, stat_loggers: list[StatLoggerFactory] | None = None
) -> LLMEngine:
    """Returns a lock-step engine whose executor is a `SimExecutor`.

    Raises:
        RuntimeError: If V1 multiprocessing is enabled.

    """
    if os.environ.get("VLLM_ENABLE_V1_MULTIPROCESSING", "1") != "0":
        # from_engine_args forces multiprocessing otherwise
        # (vllm/v1/engine/llm_engine.py:190-192).
        raise RuntimeError("set VLLM_ENABLE_V1_MULTIPROCESSING=0")
    return LLMEngine.from_engine_args(engine_args(cfg), stat_loggers=stat_loggers)


def sim_worker(engine: LLMEngine) -> SimWorker:
    """The engine's `SimWorker` (vllm/v1/engine/llm_engine.py:140-142)."""
    executor = engine.model_executor
    assert isinstance(executor, SimExecutor), type(executor)
    return executor.worker
