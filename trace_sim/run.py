import os

# Must be set before importing vllm to force single-process (InprocClient) mode
os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"
os.environ.setdefault("VLLM_CPU_KVCACHE_SPACE", "2")  # GiB

import argparse
import asyncio
import logging
import time

from vllm.engine.arg_utils import AsyncEngineArgs
from vllm.v1.engine.async_llm import AsyncLLM

from trace_sim.data_parser import load_task_configs
from trace_sim.simulator import AsyncTraceSimulator


def parse_args():
    parser = argparse.ArgumentParser(description="vLLM V1 AsyncLLM Trace Simulator")
    parser.add_argument("--task-config", type=str, required=True)
    parser.add_argument("--model", type=str, default="facebook/opt-125m")
    parser.add_argument("--max-model-len", type=int, default=512)
    parser.add_argument("--max-num-seqs", type=int, default=4)
    parser.add_argument("--block-size", type=int, default=32)
    parser.add_argument("--max-tokens-cap", type=int, default=16)
    parser.add_argument(
        "--log-level",
        type=str,
        default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
    )
    return parser.parse_args()


async def main():
    args = parse_args()
    logging.basicConfig(
        level=getattr(logging, args.log_level),
        format="%(asctime)s | %(levelname)-5s | %(name)s | %(message)s",
        datefmt="%H:%M:%S",
    )

    task_configs = load_task_configs(args.task_config)

    engine_args = AsyncEngineArgs(
        model=args.model,
        max_model_len=args.max_model_len,
        enforce_eager=True,
        max_num_seqs=args.max_num_seqs,
        block_size=args.block_size,
        enable_prefix_caching=True,
    )
    engine = AsyncLLM.from_engine_args(engine_args)
    simulator = AsyncTraceSimulator(
        engine=engine,
        task_configs=task_configs,
        max_model_len=args.max_model_len,
        max_tokens_cap=args.max_tokens_cap,
    )

    t0 = time.perf_counter()
    try:
        results = await simulator.run()
    finally:
        engine.shutdown()

    wall_time = time.perf_counter() - t0
    avg_lat = sum(r.latency_s for r in results) / len(results) if results else 0.0

    print("=" * 60)
    print(f"Completed requests : {len(results)}")
    print(f"Wall-clock time    : {wall_time:.3f}s")
    print(f"Simulated time     : {simulator.now():.3f}s")
    print(f"Avg req latency    : {avg_lat:.3f}s")
    print("=" * 60)


if __name__ == "__main__":
    asyncio.run(main())