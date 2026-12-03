"""CLI: `python -m v1sim.run --task-config PATH --num-blocks N` (doc 03 §4.10)."""

import argparse
import json
import time
from pathlib import Path

import yaml

from v1sim.config import DEFAULT_MODEL, SimConfig, load_tasks
from v1sim.metrics import summarize, write_requests
from v1sim.timing import TimingModel


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    # Defaults are v0's (UniCache/run_simulation.py:31-82), except the block
    # size, which must be a multiple of 32 (user requirement, 2026-12-03).
    p = argparse.ArgumentParser(prog="python -m v1sim.run")
    p.add_argument("--task-config", required=True)
    p.add_argument("--num-blocks", type=int, required=True)
    p.add_argument("--block-size", type=int, default=32)
    p.add_argument("--max-num-seqs", type=int, default=32)
    p.add_argument("--max-model-len", type=int, default=131072)
    p.add_argument("--chunked-prefill", action="store_true")
    p.add_argument("--prefill-len", choices=["full", "scheduled"], default="full")
    p.add_argument("--prefill-a", type=float, default=3.9e-05)
    p.add_argument("--prefill-b", type=float, default=0.997)
    p.add_argument("--prefill-c", type=float, default=1.014)
    p.add_argument("--tpot", type=float, default=0.01)
    p.add_argument("--output-dir", default="results")
    p.add_argument(
        "--run-dir",
        help="exact directory for this run's files; default "
        "OUTPUT_DIR/{num_blocks}_lru_{timestamp}",
    )
    p.add_argument(
        "--step-log",
        action="store_true",
        help="also write steps.jsonl (one row per step)",
    )
    p.add_argument("--model", default=str(DEFAULT_MODEL))
    return p.parse_args(argv)


def config_from_args(args: argparse.Namespace) -> SimConfig:
    return SimConfig(
        num_blocks=args.num_blocks,
        task_config=args.task_config,
        block_size=args.block_size,
        max_num_seqs=args.max_num_seqs,
        max_model_len=args.max_model_len,
        chunked_prefill=args.chunked_prefill,
        timing=TimingModel(
            a=args.prefill_a,
            b=args.prefill_b,
            c=args.prefill_c,
            tpot=args.tpot,
            prefill_len=args.prefill_len,
        ),
        model=args.model,
        output_dir=args.output_dir,
    )


def run(
    cfg: SimConfig, out_dir: Path | None = None, step_log: bool = False
) -> tuple[dict, Path | None]:
    """Runs one simulation; writes results into `out_dir` if given."""
    # Imported here so `--help` does not import vLLM.
    from v1sim.driver import Simulator
    from v1sim.trace import load_sessions

    assert cfg.task_config is not None
    tasks = load_tasks(cfg.task_config)
    config_dir = Path(cfg.task_config).resolve().parent
    sessions = {}
    for task in tasks:
        loaded = load_sessions(task, config_dir)
        if dup := sessions.keys() & loaded.keys():
            raise ValueError(f"sessions in more than one task: {sorted(dup)[:5]}")
        sessions.update(loaded)

    sim = Simulator(cfg, tasks, sessions, step_log=step_log)
    records = sim.run()
    logger = sim.prefix_logger
    summary = summarize(
        records,
        final_time=sim.clock.now(),
        num_steps=sim.worker.stats.num_steps,
        wall_time=sim.wall_time,
        engine_prefix=logger.totals if logger else None,
        num_evictions=sim.num_evictions,
        block_size=cfg.block_size,
    )
    if out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=False)
        write_requests(out_dir / "requests.jsonl", records)
        with open(out_dir / "summary.json", "w") as f:
            json.dump(summary, f, indent=2)
        with open(out_dir / "args.json", "w") as f:
            json.dump(cfg.to_dict(), f, indent=2)
        with open(out_dir / "config_out.yaml", "w") as f:
            yaml.safe_dump({"tasks": [t.__dict__ for t in tasks]}, f)
        if sim.step_log is not None:
            with open(out_dir / "steps.jsonl", "w") as f:
                for row in sim.step_log:
                    f.write(json.dumps(row) + "\n")
    return summary, out_dir


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    cfg = config_from_args(args)
    if args.run_dir:
        out_dir = Path(args.run_dir)
    else:
        # v0 names the directory {num_blocks}_{policy}_{timestamp}
        # (UniCache/run_simulation.py:167-169).
        stamp = time.strftime("%Y%m%d_%H%M%S")
        out_dir = Path(cfg.output_dir) / f"{cfg.num_blocks}_{cfg.policy}_{stamp}"
    summary, _ = run(cfg, out_dir, step_log=args.step_log)
    g = summary["global"]
    print(
        f"requests={g['num_requests']} hit_rate={g['hit_rate']:.4f} "
        f"qttft_mean={summary['qttft'].get('mean', 0):.3f}s "
        f"evictions={summary['num_evictions']} "
        f"preempted={summary['num_preempted_requests']} "
        f"virtual_time={summary['final_virtual_time']:.1f}s "
        f"wall={summary['wall_time_s']:.1f}s -> {out_dir}"
    )


if __name__ == "__main__":
    main()
