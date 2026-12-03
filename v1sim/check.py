"""Validates a finished run directory against the trace, independently.

`python -m v1sim.check RUN_DIR` re-derives what it can from the trace and
v0's formulas, without the simulator's workload or worker code, and prints
one PASS/FAIL line per check. Exit status 1 if any check fails.
"""

import argparse
import hashlib
import json
import math
import sys
from pathlib import Path

import numpy as np

from v1sim.config import load_tasks
from v1sim.trace import load_sessions

EPS = 1e-9


def _read_jsonl(path: Path) -> list[dict]:
    with open(path) as f:
        return [json.loads(line) for line in f]


class Report:
    def __init__(self) -> None:
        self.failed = 0

    def check(self, name: str, ok: bool, detail: str = "") -> None:
        self.failed += not ok
        print(
            f"{'PASS' if ok else 'FAIL'}  {name}" + (f"  [{detail}]" if detail else "")
        )


def _block_keys(tokens: list[int], block: int) -> list[int]:
    """Chained keys of the full blocks of `tokens` (prefix identity)."""
    keys, prev = [], 0
    for i in range(len(tokens) // block):
        prev = hash((prev, tuple(tokens[i * block : (i + 1) * block])))
        keys.append(prev)
    return keys


def oracle_hits(rows: list[dict], sessions: dict, block: int) -> dict[str, int]:
    """Hits under an infinite cache.

    A request may reuse every full block computed by requests that finished
    before it arrived: their prompt plus all but the last response token
    (the last sampled token is never fed back). Hits are block-aligned and
    stop before the request's last prompt token.
    """
    cached: set[int] = set()
    by_finish = sorted(rows, key=lambda r: r["finish"])
    j = 0
    out = {}
    for r in sorted(rows, key=lambda r: r["arrival"]):
        while j < len(by_finish) and by_finish[j]["finish"] <= r["arrival"]:
            f = by_finish[j]
            turn = sessions[f["session_id"]].turns[f["turn"] - 1]
            cached.update(_block_keys(turn.input_ids + turn.response_ids[:-1], block))
            j += 1
        prompt = sessions[r["session_id"]].turns[r["turn"] - 1].input_ids
        cap = (len(prompt) - 1) // block
        n = 0
        for key in _block_keys(prompt, block)[:cap]:
            if key not in cached:
                break
            n += 1
        out[r["request_id"]] = n * block
    return out


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="python -m v1sim.check")
    p.add_argument("run_dir")
    run_dir = Path(p.parse_args(argv).run_dir)
    rows = _read_jsonl(run_dir / "requests.jsonl")
    summary = json.loads((run_dir / "summary.json").read_text())
    args = json.loads((run_dir / "args.json").read_text())
    block = args["block_size"]
    timing = args["timing"]
    tasks = load_tasks(args["task_config"])
    task_of = {}
    sessions = {}
    for t in tasks:
        loaded = load_sessions(t, Path(args["task_config"]).resolve().parent)
        sessions.update(loaded)
        task_of.update({sid: t for sid in loaded})
    by_key = {(r["session_id"], r["turn"]): r for r in rows}
    rep = Report()
    print(f"run: {run_dir}  ({len(rows)} requests, block size {block})\n")

    # 1. Completeness.
    expected = {
        (s.id, k) for s in sessions.values() for k in range(1, len(s.turns) + 1)
    }
    rep.check(
        "every trace turn ran exactly once",
        len(rows) == len(by_key) and set(by_key) == expected,
        f"{len(expected)} turns in trace, {len(rows)} rows",
    )

    # 2. Lengths match the trace (the driver also compares every token).
    bad = [
        r["request_id"]
        for r in rows
        if r["prompt_len"]
        != len(sessions[r["session_id"]].turns[r["turn"] - 1].input_ids)
        or r["response_len"]
        != len(sessions[r["session_id"]].turns[r["turn"] - 1].response_ids)
    ]
    rep.check("prompt/response lengths equal the trace", not bad, f"{len(bad)} bad")

    # 3. First-turn arrivals and session order: v0's numpy calls, transcribed
    # (UniCache/vllm/simulator/simulator.py:221-229, utils.py:61-70).
    worst = 0.0
    for t in tasks:
        sids = [sid for sid in sessions if task_of[sid] is t]
        np.random.default_rng(t.seed + t.task_id).shuffle(sids)
        gaps = np.random.default_rng(t.seed + t.task_id).exponential(
            1 / t.lambda_rate, len(sids)
        )
        for sid, a in zip(sids, np.cumsum(gaps)):
            worst = max(worst, abs(by_key[(sid, 1)]["arrival"] - a))
    rep.check(
        "turn-1 arrivals equal v0's Poisson process",
        worst < EPS,
        f"max err {worst:.2e}",
    )

    # 4. Later turns arrive at previous finish + v0's think time
    # (simulator.py:128-131, :177-185, :391-399).
    worst = 0.0
    for sid, s in sessions.items():
        t = task_of[sid]
        h = int(hashlib.sha256(sid.encode()).hexdigest(), 16)
        rng = np.random.default_rng((h + t.seed + t.task_id * 1000) % (2**32 - 1))
        for k in range(1, len(s.turns)):
            wait = 0.0 if t.mu == t.sigma == 0 else rng.lognormal(t.mu, t.sigma)
            gap = by_key[(sid, k + 1)]["arrival"] - by_key[(sid, k)]["finish"]
            worst = max(worst, abs(gap - wait))
    rep.check(
        "turn k+1 arrival = turn k finish + think time",
        worst < EPS,
        f"max err {worst:.2e}",
    )

    # 5. Causality and the timing model's lower bound on prefill.
    bad = []
    for r in rows:
        floor = 0.0
        if timing["prefill_len"] == "full":
            floor = timing["a"] * r["prompt_len"] ** timing["c"]
        if not (r["arrival"] + floor - EPS <= r["first_token"] <= r["finish"] + EPS):
            bad.append(r["request_id"])
    rep.check(
        "arrival + a*L^c <= first_token <= finish", not bad, f"{len(bad)} violations"
    )

    # 6. Hits are whole blocks and never include the last prompt token.
    bad = [
        r["request_id"]
        for r in rows
        if r["cached_tokens"] % block
        or r["cached_tokens"] > (r["prompt_len"] - 1) // block * block
    ]
    rep.check(
        "hits are block-aligned and <= floor((L-1)/B)*B", not bad, f"{len(bad)} bad"
    )

    # 7. Hits against an infinite-cache oracle computed from token IDs only.
    oracle = oracle_hits(rows, sessions, block)
    actual = {r["request_id"]: r["cached_tokens"] for r in rows}
    o_total, a_total = sum(oracle.values()), sum(actual.values())
    evictions = summary.get("num_evictions")
    if evictions == 0:
        diff = [k for k in actual if actual[k] != oracle[k]]
        rep.check(
            "no evictions: every hit equals the infinite-cache oracle",
            not diff,
            f"oracle {o_total} tokens, simulator {a_total}; {len(diff)} differ",
        )
    else:
        rep.check(
            "evictions happened: total hits <= infinite-cache oracle",
            a_total <= o_total,
            f"oracle {o_total}, simulator {a_total}, lost to eviction "
            f"{o_total - a_total}, evictions {evictions}",
        )

    # 8. The engine's own PrefixCacheStats agree with the per-request rows.
    e = summary.get("engine_prefix_cache", {})
    ok = (
        e.get("requests") == len(rows)
        and e.get("queries") == sum(r["prompt_len"] for r in rows)
        and e.get("hits") == a_total
    )
    rep.check(
        "vLLM PrefixCacheStats == sum of request rows",
        ok,
        f"engine hits {e.get('hits')}, rows {a_total}",
    )

    # 9. Summary numbers recompute from the rows.
    prompt = sum(r["prompt_len"] for r in rows)
    rate = a_total / prompt if prompt else 0.0
    rep.check(
        "summary hit rate recomputes from rows",
        math.isclose(rate, summary["global"]["hit_rate"]),
        f"{rate:.6f}",
    )
    rep.check(
        "final virtual time >= last finish",
        summary["final_virtual_time"] + EPS >= max(r["finish"] for r in rows),
    )

    # 10. Per-step log, if written.
    steps_path = run_dir / "steps.jsonl"
    if steps_path.exists():
        steps = _read_jsonl(steps_path)
        usable = args["num_blocks"] - 1
        ok = all(
            b["t"] >= a["t"] - EPS and b["evictions_total"] >= a["evictions_total"]
            for a, b in zip(steps, steps[1:])
        ) and all(
            s["dt"] >= 0
            and 0 <= s["free_blocks"] <= usable
            and s["cached_blocks"] <= usable
            for s in steps
        )
        rep.check("step log: time and evictions monotone, block counts in range", ok)
        rep.check(
            "step log: evictions match summary",
            steps[-1]["evictions_total"] == evictions,
            f"{steps[-1]['evictions_total']}",
        )
        finished = sum(len(s["finished"]) for s in steps)
        rep.check(
            "step log: every request finishes in some step", finished == len(rows)
        )

    verdict = f"{rep.failed} CHECK(S) FAILED" if rep.failed else "ALL CHECKS PASSED"
    print(f"\n{verdict}")
    return 1 if rep.failed else 0


if __name__ == "__main__":
    sys.exit(main())
