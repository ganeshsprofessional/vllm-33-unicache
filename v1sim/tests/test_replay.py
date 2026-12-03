"""Tests 1-3, 6-7: replay exactness, golden hits, eviction, determinism, stats."""

import math

import pytest

from v1sim.config import SimConfig, load_tasks
from v1sim.run import run
from v1sim.tests.conftest import BLOCK, DEMO_CONFIG, make_task, run_sim, seq
from v1sim.trace import Session, Turn, load_sessions


def _by_id(sim):
    return {r.request_id: r for r in sim.records}


def test_golden_hits(golden_sessions):
    """Hits equal the block-aligned common prefix, by hand (block size 32)."""
    sim = run_sim(SimConfig(num_blocks=1000), [make_task()], golden_sessions)
    recs = _by_id(sim)
    assert len(recs) == 4
    a1, b1 = recs["id_A_turn_1"], recs["id_B_turn_1"]
    first, second = sorted([a1, b1], key=lambda r: r.arrival)
    # The 70-token system prompt fills two whole blocks.
    assert first.cached_tokens == 0
    assert second.cached_tokens == 2 * BLOCK
    # A1 computed KV for 90 prompt + 9 response tokens: 3 full blocks, which
    # are the first 96 tokens of A2's prompt.
    assert recs["id_A_turn_2"].cached_tokens == 3 * BLOCK
    assert recs["id_C_turn_1"].cached_tokens == 0


def test_fully_cached_prompt_recomputes_last_block():
    """A prompt that is entirely cached still recomputes its last token, and
    hits are block-aligned, so a 96-token prompt hits 64 tokens
    (vllm/v1/core/kv_cache_manager.py:280-283)."""
    p, r = seq(100, 64), seq(500, 33)
    turns = [Turn(p, r), Turn(p + r[:32], seq(900, 3))]
    sim = run_sim(
        SimConfig(num_blocks=100), [make_task()], {"E": Session("E", "t", turns)}
    )
    assert [x.cached_tokens for x in sim.records] == [0, 2 * BLOCK]


def test_replay_exact_and_stats_agree():
    """Tests 1 and 7 on the demo trace.

    The driver itself raises if any request's tokens differ from the trace or
    if the engine's cached-token count differs from the worker's.
    """
    cfg = SimConfig(num_blocks=10000, task_config=str(DEMO_CONFIG))
    summary, _ = run(cfg)
    g = summary["global"]
    assert g["num_requests"] == 82
    engine = summary["engine_prefix_cache"]
    assert engine["preempted_requests"] == 0
    assert engine["requests"] == g["num_requests"]
    assert engine["queries"] == g["prompt_tokens"]
    assert engine["hits"] == g["cached_tokens"]


def _min_blocks(sessions) -> int:
    longest = max(
        len(t.input_ids) + len(t.response_ids)
        for s in sessions.values()
        for t in s.turns
    )
    return math.ceil(longest / BLOCK) + 1


def test_small_budget_evicts():
    """Test 3: a tight budget gives strictly fewer hits and does not crash."""
    tasks = load_tasks(DEMO_CONFIG)
    sessions = load_sessions(tasks[0])
    big = run_sim(SimConfig(num_blocks=10000), tasks, sessions)
    small = run_sim(SimConfig(num_blocks=_min_blocks(sessions) + 8), tasks, sessions)
    hits = lambda sim: sum(r.cached_tokens for r in sim.records)  # noqa: E731
    assert len(small.records) == len(big.records) == 82
    assert hits(small) < hits(big)


def test_preemption_resumes_exactly():
    """Concurrent long decodes in a tiny cache force recompute preemption."""
    task = make_task(lambda_rate=1000.0)
    sessions = {
        f"p{i}": Session(
            f"p{i}", "t", [Turn(seq(1000 * (i + 1), 40), seq(50000 + i, 200))]
        )
        for i in range(4)
    }
    sim = run_sim(SimConfig(num_blocks=17), [task], sessions)
    assert len(sim.records) == 4
    assert any(r.num_admissions > 1 for r in sim.records)
    assert sim.prefix_logger.totals.preempted_requests > 0


def test_request_too_large_is_rejected():
    sessions = {"x": Session("x", "t", [Turn(seq(1, 100), seq(1, 10))])}
    with pytest.raises(ValueError, match="needs 110 tokens"):
        run_sim(SimConfig(num_blocks=4), [make_task()], sessions)


def test_deterministic(tmp_path):
    """Test 6: two runs give byte-identical request files."""
    files = []
    for i in range(2):
        cfg = SimConfig(num_blocks=300, task_config=str(DEMO_CONFIG))
        _, out = run(cfg, tmp_path / str(i))
        files.append((out / "requests.jsonl").read_bytes())
    assert files[0] == files[1]
