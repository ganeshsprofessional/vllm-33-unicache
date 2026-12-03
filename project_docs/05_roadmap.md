# 05: Roadmap, open questions, session log

Update this file at the end of every session: tick milestones, add to the log,
and move resolved questions into the relevant doc.

## Milestones

- [x] **M0: Project docs.**
- [x] **M2: Simulator (`v1sim/`).** Spec and steps: doc 03 §7; outcome: doc 03 §7.1.
  - [x] S0 spike: model-free `SimExecutor` with an in-process `LLMEngine` (½ day; fallback in doc 03 §7)
  - [x] S1 config + trace loader
  - [x] S2 workload (arrivals and think time identical to v0)
  - [x] S3 clock + timing model
  - [x] S4 `SimWorker` replay (preemption-safe) + tests 1-3
  - [x] S5 driver, metrics, CLI + tests 6-7
  - [x] S6 budget sweep on the demo trace (numbers in doc 03 §7.1)
- [ ] **M1: Architecture study** (goal 1, any time, independent of M2). Step through one request with breakpoints in `LLMEngine`, then `AsyncLLM`; answer doc 01 §5.
- [ ] **M3: Data.** Generate the `UniCache/TaskData` JSONL files with the Llama-3.1-8B-Instruct tokenizer (doc 02 §5); run the Hybrid mixes through `v1sim` with stock LRU.
- [ ] **M4: Policy interface + LRU parity** (doc 04).
- [ ] **M5: LFU.**
- [ ] **M6: UniCache policy.**
- [ ] **M7: Experiments and report.**

## Open questions (for the user, none block M2)

1. **Datasets (M3).** Which `UniCache/TaskData/` sets to generate first, and how much CPU RAM and disk is available?
2. **UniCache chat-queue log-normal parameters (M6).** (4.15, 0.971) from the paper and the Hybrid config, or (4.77, 1.279) from the v0 evictor (doc 02 §2, §5)?
3. **Single-turn time decay (M6).** The authors' Hybrid test1 run disables it (doc 02 §5). Proposal: drop it.

## Decision log

| Date | Decision | Notes |
|---|---|---|
| 2026-12-03 (s1) | `AsyncLLM` primary; both execution modes; old ports reference only | superseded in part by s3 |
| 2026-12-03 (s2) | Simulator built from scratch; `trace_sim/` reference only | |
| 2026-12-03 (s4) | Block size is a multiple of 32, default 32 (doc 03 D10) | user decision; replaces block 8 from s3. Hit rates are not directly comparable with v0's block-8 runs |
| 2026-12-03 (s3) | In-process lock-step `LLMEngine`; model-free `SimExecutor`; no mode B in M2; v0-compatible defaults (block 8, no chunked prefill, full-prompt prefill time); token IDs with no tokenizer; no `eval`; no `vllm/` edits; package `v1sim/`; simulator before eviction | rationale in doc 03 §1, §9. Made at the user's request for opinionated decisions |

## Session log

### 2026-12-03: M0
- Read the paper, `setup-vllm-cpu.md`, `trace_sim/`, `vllm/v1/core/block_pool.py`, and the UniCache v0 sources.
- Decisions: AsyncLLM primary with LLMEngine secondary; both execution modes; `vllm/simulator/`, `run_simulation.py` and `async_poc.py` are reference only; full docs now.
- Corrections to earlier assumptions:
  - the multiprocessing env var does not affect `AsyncLLM`;
  - `trace_sim` does not pass `session_id` to vLLM;
  - v0 prefill timing ignores prefix hits.

### 2026-12-03: M0 (second session), simulator re-plan
- User decision: build the simulator **from scratch**; `trace_sim/` becomes reference only.
- Read the v0 simulator (`UniCache/vllm/simulator/{simulator,output_simulator,data_parser,config,timer_utils}.py`, `run_simulation.py`, `prepare_session_data.py`), `UniCache/demo`, `UniCache/models`, `UniCache/TaskData`, and the user's UniCache-vs-v0.8.5 diff report.
- Rewrote doc 03 as a design plus build plan (S0-S9); extended doc 02 (§4 trace injection and output simulation, §5 data/models/TaskData, §7 diff findings); updated doc 04 and `CLAUDE.md`.
- Corrections: doc 02 previously said UniCache has no v1 changes; the diff shows two unrelated v1 files. Out-of-vocab IDs are rejected, which settles the tokenizer question.

### 2026-12-03: session 3, critical review of the simulator plan
- At the user's request, reviewed every earlier direction and replaced options with decisions (doc 03 §1, D1-D9).
- Verified the seams for a model-free executor: `Executor` forwards start-up calls through `collective_rpc` (`vllm/v1/executor/abstract.py:132-216`); a worker can describe a one-layer KV spec with public classes; layouts can be left undeclared; chunked prefill can be disabled (`vllm/v1/core/sched/scheduler.py:1410-1417`); `LLMEngine.add_request` takes a virtual `arrival_time`.
- Rewrote doc 03 as an implementation spec (modules, interfaces, tests, build steps). Updated `CLAUDE.md` (goals, decisions, run instructions), docs 02 and 04, and this roadmap. Eviction is explicitly deferred.
- Next session: implement M2 starting with the S0 spike.

### 2026-12-03: session 4, M2 implemented (S0-S6)
- User instruction: block size must be a multiple of 32 (doc 03 D10).
- Built `v1sim/`: `config`, `trace`, `workload`, `clock`, `timing`, `worker`, `executor`, `engine`, `driver`, `metrics`, `run`. No edits under `vllm/`.
- S0 worked first time apart from four start-up details, now in doc 03 §4.5: the layout list, `CompilationTimes`, `reset_mm_cache`, and the list argument to `initialize_from_config`. No fallback needed.
- Engine findings, now in doc 03 §4.7-4.9:
  - `max_model_len` is capped by the cache budget;
  - request ids get a random suffix, so the worker keys records by `extra_args["sim_request_id"]`;
  - hits are `floor((L-1)/B)*B` at most;
  - `num_cached_tokens` comes from the first prefill only.
- Corrected doc 03 (layouts, `compile_or_warm_up_model` return, hit-cap citation).
- Tests: 24 pass in about 17 s. The demo run (10000 blocks) gives a hit rate of 0.9198 with engine stats matching exactly. The S6 sweep is monotonic (doc 03 §7.1).
- Installed `pytest` into `.venv` with `uv pip`.
- Next: M3 (data) or M4 (policy interface), the user's call; open questions 1-3 still stand.

### 2026-12-03: session 5, usage doc and verification tools
- At the user's request, wrote doc 06 (how to run, output formats, how to reproduce the budget table, how to check the results). Every command in it was run verbatim and its output pasted in.
- Added `v1sim/sweep.py` (budget sweep: CSV and markdown table), `v1sim/check.py` (independent validator: v0 formulas re-derived, an infinite-cache oracle from token IDs, engine stats, and step-log consistency), `--step-log` and `--run-dir`, and an eviction counter. The counter wraps the `BlockPool` instance's `_maybe_evict_cached_block` and observes it without changing it.
- Result: at 10000 blocks (no evictions) all 82 per-request hits equal the oracle exactly. The checker fails as expected on a tampered run.
- Tests: 26 pass.
- Finding for the report: at 500 blocks LRU evicts 352 blocks with no hit loss. At 150 blocks a 6-turn session gets 0 hits on every turn, because its freed blocks are evicted while the next turn waits in the queue.

