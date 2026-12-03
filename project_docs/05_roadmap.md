# 05: Roadmap, open questions, session log

Update this file at the end of every session: tick milestones, add to the log,
and move resolved questions into the relevant doc.

## Milestones

- [x] **M0: Project docs.**
- [ ] **M2: Simulator (`v1sim/`). CURRENT.** Spec and steps: doc 03 §7.
  - [ ] S0 spike: model-free `SimExecutor` with an in-process `LLMEngine` (½ day; fallback in doc 03 §7)
  - [ ] S1 config + trace loader
  - [ ] S2 workload (arrivals and think time identical to v0)
  - [ ] S3 clock + timing model
  - [ ] S4 `SimWorker` replay (preemption-safe) + tests 1-3
  - [ ] S5 driver, metrics, CLI + tests 6-7
  - [ ] S6 budget sweep on the demo trace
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
