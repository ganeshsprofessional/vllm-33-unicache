# CLAUDE.md: FYP "UniCache on the vLLM v1 engine"

Read this first in every session. Upstream vLLM rules are in `AGENTS.md`; see
"Relationship to AGENTS.md" below for which of them apply here.

## 1. What this project is

A final-year project that **carries the ideas of UniCache over to vLLM's v1
engine**. UniCache is a prefix-cache eviction policy for mixed LLM workloads;
the paper is ACM POMACS Vol 10(2), Article 54, 2026.

- `UniCache/` is the authors' code: a fork of **vLLM v0.8.5** that changes
  **only the v0 engine** (`UniCache/vllm/core/...`). The top-level tree is
  **vLLM v0.33.0**, and its v1 engine is a different codebase.
- So this is a **conceptual migration**, not a port. There is nothing to
  copy-paste from v0 into v1.

### The three goals

1. **Understand v1 end to end**: the journey of a prompt, the hand-offs
   between classes, encapsulation, the async and multiprocess structure
   (`AsyncLLM`), and token streaming. A study goal; see
   `project_docs/01_v1_architecture.md`.
2. **A CPU-only, trace-driven simulator** (`v1sim/`) that replays session
   traces on a virtual clock (paper §3, Algorithm 3) through vLLM v1's real
   scheduler and KV cache manager. **M2 is done (S0-S6, session 4).** The
   spec and its outcome are in `project_docs/03_simulator_design.md` (§7.1).
3. **Pluggable eviction in the v1 `BlockPool`** (LFU, then UniCache). **Not
   started; do not begin until M2 is done.** See
   `project_docs/04_eviction_policy_design.md`.

Background on v0: `project_docs/02_unicache_v0_reference.md`. Status and the
session log: `project_docs/05_roadmap.md`.

### If you are asked to "implement the simulator"

Follow `project_docs/03_simulator_design.md` §7 in order, starting with the
S0 spike. Its §1 lists the decisions and §4 the module specs. Write tests as
you go (§6). Do not touch `vllm/` and do not start eviction work.

## 2. Decisions (do not re-litigate without the user)

Reviewed and fixed on 2026-12-03 (session 3); full rationale in doc 03 §1.

- **Simulator = in-process `LLMEngine`, lock-step** (`VLLM_ENABLE_V1_MULTIPROCESSING=0`).
  `AsyncLLM` is **not** used by the simulator. Multiprocessing has nothing to
  overlap when the model is fake, and it would make the virtual clock and the
  admission order non-exact (doc 03 §9). The code under test (`EngineCore` →
  `Scheduler` → `KVCacheManager` → `BlockPool`) is the same either way.
- **Model-free execution:** `SimExecutor(Executor)` with an in-process
  `SimWorker` that replays trace tokens and advances the clock. No model, no
  weights, no KV tensors. Fallback only if the S0 spike fails: a
  `UniProcExecutor` subclass with a dummy 1-layer model.
- **No mode B** (real sampler with `trace_decode_token_ids`) in M2.
- **Block size is a multiple of 32 (default 32).** User decision,
  2026-12-03, session 4; replaces v0's block size 8 (doc 03 D10).
- **Defaults otherwise reproduce v0's experimental setup:** chunked
  prefill off, prefill time from the full prompt, v0's arrival process and
  seeds, v0's trace and task-config formats. v1-native behaviour sits behind
  flags.
- **Token IDs in, no tokenizer:** prompts are `prompt_token_ids`, with
  `skip_tokenizer_init=True`. Model config:
  `UniCache/models/Llama-3.2-1B-Instruct` (config only; its vocabulary covers
  the Llama-3 trace IDs).
- **Reference only, do not extend:** `trace_sim/`, `vllm/simulator/`,
  `run_simulation.py`, `async_poc.py`.
- **Where code goes:** `v1sim/` (simulator, tests in `v1sim/tests/`). Later,
  `vllm/v1/core/eviction/` for policies, called from
  `vllm/v1/core/block_pool.py`.

## 3. Rules

1. **Cite sources as `path:line` and never make things up.** Every claim
   about code in docs or answers must point to a line you actually opened.
   - Line numbers drift. Re-open a cited line before relying on it.
   - Anything you have not verified gets labelled `UNVERIFIED`.
   - Claims from the paper cite the section, figure or algorithm number.
2. **Default behaviour stays stock.**
   - With no policy selected, the v1 engine must behave exactly as upstream
     does (LRU).
   - Keep edits to `vllm/v1/core/*` small and confined to the seams listed
     in doc 04.
3. **Read-only areas:**
   - `UniCache/` is reference code and is git-ignored.
   - `vllm/simulator/` is the legacy port.
   - Do not "fix" anything in either.
4. **Environment:**
   - Use only `source .venv/bin/activate` and `uv`, set up as described in
     `setup-vllm-cpu.md`.
   - The machine is CPU-only and Python 3.12.
   - Never run `git clean -fdx`: it deletes the compiled `.so` files copied
     into `vllm/`.
5. **Git:**
   - Never commit without asking.
   - Never `git add` the copied `vllm/*.so` or `vllm/_version.py`, or
     `UniCache/`.
6. **Decide engineering details yourself** and record them in doc 03 with a
   reason. **Ask the user** only about research choices (datasets,
   experiment design, policy parameters) or before reversing a §2 decision.
7. **At the end of each session**, append to the session log in
   `project_docs/05_roadmap.md` and tick off milestones. If you find that a
   doc is wrong, fix it.

### Relationship to AGENTS.md

`AGENTS.md` is upstream vLLM's guide for contributors.

- Its **PR and contribution policy does not apply**: this project opens no
  PRs upstream.
- Its **coding style does apply**: 88-character lines, Google-style
  docstrings, minimal comments, and matching the surrounding style.

## 4. How to run

```bash
source .venv/bin/activate
export VLLM_ENABLE_V1_MULTIPROCESSING=0
python -m v1sim.run --task-config UniCache/demo/tasks_config.yaml --num-blocks 10000
python -m v1sim.check results/<run_dir>          # independent validator
python -m v1sim.sweep --task-config ... --num-blocks 74 100 ... --out DIR
python -m pytest v1sim/tests -q
```

Full usage, output formats and how to reproduce the results:
`project_docs/06_running_the_simulator.md`.

(`python poc.py` is the setup smoke test. Results go to
`results/{num_blocks}_lru_{timestamp}/`.)

Inputs:

- `UniCache/demo/ShareGPT_cleaned_valid_session_data_head20.jsonl` with
  `UniCache/demo/tasks_config.yaml`: 20 ShareGPT sessions, Llama-3 IDs. The
  M2 development trace.
- `UniCache/TaskData/Hybrid/test*/tasks_config.yaml`: the paper's mixes. Their
  JSONL files are not generated yet (doc 02 §5).
- `UniCache/models/Llama-3.2-1B-Instruct/`: config and tokenizer, no weights.

## 5. Map of the code that matters

| Concern | Where |
|---|---|
| Async front end | `vllm/v1/engine/async_llm.py` (`generate` :753) |
| Engine-core client | `vllm/v1/engine/core_client.py` (`make_client` :112) |
| Engine core and its step loop | `vllm/v1/engine/core.py` (`step` :710) |
| Scheduler | `vllm/v1/core/sched/scheduler.py` (`schedule` :735, `update_from_output` :2397) |
| KV cache manager | `vllm/v1/core/kv_cache_manager.py` |
| Block pool: **the eviction seam** | `vllm/v1/core/block_pool.py` |
| Free queue, block dataclass | `vllm/v1/core/kv_cache_utils.py` (`KVCacheBlock` :159, `FreeKVCacheBlockQueue` :248) |
| Executors: **the simulation seam** | `vllm/v1/executor/abstract.py` (`get_class` :67, `collective_rpc` :240), `vllm/v1/executor/uniproc_executor.py` (pattern to mirror, :51-118) |
| Sync engine used by the simulator | `vllm/v1/engine/llm_engine.py` (`from_engine_args` :178, `add_request` :233, `step` :337) |
| What the executor receives each step | `vllm/v1/core/sched/output.py` (`NewRequestData` :43, `CachedRequestData` :141, `SchedulerOutput` fields :249-273) |
| UniCache v0 simulator | `UniCache/vllm/simulator/simulator.py` (`engine_loop` :251), `output_simulator.py` (`simulate_outputs` :219) |
| Prefix-cache statistics | `vllm/v1/metrics/stats.py` (`PrefixCacheStats` :122) |
| UniCache v0 policy | `UniCache/vllm/core/evictor.py` (`SimpleHYBRIDEvictor` :1254) |
