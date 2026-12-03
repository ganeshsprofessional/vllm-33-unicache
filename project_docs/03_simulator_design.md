# 03: The simulator (`v1sim/`): decisions, spec and build plan

This is the **implementation spec for the current milestone (M2)**. A new
session asked to "implement the simulator" should be able to work from this
doc alone. Eviction policies (doc 04) are **out of scope** until M2 is done.

Goal (paper §3): keep vLLM v1's real control plane (scheduler, KV cache
manager, `BlockPool`) and replace model execution with trace replay on a
**virtual clock**, so that prefix-cache behaviour (hits, insertions,
evictions) is exactly what vLLM would do on that request sequence.

## 1. Decisions (2026-12-03, session 3; these supersede earlier docs)

The earlier plan was reviewed critically at the user's request. Each row is
final unless the user reopens it.

| # | Decision | Replaces | Why |
|---|---|---|---|
| D1 | **The simulator drives an in-process `LLMEngine` in lock-step.** `AsyncLLM` is not used by the simulator. | "`AsyncLLM` (multiprocess) primary" | In simulation there is no compute to overlap, so multiprocessing buys nothing. It costs a cross-process clock, a step barrier with a race (see §9), ZMQ serialisation every step, and a debugger that cannot see the `BlockPool`. Lock-step is Algorithm 3 by construction. The code under test (`EngineCore` → `Scheduler` → `KVCacheManager` → `BlockPool`) is identical either way. `AsyncLLM` stays a study topic for goal 1 (doc 01). |
| D2 | **Model-free execution:** a `SimExecutor` (subclass of the abstract `Executor`) with an in-process `SimWorker` that has **no model, no torch tensors, no KV memory**. | `UniProcExecutor` subclass running a real worker with a dummy 1-layer model | v0 did the same ("no model is initialized during the simulation"; `UniCache/vllm/engine/llm_engine.py:288-291`). It removes model loading, warm-up/compile, KV allocation (gigabytes at 100k blocks) and the CPU attention backend's block-size limits (`vllm/v1/attention/backends/cpu_attn.py:64-65`). It works because `Executor` forwards every start-up call through `collective_rpc` (`vllm/v1/executor/abstract.py:132-216`, `:396-399`). **S0 is a time-boxed spike to prove it** (§7). |
| D3 | **Mode B (real sampler + `trace_decode_token_ids`) is dropped** from M2. Fidelity is argued by construction plus tests (§6). | "support both modes" | With dummy weights on CPU, mode B checks only plumbing, slowly. The only simulated parts are (a) the token stream, (b) the clock, (c) admission order. (a) and (c) are exact and tested; (b) is the paper's model by definition. |
| D4 | **Defaults reproduce v0's setup**; v1-native behaviour sits behind flags. Block size 8, chunked prefill off, prefill time from the full prompt length, same arrival process and seeds. | open questions | Comparing with the paper and with v0 needs the same experimental conditions. Deviations are flags, not forks. |
| D5 | **Inputs are token IDs** (`prompt_token_ids`); no tokenizer is loaded (`skip_tokenizer_init=True`, `detokenize=False`). The model config comes from `UniCache/models/Llama-3.2-1B-Instruct` (config only). | text prompts with `opt-125m` | Hits must depend on the trace only. v1 rejects out-of-vocabulary IDs (`vllm/renderers/base.py:536-540`), so the config's vocabulary (128256, `UniCache/models/Llama-3.2-1B-Instruct/config.json:36`) must cover the Llama-3 trace IDs. |
| D6 | **The trace schema and task config are v0's, unchanged.** One optional addition, `task_type`, is carried through to `extra_args` and not used by the simulator. | | The UniCache data and Hybrid mixes work as they are. |
| D7 | **No `eval` of timing formulas.** Prefill: `a·BS^b·L^c` with numeric flags; decode: constant TPOT. | v0's `--simulator-ttft` string `eval` (`UniCache/vllm/simulator/simulator.py:284-289`) | Safe, typed and testable. Defaults are v0's numbers. |
| D8 | **No edits under `vllm/`** for the simulator. | | Everything plugs in through public seams: `distributed_executor_backend`, `EngineArgs`, `SamplingParams.extra_args`. Upstream behaviour is untouched. |
| D9 | New code in **`v1sim/`** with its own tests in `v1sim/tests/`. `trace_sim/` and `vllm/simulator/` are reference only. | | A clean start; nothing to stay compatible with. |

## 2. How v0 maps onto this design

Doc 02 §4 describes v0. In short:

| v0 | here |
|---|---|
| `Simulator.engine_loop` (`UniCache/vllm/simulator/simulator.py:251-335`) | `v1sim/driver.py` |
| `init_heap`, `_maybe_schedule_next_turn` (`simulator.py:210-248`, `:369-410`) | `v1sim/workload.py` |
| `OutputSimulator.simulate_outputs` (`UniCache/vllm/simulator/output_simulator.py:219-270`) | `SimWorker.execute_model` |
| skip executor and force block counts (`UniCache/vllm/engine/llm_engine.py:288-291`, `:444-470`) | `SimExecutor` + `num_gpu_blocks_override` |
| `GLOBAL_TIMER` (`UniCache/vllm/simulator/timer_utils.py:19`) | one `VirtualClock`, owned by the `SimWorker`, read by the driver |
| `update_hit_rates` (`output_simulator.py:94-165`) | `RequestOutput.num_cached_tokens` and the worker's own record |
| `save_result` (`simulator.py:420-544`) | `v1sim/metrics.py` (same file names) |

## 3. Architecture (one process)

```
v1sim.run (CLI)
  └─ Simulator (driver.py) ── owns ──► Workload (heap of due turns)
        │  add_request(id, {"prompt_token_ids"}, params, arrival_time=t_virtual)
        ▼
     LLMEngine  (multiprocess_mode=False → InprocClient → EngineCore)
        │  step(): Scheduler.schedule() → SimExecutor.execute_model()
        ▼                                     └─ SimWorker: replay tokens,
     Scheduler / KVCacheManager / BlockPool        clock.advance(ΔT), record
        (stock vLLM, unchanged)
```

- `LLMEngine` in-process: `multiprocess_mode=False` gives `InprocClient`
  (`vllm/v1/engine/llm_engine.py:120-121`, `:174`, `:183-201`). Set
  `VLLM_ENABLE_V1_MULTIPROCESSING=0`, because `from_engine_args` forces
  multiprocessing when it is set (`llm_engine.py:190-192`).
- After construction the executor is reachable as `engine.model_executor`
  (`llm_engine.py:140-142`), so the driver gets the worker and its clock
  directly. No globals.
- `LLMEngine` is labelled "Legacy" (`llm_engine.py:55`). That does not matter
  here: the repo is pinned at v0.33.0.

## 4. Module spec

### 4.1 `v1sim/config.py`

- `TaskSpec` (dataclass): `name, task_id, data_path, lambda_rate, mu, sigma,
  max_trace_duration, seed, max_record, task_type: str | None = None`.
  Same keys as v0 (example `UniCache/TaskData/Hybrid/test1/tasks_config.yaml`).
  `load_tasks(path) -> list[TaskSpec]`; resolve `data_path` relative to the
  repo root or `UniCache/`. Reject unknown keys.
- `SimConfig` (dataclass) holds the CLI values of §5.

### 4.2 `v1sim/trace.py`

- `Turn(input_ids: list[int], response_ids: list[int])`; `Session(id, task,
  turns: list[Turn])`. Drop `input_text`/`response_text` after loading to save
  memory.
- `load_sessions(task: TaskSpec) -> dict[str, Session]`: read the JSONL lines
  `{"<id>": {"id", "num_turns", "turn_1": {...}, ...}}`, at most `max_record`
  lines (v0: `UniCache/vllm/simulator/data_parser.py:132-149`). Validate
  `num_turns == len(turns)` and non-empty `response_ids`. Sessions are
  ordered as in the file (the shuffle happens in the workload).
- Data facts: turn *k*'s `input_ids` contain the whole conversation so far
  (`data_parser.py:88-97`); `response_ids` end with EOS
  (`data_parser.py:99-106`); the demo IDs start with BOS twice. Keep the data
  as it is.

### 4.3 `v1sim/workload.py`: arrivals and think time (v0-identical)

1. Per task, in config order: `rng = np.random.default_rng(seed + task_id)`;
   `sessions = list(...)`; `rng.shuffle(sessions)`; arrivals =
   `cumsum(default_rng(seed + task_id).exponential(1/lambda_rate, n))`.
   Note the second, fresh generator with the same seed: that is what v0 does
   (`UniCache/vllm/simulator/simulator.py:221-229`;
   `UniCache/vllm/simulator/utils.py:61-70`).
2. Heap entries `(due_time, counter, session_id, turn_index)`, where the
   counter comes from one global `itertools.count()` (`simulator.py:236-239`).
3. `on_finished(session_id, turn, now)`: if there is a next turn, push it at
   `now + wait`; `wait = 0` if `mu == sigma == 0`, else
   `session_rng.lognormal(mu, sigma)`. The per-session RNG is seeded with
   `(int(sha256(session_id).hexdigest(), 16) + seed + task_id*1000) % (2**32 - 1)`
   (`simulator.py:128-131`, `:177-185`, `:391-399`).
4. `max_trace_duration` is ignored, as in v0 (`simulator.py:400-402`).
5. `pop_due(now) -> list[...]`, `next_due() -> float | None`.

Test: for the demo config, the first-turn arrival times and session order
equal a direct transcription of v0's numpy calls.

### 4.4 `v1sim/clock.py` and `v1sim/timing.py`

- `VirtualClock`: `now()`, `advance(dt)` (requires `dt >= 0`), `jump_to(t)`
  (only forward).
- `TimingModel(a, b, c, tpot, prefill_len: Literal["full", "scheduled"])`
  with `step_time(prefills: list[tuple[prompt_len, scheduled]], has_decode)`:
  - if there are any prefills: `a * BS**b * L**c`, where `BS = len(prefills)`
    and `L = max(prompt_len)` (full, v0: `simulator.py:271-289`) or
    `max(scheduled)`;
  - else `tpot`.
  - A mixed step (prefill plus decode, possible in v1) counts as a prefill
    step, as v0 effectively does.

### 4.5 `v1sim/worker.py`: `SimWorker` (the output simulator)

A plain Python class, not a `WorkerBase`. The `SimExecutor` dispatches
`collective_rpc(method, ...)` to it with `getattr`. Methods `EngineCore`
needs at start-up (`vllm/v1/engine/core.py:297-411`, `:474`):

| method | returns |
|---|---|
| `get_kv_cache_layer_configs()` | `{"model.layers.0.self_attn.attn": FullAttentionManager.layer_config(AttentionSpec(block_size=B, num_kv_heads=1, head_size=64, dtype=torch.bfloat16))}`. One layer is enough: hashing and the block pool do not depend on layer count. (`KVCacheLayerConfig`, `vllm/v1/kv_cache_interface.py:658`; `AttentionSpec` `:457`; `layer_config` `vllm/v1/core/single_type_kv_cache_manager.py:79`; test usage `tests/v1/core/utils.py:466-468`.) |
| `get_supported_kv_cache_layouts()` | `[]` (workers that declare nothing do not vote: `vllm/v1/attention/backends/utils.py:312-327`) |
| `set_kv_cache_layout(name, interleave)` | no-op |
| `determine_available_memory()` | a large byte count; the real budget comes from `num_gpu_blocks_override` (`vllm/v1/core/kv_cache_planning.py:1392-1407`) |
| `initialize_from_config(kv_cache_config)` | store `num_blocks`; nothing else |
| `compile_or_warm_up_model()` | `[]` |
| `get_supported_tasks()` | `("generate",)` |
| `check_health()`, `shutdown()` | no-op |
| `take_draft_token_ids()` | `None` |

Any other method that S0 finds `EngineCore` calling is added here, with a
`path:line` comment in the code.

**`execute_model(scheduler_output) -> ModelRunnerOutput`:**

1. For each `NewRequestData` in `scheduled_new_reqs`
   (`vllm/v1/core/sched/output.py:249`; fields `:43-50`): read
   `sampling_params.extra_args["sim_response_ids"]`, the prompt length and
   `num_computed_tokens` (the prefix hit at admission). Store
   `state[req_id] = {response_ids, prompt_len, emitted: 0, cached_at_admission}`.
2. Drop every id in `finished_req_ids` (`output.py:273`).
3. Build the list of scheduled requests with their `num_computed_tokens`
   before this step: new requests from `NewRequestData`, running and resumed
   ones from `scheduled_cached_reqs` (`CachedRequestData.req_ids`,
   `.num_computed_tokens`, `output.py:142`, `:148`). Scheduled counts come from
   `num_scheduled_tokens[req_id]` (`output.py:257`).
4. For each request, let `known = prompt_len + emitted`. If
   `computed + scheduled >= known`, the request reaches the end of its known
   tokens, so emit `[response_ids[emitted]]` and increment `emitted`.
   Otherwise (a prefill chunk) emit `[]`. Taking `computed` from the scheduler
   on every step makes this correct after preemption and recompute too.
5. Prefill classification for timing: a request is prefilling if
   `scheduled > 1` or `computed < prompt_len`.
6. `dt = timing.step_time(...)`; `clock.advance(dt)`. On a request's first
   emitted token, record `first_token_time[req_id] = clock.now()`.
7. Return `ModelRunnerOutput(req_ids=[...], sampled_token_ids=[[...], ...])`
   (`vllm/v1/outputs.py:274-282`).
8. If an emit would overrun `response_ids`, raise. That is a bug, not
   something to paper over (v0 raises too, `output_simulator.py:247-251`).

### 4.6 `v1sim/executor.py`: `SimExecutor(Executor)`

- `_init_executor`: create the `SimWorker` from `self.vllm_config`. No
  device, no distributed init, no model load. Note that `UniProcExecutor`
  calls `current_platform.update_block_size_for_backend`
  (`vllm/v1/executor/uniproc_executor.py:75`); we do not, so the CPU backend
  cannot change the block size.
- `collective_rpc(method, timeout=None, args=(), kwargs=None, non_block=False,
  single_value=False)`: call the worker; wrap the result in a list unless
  `single_value`; when `non_block`, return a completed
  `concurrent.futures.Future`. This mirrors
  `vllm/v1/executor/uniproc_executor.py:90-117`.
- `execute_model(scheduler_output, non_block=False)`: return a completed
  `Future` with the `ModelRunnerOutput`. Because the result is not `None`,
  `EngineCore.step` never calls `sample_tokens`
  (`vllm/v1/engine/core.py:723-728`).
- `check_health`: no-op (it is abstract, `abstract.py:376-380`).
- Selected with `EngineArgs(distributed_executor_backend=SimExecutor)`; a
  type is accepted if it subclasses `Executor` (`abstract.py:72-78`).

### 4.7 `v1sim/engine.py`: `build_engine(cfg) -> LLMEngine`

`EngineArgs` values (all flags exist upstream):

| arg | value | note |
|---|---|---|
| `model` | `UniCache/models/Llama-3.2-1B-Instruct` | config only; see D5 |
| `skip_tokenizer_init` | `True` | `vllm/engine/arg_utils.py:479` |
| `distributed_executor_backend` | `SimExecutor` | |
| `block_size` | `cfg.block_size` (default 8) | the `SimWorker` spec sets the same value |
| `num_gpu_blocks_override` | `cfg.num_blocks` | the cache budget; one block is the null block (`kv_cache_planning.py:1410`) |
| `enable_prefix_caching` | `True` | |
| `enable_chunked_prefill` | `cfg.chunked_prefill` (default `False`) | off is supported: the scheduler stops instead of chunking (`vllm/v1/core/sched/scheduler.py:1410-1417`) |
| `max_num_batched_tokens` | `max_model_len` when chunked prefill is off | otherwise long prompts can never be scheduled |
| `max_num_seqs` | 32 (v0 runs) | |
| `max_model_len` | 131072 (v0 runs) | |
| `async_scheduling` | `False` | keeps `step`, not `step_with_batch_queue` (`vllm/v1/engine/core.py:274-276`; `vllm/config/vllm.py:655-661`) |
| `disable_log_stats` | `False` | so `PrefixCacheStats` are collected |
| `enforce_eager` | `True` | nothing to compile |

### 4.8 `v1sim/driver.py`: `Simulator` (Algorithm 3)

```
while workload.has_pending() or engine.has_unfinished_requests():
    for (t, sid, k) in workload.pop_due(clock.now()):
        engine.add_request(f"id_{sid}_turn_{k}", {"prompt_token_ids": ...},
                           params, arrival_time=t, session_id=sid)
        metrics.on_arrival(...)
    if engine.has_unfinished_requests():
        for out in engine.step():
            if out.finished:
                metrics.on_finish(out, clock.now())
                workload.on_finished(sid, k, clock.now())
    else:
        clock.jump_to(workload.next_due())
```

- `SamplingParams(max_tokens=len(response_ids), ignore_eos=True,
  temperature=0, detokenize=False, output_kind=RequestOutputKind.FINAL_ONLY,
  extra_args={"sim_response_ids": ..., "task": ..., "task_type": ...})`
  (`ignore_eos` `vllm/sampling_params.py:334`, `detokenize` `:382`,
  `output_kind` `:390`, `FINAL_ONLY` `:214`, `extra_args` `:420`).
  `FINAL_ONLY` means one output per request, so there is no per-step
  frontend work.
- `add_request` takes `arrival_time` and `session_id`
  (`vllm/v1/engine/llm_engine.py:233-244`). Passing the virtual arrival time
  keeps `Request.arrival_time` (`vllm/v1/request.py:102`) on the virtual
  clock.
- **Livelock guard:** if a `step()` schedules nothing (clock unchanged, no
  outputs) twice in a row while requests are unfinished, abort with a clear
  error (most likely a prompt larger than the whole cache budget).
- Determinism: same config gives byte-identical output files. No wall-clock
  reads anywhere in `v1sim` except the run-time report.

### 4.9 `v1sim/metrics.py`

Per request (one JSONL row): `request_id, session_id, task, turn,
prompt_len, response_len, cached_tokens, arrival, first_token, finish`.

- `cached_tokens = RequestOutput.num_cached_tokens` (`vllm/outputs.py:206`;
  filled at `vllm/v1/engine/output_processor.py:286`). Cross-check it against
  the worker's `cached_at_admission`.
- `first_token` comes from the worker; `QTTFT = first_token - arrival`.
- v1 caps a hit at `num_tokens - 1` (`vllm/v1/core/kv_cache_manager.py:296`):
  a fully cached prompt still recomputes one token.

Summary (`summary.json`, v0-like keys, `UniCache/vllm/simulator/simulator.py:445-481`):
global hit rate `Σcached / Σprompt_len`, mean/min/max/std of per-request hit
rate, the same per task, mean/p50/p90/p99 QTTFT, final virtual time,
wall-clock runtime, number of steps. Also write `args.json` and
`config_out.yaml`. Plots are not part of M2.

### 4.10 `v1sim/run.py`: CLI

`python -m v1sim.run --task-config PATH --num-blocks N [--block-size 8]
[--max-num-seqs 32] [--max-model-len 131072] [--chunked-prefill]
[--prefill-len full|scheduled] [--prefill-a 3.9e-05 --prefill-b 0.997
--prefill-c 1.014] [--tpot 0.01] [--output-dir results/] [--model PATH]`.
Defaults are v0's (`UniCache/run_simulation.py:31-82`). The output directory
is named `{num_blocks}_{policy}_{timestamp}` like v0
(`UniCache/run_simulation.py:167-169`); the policy is `lru` for now.

## 5. Behaviour that differs from v0 (record in the report, do not "fix")

- v1 may put decode and a new prefill in one step; v0 never does when
  chunked prefill is off. Step composition, and so the virtual times, can
  differ.
- The hit cap at `num_tokens - 1` (§4.9). v0's equivalent is `UNVERIFIED`.
- v0 sends text and re-tokenises (`simulator.py:89`); we send the stored IDs.
  If the stored IDs and the re-tokenisation differ, hits differ.

## 6. Tests (`v1sim/tests/`, pytest, CPU, seconds each)

1. **Replay exactness:** every request returns exactly its `response_ids`
   (check `RequestOutput.outputs[0].token_ids`).
2. **Golden hits with a known answer:** a hand-written 3-session fixture
   (shared system prompt, multi-turn growth, one unrelated session), block
   size 8, a budget large enough that nothing is evicted. Assert per-request
   `cached_tokens` equal values computed by hand (block-aligned common
   prefix, capped at `prompt_len - 1`).
3. **Eviction happens:** the same fixture with a tiny budget gives strictly
   fewer hits, and nothing crashes.
4. **Workload equals v0:** arrival times, session order and think times for
   the demo config match v0's formulas.
5. **Timing:** a single request with prompt length L and response length R
   finishes at `arrival + a·1^b·L^c + (R-1)·tpot` when it runs alone.
6. **Determinism:** two runs produce identical `requests.jsonl`.
7. **Stats agree:** Σ`cached_tokens` equals the engine's `PrefixCacheStats`
   hits (`vllm/v1/metrics/stats.py:122`), or the difference is explained.

## 7. Build plan

| Step | Work | Done when |
|---|---|---|
| **S0 spike (time-box ½ day)** | `SimWorker` + `SimExecutor` + `build_engine`; add one hand-made request; call `engine.step()` until it finishes | the engine starts with no model, `num_gpu_blocks` equals the override, block size 8 holds, and the request returns its tokens. Record every extra executor/worker method that had to be added. **Fallback if blocked:** subclass `UniProcExecutor` with `load_format="dummy"`, `hf_overrides={"num_hidden_layers": 1}`, override `execute_model` only; accept block size 16 or 32 if the CPU backend forces it. Write the outcome into this doc. |
| S1 | `config.py`, `trace.py` + tests | demo JSONL and Hybrid config load |
| S2 | `workload.py` + test 4 | |
| S3 | `clock.py`, `timing.py` + test 5 | |
| S4 | finish `worker.py` (preemption-safe accounting, first-token times) + tests 1-3 | |
| S5 | `driver.py`, `metrics.py`, `run.py` + tests 6-7 | `python -m v1sim.run --task-config UniCache/demo/tasks_config.yaml --num-blocks 10000` writes `summary.json` |
| S6 | budget sweep on the demo trace (e.g. 500 → 10000 blocks) | hit rate rises monotonically with budget (sanity check); numbers recorded in the roadmap |

After S6 the simulator is "done" for M2. Next comes doc 04 (eviction).

## 8. Explicitly not in M2

`AsyncLLM` driver, mode B, eviction policies, OPT/WA/LeCaR/ARC, LMCache,
CPU-offload blocks (`--simulator-num-cpu-blocks`), block-hit tracking, plots,
running UniCache v0 itself.

## 9. Appendix: why not `AsyncLLM` (kept for the report)

Under `AsyncLLM` the executor, and so the clock, run in the engine-core
process, while admission runs in the frontend. The core drains its input
queue before each step (`vllm/v1/engine/core.py:1916-1919`). It also handles
`ADD` inputs while it waits on a step's future, but only if the future has
`poll()` and `wait_briefly()` (`core.py:2001-2033`), and only for about 1 s of
wall time (`_INPUT_SPIN_DURATION_S`, `core.py:1367`). Outputs of step *k*
reach the frontend only after `update_from_output` (`core.py:734`).

Keeping Algorithm 3's ordering would therefore need a side channel, a custom
future, and a `scheduler_cls` hook (`vllm/config/scheduler.py:218`) to count
received requests. Even then there is a race between the acknowledgement and
the ZMQ `ADD` messages. All of that serves no purpose when the "model" takes
no time.
