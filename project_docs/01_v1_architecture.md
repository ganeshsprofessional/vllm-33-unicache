# 01: vLLM v1 architecture: the journey of a prompt

All paths are relative to the repo root (vLLM v0.33.0). Each `file:line` was
checked on 2026-12-03 at commit `65e2c34`; line numbers drift, so re-open
before relying on one. This is a map to explore. Milestone M1 is to step
through it with breakpoints and add what you learn.

## 1. Processes and threads (AsyncLLM, the default and our primary path)

```
┌──────────── Frontend process (your script / API server) ─────────────┐
│ asyncio loop                                                         │
│  AsyncLLM.generate()  ──► add_request() ──► InputProcessor           │
│       ▲  yield RequestOutput                       │ EngineCoreRequest │
│       │                                            ▼                   │
│  RequestOutputCollector ◄── OutputProcessor ◄── _run_output_handler  │
│                                                 (background task)    │
│  AsyncMPClient: ZMQ ROUTER (inputs) / PULL (outputs) sockets         │
└──────────────────────────────┬───────────────────▲───────────────────┘
                     ADD/ABORT  │ msgpack           │ EngineCoreOutputs
┌──────────────────────────────▼───────────────────┴───────────────────┐
│ EngineCore process (EngineCoreProc)                                  │
│  input thread: process_input_sockets ─► input_queue                  │
│  main thread : run_busy_loop: _process_input_queue → step_fn()       │
│                  Scheduler ─► KVCacheManager ─► BlockPool            │
│                  Executor.execute_model / sample_tokens              │
│  output thread: process_output_sockets ◄─ output_queue               │
└──────────────────────────────────────────────────────────────────────┘
   On CPU with executor "uni", the worker and model runner live in the
   EngineCore process. With "mp" they are further child processes (§6).
```

The frontend always uses an MP client:

- `AsyncLLM.__init__` (`vllm/v1/engine/async_llm.py:107`) calls `EngineCoreClient.make_async_mp_client(...)` unconditionally (`async_llm.py:206`).
- `make_client` raises `NotImplementedError` for asyncio without multiprocessing (`vllm/v1/engine/core_client.py:127-131`).
- So `VLLM_ENABLE_V1_MULTIPROCESSING=0` (set in `trace_sim/run.py:4`) **does not** put the engine core in-process under `AsyncLLM`.

### The three engine-core client types

| Client | Chosen when | Where the engine core runs |
|---|---|---|
| `InprocClient` (`core_client.py:399`) | sync with no MP: `make_client` falls through (`core_client.py:150`) | same process; it builds `EngineCore(...)` at `core_client.py:419` |
| `SyncMPClient` (`core_client.py:995`) | sync with MP (`core_client.py:143`) | child process |
| `AsyncMPClient` (`core_client.py:1191`) | async with MP (`core_client.py:134-140`, `make_async_mp_client` :154) | child process |

The sync `LLMEngine` (labelled "Legacy", `vllm/v1/engine/llm_engine.py:55`) passes `multiprocess_mode=envs.VLLM_ENABLE_V1_MULTIPROCESSING` (`llm_engine.py:174`). It is the only way to get `InprocClient`.

### Engine-core process internals (`vllm/v1/engine/core.py`)

- `EngineCoreProc` (`vllm/v1/engine/core.py:1372`) holds `input_queue` (`vllm/v1/engine/core.py:1391`) and `output_queue` (`vllm/v1/engine/core.py:1392`). Its input and output threads are created at `vllm/v1/engine/core.py:1467` and `vllm/v1/engine/core.py:1479`.
- The input thread, `process_input_sockets` (`vllm/v1/engine/core.py:2251`), deserialises ADD and calls `preprocess_add_request` (`vllm/v1/engine/core.py:2323`). That work runs off the main thread.
- The main thread runs `run_busy_loop` (`vllm/v1/engine/core.py:1860`):
  - it drains `input_queue` (`vllm/v1/engine/core.py:1906`);
  - `_process_engine_step` (`vllm/v1/engine/core.py:1928`) calls `step_fn()` (`vllm/v1/engine/core.py:1933`) and pushes the results to `output_queue` (`vllm/v1/engine/core.py:1936`).
- The output thread, `process_output_sockets` (`vllm/v1/engine/core.py:2358`), serialises results and sends them back.
- The entry point of the process is `run_engine_core` (`vllm/v1/engine/core.py:1686`), launched via `launch_core_engines` (`vllm/v1/engine/utils.py:1223`).

## 2. A request's journey, hop by hop

### 2.1 Front end: from prompt to `EngineCoreRequest`

1. `AsyncLLM.generate(...)` at `async_llm.py:753`. It accepts `session_id` among its parameters (around `async_llm.py:768`).
2. Inside `generate`, `q = await self.add_request(...)` at `async_llm.py:800`.
3. `AsyncLLM.add_request` at `async_llm.py:424`:
   - converts the raw prompt with `self.input_processor.process_inputs_async(...)` (`async_llm.py:527`);
   - creates `queue = RequestOutputCollector(params.output_kind, request.request_id)` (`async_llm.py:556`).
4. `InputProcessor` is at `vllm/v1/engine/input_processor.py:54`, with `process_inputs_async` at :99 and `process_inputs` at :394. It tokenises the prompt and builds `EngineCoreRequest(...)` at `input_processor.py:592`.
5. `AsyncLLM._add_request` at `async_llm.py:594`:
   - `self.output_processor.add_request(request, prompt, parent_req, index, queue)` (`async_llm.py:608`) creates the frontend-side `RequestState`;
   - `await self.engine_core.add_request_async(request)` (`async_llm.py:611`) hands the request to `AsyncMPClient.add_request_async` (`core_client.py:1381`), which sends it over ZMQ.

### 2.2 Engine core: from `EngineCoreRequest` to `Request`

6. The input thread calls `EngineCore.preprocess_add_request` (`vllm/v1/engine/core.py:1295`), which builds `Request.from_engine_core_request(...)` (`vllm/v1/engine/core.py:1330`; `vllm/v1/request.py:262`). Block hashes for the prompt are computed here, through the request's block hasher.
7. `EngineCore.add_request` (`vllm/v1/engine/core.py:561`) calls `self.scheduler.add_request(request)` (`vllm/v1/engine/core.py:601`). That leads to `Scheduler.add_request` (`vllm/v1/core/sched/scheduler.py:3203`) and then `_enqueue_waiting_request` (`scheduler.py:2917`).

### 2.3 One engine step: `EngineCore.step` (`vllm/v1/engine/core.py:710`)

```
scheduler.schedule()                 core.py:720
model_executor.execute_model(...)    core.py:723   (non_block=True → Future)
model_executor.sample_tokens(...)    core.py:728   (if execute_model returned None)
scheduler.update_from_output(...)    core.py:734
```

`step_fn` is chosen at `vllm/v1/engine/core.py:274`. `step_with_batch_queue` (`vllm/v1/engine/core.py:772`) is the pipelined variant.

### 2.4 Scheduler (`vllm/v1/core/sched/scheduler.py`)

- `Scheduler` is at :103. It builds `self.kv_cache_manager = KVCacheManager(...)` (:385) and keeps `self.requests` (:244), `self.waiting` (:258) and `self.running` (:269).
- `schedule()` (:735):
  - `kv_cache_manager.new_step_starts()` (:788).
  - **RUNNING first** (:813): `allocate_slots(...)` (:920). If that fails, it preempts (:993; `_preempt_request` :1877).
  - **Then WAITING** (:1072):
    - prefix-cache lookup through `_get_local_prefix_cache_hit` (:700), which calls `kv_cache_manager.get_computed_blocks(...)` (:710);
    - `allocate_slots(...)` (:1521);
    - **hit statistics** via `record_prefix_cache_stats(...)` (:1596);
    - `self.running.append(request)` (:1631).
  - Builds `SchedulerOutput(...)` (:1795).
- `update_from_output()` (:2397):
  - reads `sampled_token_ids` (:2408);
  - `_update_request_with_output` checks the stop conditions (:2566);
  - `kv_cache_manager.cache_blocks(...)` (:2583);
  - `_free_request` (:2656) for finished requests;
  - builds `EngineCoreOutput(...)` (:2692);
  - `make_stats(...)` (:2854; defined at :3568).
- Free path: `_free_request` (:3312) → `_free_blocks` (:3348) → `_free_request_blocks` (:3369) → `kv_cache_manager.free(request)` (:3374).

### 2.5 KV cache stack (details in doc 04)

`KVCacheManager` (`vllm/v1/core/kv_cache_manager.py:132`) → coordinator (`get_kv_cache_coordinator`, `vllm/v1/core/kv_cache_coordinator.py:832`) → `SingleTypeKVCacheManager` (`vllm/v1/core/single_type_kv_cache_manager.py:48`) → `BlockPool` (`vllm/v1/core/block_pool.py:107`).

- Prefix hit: `get_computed_blocks` (`kv_cache_manager.py:315`) → `coordinator.find_longest_cache_hit` (`kv_cache_manager.py:353`) → `FullAttentionManager.find_longest_cache_hit` (`single_type_kv_cache_manager.py:883`) → `block_pool.get_cached_block` (`single_type_kv_cache_manager.py:928`).
- Allocation: `allocate_slots` (`kv_cache_manager.py:428`):
  - `allocate_new_computed_blocks` (:659), which leads to `block_pool.touch` (`single_type_kv_cache_manager.py:419`);
  - `allocate_new_blocks` (:668), which leads to `block_pool.get_new_blocks` (`single_type_kv_cache_manager.py:534`);
  - `cache_blocks` (:689), which leads to `block_pool.cache_full_blocks` (`single_type_kv_cache_manager.py:661`).

### 2.6 Execution (details in doc 03)

- `Executor.get_class` (`vllm/v1/executor/abstract.py:67`) picks the executor. `UniProcExecutor` (`vllm/v1/executor/uniproc_executor.py:51`) forwards `execute_model` (:119) and `sample_tokens` (:134) to the worker through `collective_rpc`.
- On CPU the worker is `CPUWorker` (`vllm/v1/worker/cpu_worker.py:32`; set at `vllm/platforms/cpu.py:378`). It uses `CPUModelRunner` (`vllm/v1/worker/cpu/model_runner.py:10`), a subclass of `GPUModelRunner` (`vllm/v1/worker/gpu/model_runner.py:209`). The standalone runner is chosen only when the platform asks for it (`cpu_worker.py:149-158`).
- The result type is `ModelRunnerOutput` (`vllm/v1/outputs.py:274`): `req_ids` (:276) and `sampled_token_ids: list[list[int]]` (:282).

### 2.7 Back to the frontend: streaming

8. The engine core puts `EngineCoreOutputs` (`vllm/v1/engine/__init__.py:354`), which contain `EngineCoreOutput` items (:286), onto `output_queue`. They go out over ZMQ.
9. `AsyncMPClient` receives them in an asyncio task, `process_outputs_socket` (`core_client.py:1256`), and puts them on `outputs_queue` (`core_client.py:1302`).
10. `AsyncLLM._run_output_handler` (`async_llm.py:883`) is a background task. It:
    - gets `await engine_core.get_output_async()` (`async_llm.py:907`; `core_client.py:1312`);
    - calls `output_processor.process_outputs(...)` (`async_llm.py:932`);
    - updates stats (`async_llm.py:951`) and the stat loggers (`async_llm.py:957`).
11. `OutputProcessor` (`vllm/v1/engine/output_processor.py:587`), in `process_outputs` (:764), detokenises incrementally through the `RequestState` detokenizer (:198, :226), builds `make_request_output` (:378), and calls `req_state.queue.put(request_output)` (:688).
12. `RequestOutputCollector` (`output_processor.py:55`):
    - `put` (:71) **merges** successive outputs with `self.output.add(...)` when the consumer is slower than the producer;
    - `get` (:87) waits on an `asyncio.Event`.

    `RequestOutputKind` decides what each output carries (`vllm/sampling_params.py:208`): `CUMULATIVE`, `DELTA` or `FINAL_ONLY`.
13. `generate` loops `out = q.get_nowait() or await q.get()` (`async_llm.py:822`) and `yield out` (`async_llm.py:829`) until `out.finished`.

## 3. How request data is wrapped at each layer

| Layer | Object | Lives in | Defined |
|---|---|---|---|
| User | prompt + `SamplingParams` | frontend | `vllm/sampling_params.py` |
| Wire | `EngineCoreRequest` (msgspec) | frontend → core | `vllm/v1/engine/__init__.py:186` |
| Core | `Request` (status, block hashes, token lists) | engine core | `vllm/v1/request.py:64`; status enum `:427` |
| Scheduler → executor | `SchedulerOutput` | engine core | built at `scheduler.py:1795` |
| Executor → scheduler | `ModelRunnerOutput` | engine core | `vllm/v1/outputs.py:274` |
| Wire back | `EngineCoreOutputs` / `EngineCoreOutput` | core → frontend | `vllm/v1/engine/__init__.py:354/:286` |
| Frontend state | `RequestState` (detokenizer, queue) | frontend | `output_processor.py:185` |
| User | `RequestOutput` | frontend | produced at `output_processor.py:378` |

Fields that matter for this project and travel with the request:

- `session_id`: `EngineCoreRequest.session_id` (`vllm/v1/engine/__init__.py:243`) → `Request.session_id` (`request.py:81`, stored at :212).
- `cache_salt` (`request.py:76`, :197).
- `SamplingParams.extra_args` (`sampling_params.py:420`). `Request.__init__` already reads it (`request.py:126`).

## 4. How statistics flow (hit ratio)

- `PrefixCacheStats` (`vllm/v1/metrics/stats.py:122`; base `BaseCacheStats` :24, `record` :139) is held by `KVCacheManager` (`kv_cache_manager.py:163`).
- It is filled by `record_prefix_cache_stats` (`kv_cache_manager.py:304`), which the scheduler calls (`scheduler.py:1596`).
- It is swapped out by `make_prefix_cache_stats` (`kv_cache_manager.py:247`) into `SchedulerStats.prefix_cache_stats` (`stats.py:227`, field :253) during `Scheduler.make_stats` (`scheduler.py:3568`).
- It reaches the frontend on `EngineCoreOutputs.scheduler_stats` and arrives at `logger_ref[0].record(...)` (`async_llm.py:957`).
- The rolling hit rate is `CachingMetrics.observe` (`stats.py:60`) / `hit_rate` (`stats.py:114`).

## 5. Open questions for M1 (answer them with breakpoints, then record the answers here)

- [ ] Where exactly are `Request.block_hashes` computed and extended as tokens are appended? Start from `vllm/v1/engine/core.py:1330` and `request.py:243`.
- [ ] How does chunked prefill split a long prompt across steps, and when do the block hashes become "full" and cached?
- [ ] Where does `AsyncLLM` apply `RequestOutputKind`, and what is the default for `generate`?
- [ ] When the async output handler falls behind, how often does the collector merge outputs?
- [ ] How does `cpu.py:366-375` interact with `VLLM_ENABLE_V1_MULTIPROCESSING`? The default `"1"` switches `uni` to `mp`.
