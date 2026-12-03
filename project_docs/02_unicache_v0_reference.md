# 02: UniCache in v0: where the reference code lives, and how it maps to v1

`UniCache/` is a fork of vLLM **v0.8.5** (paper §6: "prototype ... on top of
vLLM v0.8.5"). It is git-ignored and **read-only**. Every path below is under
`UniCache/`. The UniCache logic is entirely in the **v0** engine. The
user-supplied diff of UniCache against stock v0.8.5 (`comparison_report.txt`,
`exact_diff.patch.txt`; not in the repo) does show two changed v1 files, but
they look like version drift, not UniCache work (see §7).

## 1. Naming: paper vs code

| Paper | Code |
|---|---|
| UniCache | `EvictionPolicy.SimpleHYBRID`, class `SimpleHYBRIDEvictor` (`vllm/core/evictor.py:1254`) |
| UniCache-OPT (§6.5) | policy string `"SimpleHYBRID-OPT"` (`evictor.py:1290-1294`) |
| IntervalCDF(·), log-normal | `_cached_lognorm_cdf` (`evictor.py:1167`) with **hard-coded** `(mu, sigma)` in `TASK_CONFIG` (`evictor.py:1177-1183`) |
| Queue weights α_q | `self.alpha_balance` dict (`evictor.py:1273-1286`) |
| Algorithm 2 (weight update) | `update_alpha_balance(smooth=0.1, eps=1e-3, T=0.2)` (`evictor.py:1702`) |
| OutputSimulator | `vllm/simulator/output_simulator.py:17` |
| Virtual clock | `VirtualTimer` (`vllm/simulator/timer_utils.py:3`) |
| Algorithm 3 (simulation loop) | `Simulator.engine_loop` (`vllm/simulator/simulator.py:251`) |

## 2. The eviction policies (`vllm/core/evictor.py`)

- `EvictionPolicy` enum: `:27`. Abstract `Evictor`: `:43`. Factory `make_evictor`: `:1867`.
- Baselines: `OPTEvictor` :100, `OffsetEvictor` :178, `LRUEvictor` :265, `WAEvictor` :375, `LFUEvictor` :529, `FIFOEvictor` :605, `ARCEvictor` :694, `LeCaREvictor` :962.

### `SimpleHYBRIDEvictor` (UniCache), `evictor.py:1254`

**Queues** (`evictor.py:1259-1267`): `evict_first`, `single`, `text`, `file`, `image`, `search`, `agentic`.

- The paper describes 4 queues: evict-first, agentic, chat and single-turn (§5.2, Fig. 9).
- The code splits "chat" into `text`, `file`, `image` and `search`.

**Assigning a block to a queue**: `_select_queue_name` (`evictor.py:1302-1326`).

- Multi-turn types go to their own queue.
- A `SINGLE_TURN` block goes to `evict_first` if it is a decode block, otherwise to `single`.
- `SINGLE_TURN_RANDOM` (untemplated tasks) always goes to `evict_first`. This matches the paper's Implications 3 and 4.

**Evicting**: `_naive_evict` (`evictor.py:1429`).

1. Drain `evict_first` first. It is a heap keyed by `-num_tokens`, so the largest offset leaves first.
2. Otherwise, pop one valid candidate per queue:
   - multi-turn heaps are keyed by `(last_accessed, -tokens)`;
   - the single-turn heap is keyed by `(-tokens, access_count, last_accessed)`.
3. Every 10 simulator steps, call `update_alpha_balance` (gated on `output_simulator.step_track`).
4. Evict the candidate with the lowest `calculate_priority`. Ties go to the larger offset. Push the other candidates back.

Entries in the heaps are invalidated lazily: a popped entry is checked against `free_table` together with `last_accessed` and `content_hash`.

**Priority**: `SimpleHYBRIDlockMetaData.calculate_priority` (`evictor.py:1214`). The class name's typo is in the source.

- Multi-turn: `alpha * (1 - lognormCDF(int(elapsed), mu, sigma))`. This matches the paper.
- Single-turn: `offset_factor * alpha * exp(-elapsed/600)`, with `_INV_HALF_LIFE = 1/600` (`evictor.py:1185`).
  - **Difference from the paper:** the paper's single-turn score is `1 - offset/max_offset` (§5.2; Alg. 1 line 22) and has no time decay.
  - The decay can be turned off with env `SimpleHYBRID_Disable_Single_Time_Decay=1`, and α with `SimpleHYBRID_Disable_HIT_EFFICIENCY=1`. Both are read in `calculate_priority`.
  - `max_offset` is a fixed 2048 (`self.max_num_first_offset`, set in `__init__`).

**Log-normal parameters** (`TASK_CONFIG`, `evictor.py:1177-1183`):

| Task | (mu, sigma) |
|---|---|
| text | (4.77, 1.279) |
| image | (4.4449, 1.09066) |
| search | (4.961663, 1.13877) |
| file | (5.07658, 1.06383) |
| agentic | (1.81, 1.092) |

Agentic matches the paper's §6.1 values (1.81, 1.092). For chat, the paper reports (4.15, 0.971), and the authors' Hybrid mix uses exactly that for ShareGPT think times (`TaskData/Hybrid/test1/tasks_config.yaml:56-57`). The evictor's "text" CDF uses (4.77, 1.279) instead, so arrival generation and eviction scoring use different parameters in v0. Ask the user which to use for the v1 policy.

**Weight update**: `update_alpha_balance` (`evictor.py:1702`).

1. Efficiency = (share of hit tokens) / (share of cache occupancy), per queue.
2. Divide by the mean and raise to `(1/T)`.
3. Clip to `[max(0.001, μ-2σ), min(10, μ+2σ)]`.
4. EMA: `smooth*prev + (1-smooth)*new`.

This matches Algorithm 2 with β = 0.1 and T = 0.2. Hit-token counts come from `output_simulator.tracked_hit_stats` (`output_simulator.py:56`), which `update_hit_rates` fills (`output_simulator.py:94`).

## 3. How metadata reaches the evictor (v0 plumbing)

- **v0 has no `task_type` field on the request.** Everything is encoded in a string, `conv_key = f"id_{data['id']}_turn_{turn_id}"` (`vllm/simulator/simulator.py:85`).
  - `OutputSimulator.parser_conv_key` (`output_simulator.py:210`) parses it.
  - The task type is then inferred from the session-id **prefix**: `ShareGPT-multi-turn`, `image_`/`search_`/`file_`, `alfred_`, or `apps_`/`mind2web_` (`vllm/core/block/prefix_caching_block.py:1005-1035`).
- `mark_blocks_simple_hybrid_atrribute` (`prefix_caching_block.py:1005`) then calls `self.evictor.update(block_id, now, task_type, is_decode)` (around `:1051`).
- The policy is chosen with the CLI flag `--eviction-policy` (`UniCache/run_simulation.py:39-47`, default `"FIFO"`).
  - It is stored in the global `GLOBAL_SIMULATOR_CONFIG` by `setup_simulator_config` (`vllm/simulator/config.py:11`).
  - The scheduler reads it (`vllm/core/scheduler.py:463`).

## 4. The v0 simulator

The v1 design (doc 03) reuses the v0 data format and arrival process, so the
details below matter.

### 4.1 Trace injection (`vllm/simulator/simulator.py`)

- Data: `read_simulator_data` reads up to `max_record` JSONL lines
  (`vllm/simulator/data_parser.py:132-149`); `get_data_from_config` keeps a
  merged and a per-task view (`simulator.py:41-66`).
- Request: `build_simulator_request` (`simulator.py:69-94`) sends the turn's
  **text** (`input_text`) with `SamplingParams(temperature=0,
  max_tokens=len(response_ids))`, and uses `conv_key` as the request id.
  The prompt is re-tokenised by the engine; the stored `input_ids` are not
  sent.
- Arrivals (`init_heap`, `simulator.py:210-248`): per task, shuffle the
  sessions and draw Poisson arrivals with seed `seed + task_id`
  (`generate_poisson_requests`, `vllm/simulator/utils.py:61-70`); push turn 1
  onto a min-heap `(time, counter, request)`.
- Next turn (`_maybe_schedule_next_turn`, `simulator.py:369-410`): wait 0 if
  `mu == sigma == 0`, else a log-normal draw from a per-session RNG
  (`_init_session_rngs`, `simulator.py:177-185`). The `max_trace_duration`
  check is commented out (`simulator.py:400-402`).
- Release (`_check_future_requests`, `simulator.py:337-356`): add every
  request due at or before the clock, passing `conv_key`.
- Results (`save_result`, `simulator.py:420-544`): `args.json`,
  `summary.json` (global and per-request hit-rate summary), `config_out.yaml`,
  plots, and `simulator_data.pkl` (`output_simulator.py:272-300`).

### 4.2 Output simulation (`vllm/simulator/output_simulator.py`)

- `bind_request_id(request_id, conv_key)` (`output_simulator.py:65-85`) is
  called from `LLMEngine.add_request` (`vllm/engine/llm_engine.py:798`).
- `simulate_outputs` (`output_simulator.py:219-270`) emits
  `response_ids[len(already_generated)]`, then EOS once the trace is used
  up. Since `response_ids` already end with EOS
  (`vllm/simulator/data_parser.py:99-106`), the request finishes after
  exactly `len(response_ids)` tokens.
- `update_hit_rates` (`output_simulator.py:94-165`): hit rate =
  `computed_token / prompt_token`, once per request; also feeds
  `tracked_hit_stats` per queue with a 0.95 decay of the other queues
  (`:146-154`), which UniCache's α update reads. The caller computes
  `computed_token = len(common_computed_block_nums) * block_size`
  (`vllm/core/scheduler.py:1603-1608`).

### 4.3 Engine-side hooks and timing

- `UniCache/vllm/engine/llm_engine.py:275` creates the `OutputSimulator`.
- In simulation mode the **model executor is never created**
  (`llm_engine.py:288-291`), and the block counts come straight from
  `--simulator-num-gpu-blocks` / `--simulator-num-cpu-blocks`
  (`llm_engine.py:444-470`). No model weights are ever needed.
- The scheduler and engine read the virtual clock for `now` and arrival
  times (`vllm/core/scheduler.py:1108-1109`, `:1534-1542`;
  `llm_engine.py:820-821`, `:1076-1077`).
- In `step`, it **replaces** the model output with `self.output_simulator.simulate_outputs(seq_group_metadata_list)` (`llm_engine.py:1507-1508`; method at `output_simulator.py:219`). That replays the trace's `response_ids`.
  - **Observation:** the call to `simulate_outputs` is not inside an `else:`. When `disable_simulation` is set, the real outputs from `execute_model` (`llm_engine.py:1504-1506`) are overwritten anyway.
  - This reading comes from the code at those lines. Whether it is intended is `UNVERIFIED`.
- **Timing** (`vllm/simulator/simulator.py:260-303`):
  - The step counts as prefill if the *first* output has exactly one token.
  - Prefill time is `eval(ttft_expr, batch_size, max_len)`, where `max_len` is the max **full prompt length** in the batch. It is not the number of uncached tokens.
  - Decode time is a constant `simulator_tpot`.
  - Then `GLOBAL_TIMER.advance(delta_t)`.
  - Defaults (`UniCache/run_simulation.py:67-81`): TTFT `3.9e-05 * batch_size**0.997 * max_len**1.014`, TPOT `0.01`.
  - **Implication:** prefix hits do not shorten simulated prefill in v0. Record this as a design point for our v1 simulator.
- Idle jump: `GLOBAL_TIMER.set_time(next_event_time)` (`simulator.py:327`). Next turn: `_maybe_schedule_next_turn` (`simulator.py:369`).
- The engine is created with `LLM(..., load_format="dummy", enable_chunked_prefill=False, ...)` (`UniCache/run_simulation.py:178-189`). Random weights are fine because the outputs are replayed.

## 5. Data, models and task configs

**Demo** (`UniCache/demo/`):

- `run.sh`: the CPU simulation command (`VLLM_USE_V1=0`, `VLLM_PLATFORM=cpu`,
  Llama-3.1-8B-Instruct config, `--block-size 8`, `--max-num-seqs 32`,
  10000 GPU blocks, `SimpleHYBRID`). `run_gpu.sh` is the real-GPU variant
  with `--disable-simulation` and `--block-size 16`.
- `tasks_config.yaml`: one ShareGPT task, `lambda 1`, `mu = sigma = 0`,
  `max_record 20`.
- `ShareGPT_cleaned_valid_session_data_head20.jsonl`: 20 sessions in the
  format `{"<id>": {id, num_turns, turn_k: {input_text, input_ids,
  response_text, response_ids}}}`, Llama-3 token IDs (the first session has
  6 turns; turn 1 has 70 prompt and 245 response tokens).

**Data pipeline:** raw ShareGPT-style JSON (`{"id", "conversations": [{"from",
"value"}]}`) → `prepare_session_data.py` (`UniCache/prepare_session_data.py:23-27`)
→ `prepare_simulator_data_streaming_jsonl`
(`vllm/simulator/data_parser.py:152-167`) → `*_session_data.jsonl`.

- Turn *k*'s prompt is the whole conversation up to the *k*-th user message,
  rendered with the chat template with a fixed `date_string`
  (`data_parser.py:12-34`, `:88-97`), so turns of one session share a growing
  prefix.
- `response_ids` = the assistant message + EOS (`data_parser.py:99-106`).

**Models** (`UniCache/models/`): `download.sh` uses `modelscope download
--exclude "*.safetensors"`, so each folder has only `config.json`, the
tokenizer and the chat template (81 MB in total). Folders:
Llama-3.1-8B-Instruct, Llama-3.2-1B-Instruct, Llama-3.2-3B, Meta-Llama-3-70B,
Qwen2.5-14B, Qwen2.5-32B. The trace's token IDs depend on which tokenizer
`data.sh` used: Llama-3.1-8B-Instruct for AgentBank and ToolBench
(`TaskData/AgentBankData/data.sh:5`, `TaskData/ToolBench/data.sh:6`),
Qwen2.5-14B for Codeparrot, ShareGPT and mashqa as checked in
(`TaskData/Codeparrot/data.sh:5`, `TaskData/SharedGPT-multi-turn/data.sh:8`,
`TaskData/mashqa_data/data.sh:5`). The Hybrid mixes point at
`Llama-3.1-8B-Instruct/` outputs for every dataset
(`TaskData/Hybrid/test1/tasks_config.yaml`), so regenerate with the Llama
tokenizer.

**TaskData** (`UniCache/TaskData/`): one folder per dataset with a readme,
a `prepare_data.py` (raw → conversations) and `data.sh` (conversations →
session JSONL). None of the JSONL files are generated yet.

| Folder | Source (from its readme) | Paper role |
|---|---|---|
| `SharedGPT-multi-turn` | ShareGPT V3 from Hugging Face, then `clean_ShareGPT_V3.py`, `deduplicate.py` | multi-turn chat |
| `AgentBankData` | AgentBank; `Alfred_scale_up.py` scales Alfred and adds a unique prefix per session | agentic (alfred), templated single-turn (apps, mind2web) |
| `ToolBench` | Preble dataset backup (OneDrive link) | single-turn |
| `mashqa_data` | Google Drive link | single-turn |
| `Codeparrot` | `prepare_data.py` | single-turn |
| `Hybrid/test1..9`, `testwa` | mixes of the above, one `tasks_config.yaml` + `run.sh` each | §6 experiments |
| `analyze_data.py` | session/turn/token statistics for all `*_session_data.jsonl` | |

`Hybrid/test1/tasks_config.yaml` mixes AgentBank_apps, Codeparrot, mashqa and
ToolBench (`mu = sigma = 0`, 1800 sessions each), AgentBank_alfred
`(1.81, 1.092)` (`:46-47`) and ShareGPT **`(4.15, 0.971)`** (`:56-57`, the
paper's chat values). Its `run.sh` sweeps 50k-100k GPU blocks with
`SimpleHYBRID_Disable_Single_Time_Decay=1` (`TaskData/Hybrid/test1/run.sh:4`,
`:7`), i.e. the authors' own experiment **turns the single-turn time decay
off**.

## 6. v0 → v1 concept mapping

| v0 (UniCache) | v1 equivalent / plan | v1 location |
|---|---|---|
| `Evictor.evict()` returns a victim | victim = head of `FreeKVCacheBlockQueue`, taken in `get_new_blocks` | `vllm/v1/core/block_pool.py:681`, `:696` |
| `Evictor.add` / `update` on free or access | `free_blocks` (append/prepend), `touch` (remove from queue) | `block_pool.py:812`, `:788` |
| per-block metadata (`task_type`, `is_decode`, offset) | side table keyed by `block_id`, filled in `cache_full_blocks` (the only `BlockPool` method that receives the `Request`) | `block_pool.py:203` |
| `conv_key` string carrying task and session | `Request.session_id` + `SamplingParams.extra_args["task_type"]` | `vllm/v1/request.py:212`; `vllm/sampling_params.py:420` |
| `--eviction-policy` global config | env var or config field read when `BlockPool` is built | see doc 04 §5 |
| `OutputSimulator.simulate_outputs` | model-free `SimWorker.execute_model` returning `ModelRunnerOutput` | `vllm/v1/outputs.py:274`; doc 03 §4.5 |
| skip model executor; forced block counts | `SimExecutor` with no model + `num_gpu_blocks_override` | doc 03 §4.6-4.7 |
| `GLOBAL_TIMER` (in-process) | `VirtualClock` owned by the `SimWorker`, read by the in-process driver | doc 03 §4.4, §4.8 |
| `update_hit_rates` | `RequestOutput.num_cached_tokens` | `vllm/outputs.py:206`; doc 03 §4.9 |
| `output_simulator.tracked_hit_stats` (hits per queue) | per-queue hit counting at `touch` / `get_computed_blocks` time, inside the policy | `vllm/v1/core/single_type_kv_cache_manager.py:419` |
| block offset `num_hashed_tokens` | `KVCacheBlock.block_hash_num_tokens` | `vllm/v1/core/kv_cache_utils.py:159` (dataclass fields) |

## 7. What the UniCache diff against v0.8.5 shows

From the user-supplied diff (`comparison_report.txt`: 88 files only in
UniCache, 18 files changed). Points that matter for the v1 port:

- **Simulation hooks in the v0 engine:** executor skip and block override
  (§4.3), `conv_key` parameter on `add_request` plus `bind_request_id`
  (`vllm/engine/llm_engine.py:749`, `:798`), virtual clock in the scheduler,
  and the `update_hit_rates` call (§4.2).
- **Block manager:** `access_all_blocks_in_seq` gains `is_prefill`,
  `request_id` and token-id arguments (`vllm/core/block_manager.py:348`,
  `:377-385`), and one tracker class per policy
  (`vllm/core/block/prefix_caching_block.py:35-264`, e.g. `LFUBlockTracker`
  :131, `SimpleHybridBlockTracker` :227). v0 LFU counts an access only on
  prefill (`block_manager.py:377`); decide whether v1 LFU should too
  (doc 04 §4).
- **v1 files changed:** `vllm/v1/core/sched/scheduler.py` (a
  `finished_req_ids` guard removed) and
  `vllm/v1/attention/backends/flash_attn.py` (sliding-window code removed).
  Neither relates to UniCache; treat as version drift.
- **Other:** `vllm/platforms/interface.py` makes async output processing
  unsupported (a `return False`), `vllm/utils.py` carries CPU-worker hacks,
  and OPT requires `PYTHONHASHSEED=0` (`vllm/simulator/config.py:47-51`).
