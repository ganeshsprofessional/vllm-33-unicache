# 06: Running and checking the simulator (`v1sim`)

How to run the trace-driven simulator, how to reproduce the cache-budget
table, and how to check that it really works. Every number here comes from
the commands in this doc, run on 2026-12-03 (session 5). Design and
rationale are in doc 03.

## 1. What the simulator is, and what it is not (yet)

`v1sim` replays session traces (UniCache's v0 format) through vLLM v1's
**real** control plane. Only the GPU is replaced:

```
v1sim.driver.Simulator  (paper §3, Algorithm 3: virtual clock, lock-step)
  │ add_request(prompt_token_ids, arrival_time=t_virtual)
  ▼
LLMEngine → EngineCore → Scheduler → KVCacheManager → BlockPool   <- stock vLLM v0.33.0
  │ execute_model(SchedulerOutput)
  ▼
SimExecutor → SimWorker   <- simulated: returns the trace's next token and
                             advances the clock by the timing model
```

Real vLLM code decides admission, batching, preemption, prefix-cache
lookups, block allocation and LRU eviction. The simulator only supplies the
tokens (from the trace) and the time each step takes (the paper's model:
`a·BS^b·L^c` for a step with prefill, `tpot` for a decode step).

**In M2's scope and working:**

- v0 task configs and traces;
- v0-identical arrivals and think times;
- virtual clock;
- exact token replay, including after preemption;
- prefix-cache hits, evictions and preemptions as vLLM v1 does them;
- per-request results, a run summary and an optional per-step log;
- budget sweeps;
- an independent checker.

**Not built yet (by plan, see doc 05):**

- **Other eviction policies.** Only stock LRU runs today. LFU and UniCache are
  M4-M6 (doc 04).
- **The paper's mixed workloads.** Their JSONL files are not generated yet
  (M3). Only the 20-session ShareGPT demo trace exists.
- **Plots and the `AsyncLLM` front end.** Neither is in M2's scope.

## 2. Setup

```bash
cd ~/vllm-latest-clone
source .venv/bin/activate
export VLLM_ENABLE_V1_MULTIPROCESSING=0   # required: lock-step, in-process engine
export VLLM_LOGGING_LEVEL=WARNING         # optional: hides vLLM's INFO lines
```

`pytest` was installed into `.venv` with `uv pip install pytest`.

## 3. Run once

```bash
python -m v1sim.run --task-config UniCache/demo/tasks_config.yaml \
    --num-blocks 10000 --run-dir results/demo_10000 --step-log
```

Output (about 1 s):

```
requests=82 hit_rate=0.9198 qttft_mean=0.034s evictions=0 preempted=0 virtual_time=39.1s wall=0.9s -> results/demo_10000
```

### Options

| flag | default | meaning |
|---|---|---|
| `--task-config` | required | v0-format `tasks_config.yaml`; `data_path` is resolved against the repo root, `UniCache/`, then the config's folder |
| `--num-blocks` | required | KV cache budget in blocks; one block is vLLM's null block |
| `--block-size` | 32 | tokens per block; must be a multiple of 32 (doc 03 D10) |
| `--max-num-seqs` | 32 | max running requests (v0's value) |
| `--max-model-len` | 131072 | capped at `(num_blocks-1)*block_size` (doc 03 §4.7) |
| `--chunked-prefill` | off | v1-native chunked prefill |
| `--prefill-len` | `full` | `L` in the prefill time: full prompt (v0) or `scheduled` tokens |
| `--prefill-a/-b/-c`, `--tpot` | 3.9e-05, 0.997, 1.014, 0.01 | timing model (v0's defaults) |
| `--run-dir` | `results/{blocks}_lru_{timestamp}` | where this run's files go; must not exist |
| `--step-log` | off | also write `steps.jsonl` |

A trace request longer than the budget can hold stops the run before it
starts, with an error naming the request.

### Output files

| file | contents |
|---|---|
| `requests.jsonl` | one row per request (below) |
| `summary.json` | global and per-task hit rate, per-request hit-rate distribution, QTTFT mean/min/max/std/p50/p90/p99, preempted requests, evictions, steps, final virtual time, wall time, and vLLM's own `PrefixCacheStats` totals |
| `steps.jsonl` | (with `--step-log`) one row per engine step |
| `args.json`, `config_out.yaml` | the exact configuration, for re-running |

A row of `requests.jsonl` (times are virtual seconds):

```json
{"request_id": "id_ShareGPT-multi-turn-QWJhYvA_0_turn_2", "session_id": "ShareGPT-multi-turn-QWJhYvA_0",
 "task": "ShareGPT-Multi-Turn", "turn": 2, "prompt_len": 360, "response_len": 320, "cached_tokens": 288,
 "arrival": 17.3167, "first_token": 17.3320, "finish": 20.7151, "num_admissions": 1}
```

`cached_tokens` is vLLM's prefix-cache hit for the request.
QTTFT = `first_token - arrival`. `num_admissions > 1` means the request was
preempted and resumed.

A row of `steps.jsonl`:

```json
{"step": 1453, "t": 17.3320, "dt": 0.015246, "prefill_reqs": 1, "decode_reqs": 10,
 "scheduled_tokens": 82, "cached_tokens_admitted": 288, "running": 11, "waiting": 0,
 "free_blocks": 9712, "cached_blocks": 291, "evictions_total": 0, "finished": []}
```

- `running` and `waiting` come from vLLM's scheduler stats.
- `free_blocks` and `cached_blocks` are read from vLLM's `BlockPool`.
- `evictions_total` counts the blocks vLLM evicted from its prefix cache.

## 4. Reproduce the budget table

```bash
python -m v1sim.sweep --task-config UniCache/demo/tasks_config.yaml \
    --num-blocks 74 100 150 200 300 500 1000 2000 10000 --out results/sweep_demo
```

It takes about 20 s and writes:

- `results/sweep_demo/<blocks>/`: a full run directory for each budget;
- `sweep.csv` and `sweep.md`: the table below.

Any other `v1sim.run` flag can be added, for example `--block-size 64`.
74 blocks is the smallest budget that works: the longest request is
2335 tokens, ⌈2335/32⌉ = 73 usable blocks, plus the null block.

| blocks | requests | hit_rate | cached_tokens | prompt_tokens | evictions | preempted | qttft_mean_s | qttft_p99_s | virtual_time_s | steps |
|---|---|---|---|---|---|---|---|---|---|---|
| 74 | 82 | 0.0785 | 4736 | 60326 | 2588 | 34 | 11.8451 | 24.4933 | 137.71 | 13111 |
| 100 | 82 | 0.1066 | 6432 | 60326 | 2447 | 25 | 7.1035 | 16.6382 | 99.89 | 9340 |
| 150 | 82 | 0.1369 | 8256 | 60326 | 2315 | 25 | 3.3633 | 7.9633 | 68.63 | 6292 |
| 200 | 82 | 0.2212 | 13344 | 60326 | 2102 | 14 | 1.6350 | 5.7615 | 55.82 | 5007 |
| 300 | 82 | 0.7554 | 45568 | 60326 | 945 | 10 | 0.2290 | 1.7151 | 42.26 | 3701 |
| 500 | 82 | 0.9198 | 55488 | 60326 | 352 | 0 | 0.0335 | 0.0798 | 39.07 | 3489 |
| 1000 | 82 | 0.9198 | 55488 | 60326 | 0 | 0 | 0.0335 | 0.0798 | 39.07 | 3489 |
| 2000 | 82 | 0.9198 | 55488 | 60326 | 0 | 0 | 0.0335 | 0.0798 | 39.07 | 3489 |
| 10000 | 82 | 0.9198 | 55488 | 60326 | 0 | 0 | 0.0335 | 0.0798 | 39.07 | 3489 |

The table is the same on every run: the simulator is deterministic, which a
test checks.

How to read it:

- **Hit rate rises with the budget and levels off at 0.9198.** That ceiling
  is what an infinite cache gives (check 7 in §5.2).
- **Smaller budgets cause evictions and preemptions.** Queues grow, so QTTFT
  and total virtual time rise.
- **500 blocks still evicts 352 blocks but loses no hits.** LRU happened to
  evict only blocks that nobody needed again. When the cache evicts blocks
  that *are* needed again (at 300 blocks and below), the hit rate collapses.
  That gap is what a better eviction policy (UniCache) targets.

## 5. Is it really working? Checks you can run

### 5.1 Unit and integration tests

```bash
python -m pytest v1sim/tests -q        # 26 passed in about 17 s
```

| test file | what it proves |
|---|---|
| `test_config_trace.py` | the demo and the paper's Hybrid configs load; bad configs and block sizes that are not multiples of 32 are rejected |
| `test_workload.py` | arrival times, session order and think times equal a direct transcription of v0's numpy calls |
| `test_timing.py` | clock rules; a lone request finishes at exactly `arrival + a·L^c + (R-1)·tpot` |
| `test_replay.py` | hand-computed hits on a 3-session fixture; a fully cached prompt hits `⌊(L-1)/32⌋·32`; a tight budget gives fewer hits; preemption then resume replays exactly; an oversize request is rejected; two runs are byte-identical; vLLM's stats equal the per-request sums |
| `test_check_sweep.py` | the checker passes on real runs and **fails on a corrupted one**; the sweep writes a table |

The driver also checks two things on every finished request during every
run, and raises an error if either fails:

- the tokens vLLM returned are exactly the trace's response;
- vLLM's `num_cached_tokens` equals the hit the worker saw at admission.

### 5.2 The independent checker

```bash
python -m v1sim.check results/demo_10000
```

The checker uses the run's output files and the trace. It does not use the
simulator's workload or worker code: it re-derives v0's formulas and an
infinite-cache oracle from the raw token IDs.

```
PASS  every trace turn ran exactly once  [82 turns in trace, 82 rows]
PASS  prompt/response lengths equal the trace  [0 bad]
PASS  turn-1 arrivals equal v0's Poisson process  [max err 0.00e+00]
PASS  turn k+1 arrival = turn k finish + think time  [max err 0.00e+00]
PASS  arrival + a*L^c <= first_token <= finish  [0 violations]
PASS  hits are block-aligned and <= floor((L-1)/B)*B  [0 bad]
PASS  no evictions: every hit equals the infinite-cache oracle  [oracle 55488 tokens, simulator 55488; 0 differ]
PASS  vLLM PrefixCacheStats == sum of request rows  [engine hits 55488, rows 55488]
PASS  summary hit rate recomputes from rows  [0.919802]
PASS  final virtual time >= last finish
PASS  step log: time and evictions monotone, block counts in range
PASS  step log: evictions match summary  [0]
PASS  step log: every request finishes in some step

ALL CHECKS PASSED
```

The oracle check is the strongest one. With no evictions, **each of the 82
requests** gets exactly the hit that pure token-prefix matching predicts.
In that matching, a request may reuse every full 32-token block of any
earlier finished request's prompt plus response (minus the last sampled
token).

The same command on a run with evictions, `results/sweep_demo/150`:

```
PASS  evictions happened: total hits <= infinite-cache oracle  [oracle 55488, simulator 8256, lost to eviction 47232, evictions 2315]
...
ALL CHECKS PASSED
```

**Negative control (the checker is not a rubber stamp).** Copy a run and
corrupt two numbers:

```bash
cp -r results/demo_10000 results/tampered
python - results/tampered/requests.jsonl <<'EOF'
import json, sys
p = sys.argv[1]
rows = [json.loads(l) for l in open(p)]
rows[5]["cached_tokens"] += 32      # claim one extra cached block
rows[9]["arrival"] += 0.5           # shift one arrival
open(p, "w").writelines(json.dumps(r) + "\n" for r in rows)
EOF
python -m v1sim.check results/tampered; echo "exit=$?"
```

```
FAIL  turn-1 arrivals equal v0's Poisson process  [max err 5.00e-01]
FAIL  arrival + a*L^c <= first_token <= finish  [1 violations]
FAIL  no evictions: every hit equals the infinite-cache oracle  [oracle 55488 tokens, simulator 55520; 1 differ]
FAIL  vLLM PrefixCacheStats == sum of request rows  [engine hits 55488, rows 55520]
FAIL  summary hit rate recomputes from rows  [0.920333]
5 CHECK(S) FAILED
exit=1
```

### 5.3 Follow one session by hand

Session `ShareGPT-multi-turn-QWJhYvA_0` has 6 turns. Each turn's prompt is
the whole conversation so far. Print its rows:

```bash
python - <<'EOF'
import json
for d in ["results/sweep_demo/10000", "results/sweep_demo/150"]:
    print(d)
    rows = [json.loads(l) for l in open(d + "/requests.jsonl")]
    for r in sorted((r for r in rows if r["session_id"] == "ShareGPT-multi-turn-QWJhYvA_0"),
                    key=lambda r: r["turn"]):
        print(r["turn"], r["prompt_len"], r["response_len"], r["cached_tokens"],
              round(r["arrival"], 3), round(r["first_token"], 3), round(r["finish"], 3),
              r["num_admissions"])
EOF
```

With 10000 blocks (no eviction):

| turn | prompt | response | cached | by hand: ⌊(prev prompt + prev response − 1)/32⌋·32 | arrival | first token | finish |
|---|---|---|---|---|---|---|---|
| 1 | 70 | 245 | 0 | (first turn) | 14.604 | 14.616 | 17.317 |
| 2 | 360 | 320 | 288 | ⌊314/32⌋·32 = 288 | 17.317 | 17.332 | 20.715 |
| 3 | 707 | 276 | 672 | ⌊679/32⌋·32 = 672 | 20.715 | 20.745 | 23.696 |
| 4 | 1025 | 290 | 960 | ⌊982/32⌋·32 = 960 | 23.696 | 23.740 | 26.901 |
| 5 | 1336 | 308 | 1312 | ⌊1314/32⌋·32 = 1312 | 26.901 | 26.959 | 30.247 |
| 6 | 1666 | 259 | 1632 | ⌊1643/32⌋·32 = 1632 | 30.247 | 30.319 | 33.105 |

- **Hits.** Each turn reuses everything the previous turn computed, rounded
  down to whole blocks. The last response token is never fed back to the
  model, hence the −1.
- **Arrivals.** Each turn arrives the moment the previous one finishes,
  because the demo config sets the think time to zero (`mu = sigma = 0`).

With 150 blocks, the same session gets **0 hits on every turn**, and turn 1
was preempted once (`num_admissions = 2`). Each next turn waits about 5 s in
the queue (for example, turn 2 arrives at 18.083 and gets its first token at
23.247). While it waits, the other running requests allocate blocks, and LRU
evicts the previous turn's freed blocks. This is the failure mode UniCache is
designed to avoid.

**The same moment in the step log** (10000 blocks, `--step-log`):

```
step 1452 t=17.31671 dt=0.010    prefill=0 decode=11 tokens=11  running=10 finished=[..._turn_1]
step 1453 t=17.33196 dt=0.015246 prefill=1 decode=10 tokens=82  running=11 cached_admitted=288
```

- **Step 1452.** Turn 1 finishes. Turn 2 arrives at that instant
  (17.31671) and joins the next step.
- **Step 1453.** Turn 2 is admitted with 288 cached tokens. vLLM schedules
  360 − 288 = 72 new prompt tokens plus 10 decode tokens = 82.
- **Step time.** It is the prefill formula, 3.9e-5 · 1^0.997 · 360^1.014
  = 0.015246 s. A mixed prefill and decode step counts as a prefill step
  (doc 03 §4.4).

### 5.4 Seeing vLLM's own code run

To watch the real scheduler and block pool at work, set breakpoints in:

- `Scheduler.schedule` (`vllm/v1/core/sched/scheduler.py`);
- `KVCacheManager.get_computed_blocks` (`vllm/v1/core/kv_cache_manager.py`);
- `BlockPool.get_new_blocks` (`vllm/v1/core/block_pool.py`).

Then run `python -m v1sim.run ...` under the debugger. Everything runs in
one process, so breakpoints work.

## 6. Differences from the v0 simulator

These are recorded so they are not mistaken for bugs (doc 03 §5):

- **Block size.** It is 32, not 8, so hits are counted in coarser units.
  Absolute hit rates are not directly comparable with v0's block-8 runs.
- **Batching.** v1 may batch a new prefill with ongoing decodes; v0 does not
  when chunked prefill is off. Step composition, and therefore virtual times,
  can differ.
- **Fully cached prompts.** v1 always recomputes a prompt's last token.
- **Budget cap.** The engine's maximum request length is capped by the cache
  budget.
- **Token IDs.** The stored token IDs are sent directly; v0 re-tokenised the
  text.

## 7. Troubleshooting

| symptom | fix |
|---|---|
| `RuntimeError: set VLLM_ENABLE_V1_MULTIPROCESSING=0` | export it (§2) |
| `ValueError: id_..._turn_k needs N tokens but the engine holds at most M` | raise `--num-blocks` to at least ⌈N/block_size⌉ + 1 |
| `FileExistsError` | `--run-dir` / `--out` must be a new directory |
| `block_size must be a positive multiple of 32` | by design (doc 03 D10) |
| very verbose output | `export VLLM_LOGGING_LEVEL=WARNING` |
