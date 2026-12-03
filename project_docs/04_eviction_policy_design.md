# 04: Pluggable eviction in the v1 `BlockPool`

> **Deferred.** Do not start until the simulator (M2, doc 03) is done. This
> doc is background; its design will be revisited then.

v1 has **no eviction-policy object**. LRU emerges from the order of blocks
in a free list. This doc explains that mechanism, lists every point where a
policy has to hook in, and proposes an interface for LRU (parity), LFU and
UniCache.

## 1. Data structures

- **`KVCacheBlock`** (`vllm/v1/core/kv_cache_utils.py:159`, `@dataclass(slots=True)`). Fields:
  - `block_id`, `ref_cnt`, `pool` (a weakref);
  - `block_hash` (`BlockHashWithGroupId`), `block_hash_num_tokens`;
  - `prev_free_block`, `next_free_block`, `is_null`.
  - Because of `slots=True`, attributes cannot be added at runtime. Keep per-block policy state in a **side table keyed by `block_id`**, or add a field deliberately.
- **`FreeKVCacheBlockQueue`** (`kv_cache_utils.py:248`) is an intrusive doubly linked list with fake head and tail sentinels (:287). It includes the blocks that are free but still cached.
  - Operations, all O(1) per block: `popleft` :304, `popleft_n` :345, `remove` :397, `append` :425, `prepend_n` :452, `append_n` :473.
  - It also keeps a `_cached_head` marker (:291) for where the appended, cached segment begins. `insert_before_cached` :503, `reset_cached_head` :523 and `iter_blocks_after` :547 use it.
- **`BlockPool`** (`vllm/v1/core/block_pool.py:107`):
  - `blocks` :147, `free_block_queue` :153;
  - the hash → block map `cached_block_hash_to_block` :156 (`BlockHashToBlockMap` :38);
  - `null_block`, block 0, which is never freed (:164-165).
- It is constructed by the coordinator (`vllm/v1/core/kv_cache_coordinator.py:110-117`). That constructor is where a policy object would be passed in.

## 2. How LRU emerges today

1. **On free:** `free_blocks` (`block_pool.py:812`) decrements `ref_cnt` (:838). When it reaches 0:
   - **unhashed** blocks, or any block when `evict_first` is set, are **prepended** and reused first (:840-843, :849);
   - **hashed** (cached) blocks are **appended** to the tail (:846, :851).
2. **On allocation:** `get_new_blocks` (`block_pool.py:681`) takes `free_block_queue.popleft_n(num_blocks)` (:696). For any popped block that still has a hash it calls `_maybe_evict_cached_block` (:711-713), which removes its hashes from the map (:765-786). **That is the eviction.**
3. **On a hit:** `touch` (`block_pool.py:788`) removes a free block from the queue (:802-803) and increments `ref_cnt` (:804). When the request finishes, the block goes back to the tail, so it becomes most recently used.
4. **Within one request:** `SingleTypeKVCacheManager.free` frees `reversed(...)` (`vllm/v1/core/single_type_kv_cache_manager.py:740`). A request's tail blocks therefore sit ahead of its prefix blocks in the queue and are evicted first.

   This is already the positional idea of paper Implication 5, applied within each request.

**Consequence:** the head of the queue is the next victim. A different policy has to change *which free block is popped*. It must not change *how many* blocks count as free.

## 3. Every seam a policy must handle (`block_pool.py` unless noted)

| Event | Method | Notes |
|---|---|---|
| block becomes cached | `cache_full_blocks` :203 (and `_insert_block_hash` :641) | **The only method that receives the `Request`.** Record task type, session and offset here. `block_hash_num_tokens` is the block's end offset. |
| partial-block cache entry | `cache_partial_block` :459 | rare; keep the policy consistent |
| hit (prefix reuse) | `touch` :788 | also called by `vllm/v1/hisparse/coordinator.py:299` |
| release | `free_blocks` :812 | ordered, with tail first; `evict_first` is used by `vllm/distributed/kv_transfer/kv_connector/v1/umbp/scheduler.py:110` |
| victim selection | `get_new_blocks` :681 | replace `popleft_n` (:696) when a non-LRU policy is active |
| eviction bookkeeping | `_maybe_evict_cached_block` :765 | the existing metrics hook (`on_block_evicted`) lives here |
| explicit eviction | `evict_blocks` :855 | called by KV connectors |
| reset | `reset_prefix_cache` :875 | must clear the policy state too |
| special releases | `unpin_blocks` :730, `deprioritize_blocks` :751 | callers: hisparse (`vllm/v1/hisparse/coordinator.py:448`) and `single_type_kv_cache_manager.py:2656` |
| hash moved between blocks | `move_block_hashes` :663 | carry the policy state over |

**Invariants to keep:**

- `get_num_free_blocks()` (:918) is `free_block_queue.num_free_blocks`. Admission (`allocate_slots`) depends on it.
- `get_num_uncached_free_blocks` (:927) walks from the head and assumes uncached blocks come first.
- Never hand out a block with `ref_cnt > 0`, and never hand out the null block.
- `ref_cnt == 0` holds exactly when the block is in the free queue (see the assert at :706/:714).
- Subclasses exist: `SharedEventQueueBlockPool` (`vllm/v1/hisparse/block_pool.py:8`) and connector pools. Default behaviour must stay unchanged for them.

**A pattern to copy:** `KVCacheMetricsCollector` (`vllm/v1/core/kv_cache_metrics.py:46`) is already an optional object called at exactly these points: `on_block_allocated` :62, `on_block_accessed` :66, `on_block_evicted` :71. It is wired at `vllm/v1/core/block_pool.py:703-708` and :805-806.

## 4. Proposed design (to confirm in M4)

New package `vllm/v1/core/eviction/` with an `EvictionPolicy` base class:

```
on_cache(block, request, num_tokens)   # from cache_full_blocks
on_hit(block)                          # from touch
on_free(block)                         # from free_blocks, when ref_cnt reaches 0 and the block is hashed
select_victims(n) -> list[block]       # from get_new_blocks
on_evict(block)                        # from _maybe_evict_cached_block
reset()                                # from reset_prefix_cache
```

**Strategy:**

1. **Keep `FreeKVCacheBlockQueue` as the store of all free blocks**, so counting and admission stay unchanged.
   - Uncached free blocks are still taken from the head first, which is free capacity and loses nothing.
   - Only when the head block is **cached** does the policy choose which cached free block to evict. It then calls `free_block_queue.remove(victim)`, which is O(1).
2. **`LRUPolicy`** must reproduce today's behaviour exactly (`select_victims` = `popleft_n`). Add a parity test that compares hit ratios on the same trace against the unmodified code path. When no policy is configured, **the old code path runs**.
3. **`LFUPolicy`**:
   - keeps a frequency per `block_id`, incremented in `on_cache` and `on_hit`;
   - the victim is the cached free block with the minimum (frequency, last access);
   - use a lazy-deletion heap or O(1) frequency buckets.
   - Decide with the user whether frequency survives eviction (no, by default) and whether it decays. The paper describes plain LFU (§6.1) and notes that long sessions inflate counts (§2.3).
   - v0 LFU counts an access only on prefill (`UniCache/vllm/core/block_manager.py:377`); in v1 `touch` is only called for prefix hits at admission, which should be the same thing (`UNVERIFIED`: check every caller of `touch`).
4. **`UniCachePolicy`**, following paper §5 and Algorithms 1 and 2, with the v0 reference in doc 02:
   - queues `evict_first`, `agentic`, `chat` and `single`, assigned in `on_cache` from `request.sampling_params.extra_args["task_type"]` (set by the simulator's request builder, doc 03 §4.8) (`vllm/sampling_params.py:420`; `Request.__init__` reads `extra_args` at `vllm/v1/request.py:126`) and from whether the block is prefill or decode (offset compared with `request.num_prompt_tokens`; field name `UNVERIFIED`);
   - multi-turn score `1 - CDF_lognormal(t_now - t_last)` and single-turn score `1 - offset/max_offset`;
   - global score `G_q = α_q · s_q`, with the α update as in Alg. 2;
   - hits per queue counted in `on_hit`.
   - **Clock:** the policy needs `t_now`. In simulation this must be the virtual clock (doc 03 §4.4), so the policy reads a clock provider, not `time.time()`. The simulator runs in one process, so the clock can be handed to the policy directly.
   - `session_id` is available as `Request.session_id` (`request.py:212`) if session-level bookkeeping is needed.

## 5. Selecting the policy

- **Start:** an environment variable, e.g. `VLLM_FYP_EVICTION_POLICY=lru|lfu|unicache`, read once where `BlockPool` is built (`kv_cache_coordinator.py:110`).
  - vLLM warns about unknown `VLLM_*` env vars (`setup-vllm-cpu.md` §8), so either use a non-`VLLM_` prefix or register the variable in `vllm/envs.py`.
  - Because `AsyncLLM` runs the core in a child process, the variable must be set before the engine starts.
- **Later, optional:** a proper `CacheConfig` field and CLI flag, using the repo skill `add-cli-arg`.

## 6. Tests

- Unit tests next to the existing `BlockPool` tests (look under `tests/v1/core/`; exact file `UNVERIFIED`). Cover: LRU parity; LFU picking the lowest-frequency victim; invariants (free count, `ref_cnt`, null block) after random allocate, free and touch sequences.
- End to end: the `v1sim` simulator on the same trace and budget with each policy, comparing hit ratios (doc 03 §4.9).
