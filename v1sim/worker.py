"""Model-free worker: replays trace tokens and advances the virtual clock.

This is v1's counterpart of v0's `OutputSimulator.simulate_outputs`
(`UniCache/vllm/simulator/output_simulator.py:219-270`). It holds no model,
no tensors and no KV memory. `SimExecutor` dispatches `collective_rpc` calls
to it by method name.
"""

from dataclasses import dataclass

import torch

from v1sim.clock import VirtualClock
from v1sim.timing import TimingModel
from vllm.config import VllmConfig
from vllm.v1.core.sched.output import SchedulerOutput
from vllm.v1.core.single_type_kv_cache_manager import FullAttentionManager
from vllm.v1.kv_cache_interface import AttentionSpec, KVCacheConfig
from vllm.v1.outputs import EMPTY_MODEL_RUNNER_OUTPUT, ModelRunnerOutput
from vllm.v1.worker.worker_base import CompilationTimes

RESPONSE_KEY = "sim_response_ids"
# v1 suffixes request ids with random characters
# (vllm/v1/engine/input_processor.py:392); records use the caller's id.
REQUEST_ID_KEY = "sim_request_id"
LAYER_NAME = "model.layers.0.self_attn.attn"
# Any value works: the cache budget comes from `num_gpu_blocks_override`
# (vllm/v1/core/kv_cache_planning.py:1392-1407).
_AVAILABLE_MEMORY = 1 << 40


@dataclass
class ReqState:
    external_id: str
    response_ids: list[int]
    prompt_len: int
    emitted: int = 0
    cached_at_admission: int = 0
    first_token_time: float | None = None
    num_admissions: int = 0


@dataclass
class ReqRecord:
    """What the worker knows about a request after it finished."""

    prompt_len: int
    cached_at_admission: int
    first_token_time: float | None
    num_admissions: int


@dataclass
class StepStats:
    num_steps: int = 0
    num_prefill_steps: int = 0
    num_empty_steps: int = 0
    busy_time: float = 0.0


@dataclass
class LastStep:
    """What the most recent `execute_model` call did."""

    dt: float = 0.0
    num_prefill_reqs: int = 0
    num_decode_reqs: int = 0
    num_scheduled_tokens: int = 0
    num_cached_tokens_admitted: int = 0


class SimWorker:
    """Replays `sim_response_ids` from each request's `SamplingParams`."""

    def __init__(self, vllm_config: VllmConfig) -> None:
        self.vllm_config = vllm_config
        self.block_size = vllm_config.cache_config.block_size
        sim_cfg = dict(vllm_config.additional_config or {}).get("v1sim", {})
        self.timing = TimingModel(**sim_cfg.get("timing", {}))
        self.clock = VirtualClock()
        self.num_blocks: int | None = None
        self.state: dict[str, ReqState] = {}
        self.records: dict[str, ReqRecord] = {}
        self.stats = StepStats()
        self.last_step = LastStep()

    # Start-up calls made by EngineCore._initialize_kv_caches
    # (vllm/v1/engine/core.py:297-411) and EngineCore.__init__ (:474).

    def get_kv_cache_layer_configs(self):
        spec = AttentionSpec(
            block_size=self.block_size,
            num_kv_heads=1,
            head_size=64,
            dtype=torch.bfloat16,
        )
        return {LAYER_NAME: FullAttentionManager.layer_config(spec)}

    def get_supported_kv_cache_layouts(self) -> list[str]:
        # An empty list is rejected (vllm/v1/attention/backends/utils.py:337).
        # The layout only shapes KV tensors, which do not exist here; this is
        # the first entry of the default preference (utils.py:230-234).
        return ["LBNHC"]

    def set_kv_cache_layout(self, layout_name: str, interleave_size: int) -> None:
        pass

    def determine_available_memory(self) -> int:
        return _AVAILABLE_MEMORY

    def initialize_from_config(self, kv_cache_configs: list[KVCacheConfig]) -> None:
        # One config per worker (vllm/v1/executor/abstract.py:132-134).
        (kv_cache_config,) = kv_cache_configs
        self.num_blocks = kv_cache_config.num_blocks

    def compile_or_warm_up_model(self) -> CompilationTimes:
        # The executor reads one of these per worker
        # (vllm/v1/executor/abstract.py:136-151).
        return CompilationTimes(language_model=0.0, encoder=0.0)

    def get_supported_tasks(self) -> tuple[str, ...]:
        return ("generate",)

    def check_health(self) -> None:
        pass

    def shutdown(self) -> None:
        pass

    def take_draft_token_ids(self) -> None:
        return None

    def reset_mm_cache(self) -> None:
        # Called once by LLMEngine.__init__ (vllm/v1/engine/llm_engine.py:158).
        pass

    # Per-step execution.

    def execute_model(self, scheduler_output: SchedulerOutput) -> ModelRunnerOutput:
        for req_id in scheduler_output.finished_req_ids:
            self._finish(req_id)

        # (req_id, num_computed_tokens before this step)
        scheduled: list[tuple[str, int]] = []
        for new in scheduler_output.scheduled_new_reqs:
            self._admit(new)
            scheduled.append((new.req_id, new.num_computed_tokens))
        cached = scheduler_output.scheduled_cached_reqs
        scheduled.extend(zip(cached.req_ids, cached.num_computed_tokens))

        num_scheduled = scheduler_output.num_scheduled_tokens
        if not scheduled or scheduler_output.total_num_scheduled_tokens == 0:
            self.stats.num_empty_steps += 1
            self.last_step = LastStep()
            return EMPTY_MODEL_RUNNER_OUTPUT

        req_ids: list[str] = []
        sampled: list[list[int]] = []
        prefills: list[tuple[int, int]] = []
        has_decode = False
        emitted_now: list[ReqState] = []
        for req_id, computed in scheduled:
            st = self.state[req_id]
            n = num_scheduled[req_id]
            known = st.prompt_len + st.emitted
            end = computed + n
            if end > known:
                raise RuntimeError(
                    f"{req_id}: scheduled past the known tokens "
                    f"({computed}+{n} > {known})"
                )
            if n > 1 or computed < st.prompt_len or computed < known - 1:
                # A recompute after preemption covers prompt + emitted.
                prefills.append((known, n))
            else:
                has_decode = True
            req_ids.append(req_id)
            if end == known:
                if st.emitted >= len(st.response_ids):
                    raise RuntimeError(f"{req_id}: response overrun")
                sampled.append([st.response_ids[st.emitted]])
                st.emitted += 1
                emitted_now.append(st)
            else:
                sampled.append([])

        dt = self.timing.step_time(prefills, has_decode)
        self.clock.advance(dt)
        now = self.clock.now()
        for st in emitted_now:
            if st.first_token_time is None:
                st.first_token_time = now

        self.stats.num_steps += 1
        self.stats.num_prefill_steps += bool(prefills)
        self.stats.busy_time += dt
        self.last_step = LastStep(
            dt=dt,
            num_prefill_reqs=len(prefills),
            num_decode_reqs=len(scheduled) - len(prefills),
            num_scheduled_tokens=scheduler_output.total_num_scheduled_tokens,
            num_cached_tokens_admitted=sum(
                n.num_computed_tokens for n in scheduler_output.scheduled_new_reqs
            ),
        )
        return ModelRunnerOutput(req_ids=req_ids, sampled_token_ids=sampled)

    def _admit(self, new) -> None:
        assert new.prompt_token_ids is not None
        prompt_len = len(new.prompt_token_ids)
        st = self.state.get(new.req_id)
        if st is None:
            params = new.sampling_params
            if params is None or not params.extra_args:
                raise ValueError(f"{new.req_id}: missing {RESPONSE_KEY}")
            st = ReqState(
                external_id=params.extra_args.get(REQUEST_ID_KEY, new.req_id),
                response_ids=list(params.extra_args[RESPONSE_KEY]),
                prompt_len=prompt_len,
                cached_at_admission=new.num_computed_tokens,
            )
            self.state[new.req_id] = st
        # A resumed request is re-sent in full with its generated tokens
        # (vllm/v1/core/sched/scheduler.py:1639-1646).
        resumed_emitted = len(new.prefill_token_ids) - prompt_len
        if resumed_emitted != st.emitted:
            raise RuntimeError(
                f"{new.req_id}: resumed with {resumed_emitted} generated tokens, "
                f"worker emitted {st.emitted}"
            )
        st.num_admissions += 1

    def _finish(self, req_id: str) -> None:
        st = self.state.pop(req_id, None)
        if st is None:
            return
        self.records[st.external_id] = ReqRecord(
            prompt_len=st.prompt_len,
            cached_at_admission=st.cached_at_admission,
            first_token_time=st.first_token_time,
            num_admissions=st.num_admissions,
        )

    def take_record(self, external_id: str) -> ReqRecord:
        """Returns the record of a request that finished in the last step.

        The scheduler reports a finished id to the worker only in the next
        step's `finished_req_ids`; this lets the driver read it at once.
        """
        if external_id not in self.records:
            for req_id, st in list(self.state.items()):
                if st.external_id == external_id:
                    self._finish(req_id)
        return self.records.pop(external_id)
