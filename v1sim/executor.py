"""`SimExecutor`: an in-process executor with no device and no model."""

from collections.abc import Callable
from concurrent.futures import Future
from typing import Any

from v1sim.worker import SimWorker
from vllm.v1.core.sched.output import SchedulerOutput
from vllm.v1.executor.abstract import Executor
from vllm.v1.outputs import ModelRunnerOutput


class SimExecutor(Executor):
    """Forwards every call to one in-process `SimWorker`.

    Mirrors `UniProcExecutor` (vllm/v1/executor/uniproc_executor.py:51-118)
    without device setup, distributed init or model loading. It does not call
    `update_block_size_for_backend` (uniproc_executor.py:75), so no attention
    backend can change the block size.
    """

    def _init_executor(self) -> None:
        self.worker = SimWorker(self.vllm_config)

    def collective_rpc(  # type: ignore[override]
        self,
        method: str | Callable,
        timeout: float | None = None,
        args: tuple = (),
        kwargs: dict | None = None,
        non_block: bool = False,
        single_value: bool = False,
    ) -> Any:
        kwargs = kwargs or {}
        if not non_block:
            result = self._call(method, args, kwargs)
            return result if single_value else [result]
        future: Future[Any] = Future()
        try:
            result = self._call(method, args, kwargs)
            future.set_result(result if single_value else [result])
        except Exception as e:
            future.set_exception(e)
        return future

    def _call(self, method: str | Callable, args: tuple, kwargs: dict) -> Any:
        if isinstance(method, str):
            return getattr(self.worker, method)(*args, **kwargs)
        return method(self.worker, *args, **kwargs)

    def execute_model(  # type: ignore[override]
        self, scheduler_output: SchedulerOutput, non_block: bool = False
    ) -> ModelRunnerOutput | Future[ModelRunnerOutput]:
        return self.collective_rpc(
            "execute_model",
            args=(scheduler_output,),
            non_block=non_block,
            single_value=True,
        )

    def check_health(self) -> None:
        pass
