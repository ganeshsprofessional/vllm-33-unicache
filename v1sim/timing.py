"""Step-time model of the simulated GPU (paper §3; v0 defaults)."""

from dataclasses import asdict, dataclass
from typing import Literal

PrefillLen = Literal["full", "scheduled"]


@dataclass(frozen=True)
class TimingModel:
    """Duration of one engine step.

    A step with any prefill costs `a * BS**b * L**c`, where `BS` is the
    number of prefilling requests and `L` the largest prompt length (`full`,
    as v0 does) or the largest number of scheduled tokens (`scheduled`).
    A decode-only step costs `tpot`. Defaults are v0's
    (`UniCache/run_simulation.py:67-81`).
    """

    a: float = 3.9e-05
    b: float = 0.997
    c: float = 1.014
    tpot: float = 0.01
    prefill_len: PrefillLen = "full"

    def __post_init__(self) -> None:
        if self.prefill_len not in ("full", "scheduled"):
            raise ValueError(f"unknown prefill_len {self.prefill_len!r}")
        if self.a < 0 or self.tpot < 0:
            raise ValueError("timing coefficients must be non-negative")

    def step_time(self, prefills: list[tuple[int, int]], has_decode: bool) -> float:
        """Returns the duration of a step.

        Args:
            prefills: `(prompt_len, num_scheduled_tokens)` per prefilling
                request.
            has_decode: Whether any request decodes in this step.

        """
        if prefills:
            idx = 0 if self.prefill_len == "full" else 1
            length = max(p[idx] for p in prefills)
            return self.a * len(prefills) ** self.b * length**self.c
        return self.tpot if has_decode else 0.0

    def to_dict(self) -> dict:
        return asdict(self)
