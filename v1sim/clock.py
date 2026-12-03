"""Virtual clock shared by the simulated worker and the driver."""


class VirtualClock:
    """A monotonic clock in simulated seconds, starting at 0."""

    def __init__(self, start: float = 0.0) -> None:
        self._now = float(start)

    def now(self) -> float:
        return self._now

    def advance(self, dt: float) -> None:
        """Moves the clock forward by `dt` seconds.

        Raises:
            ValueError: If `dt` is negative.

        """
        if dt < 0:
            raise ValueError(f"cannot advance the clock by {dt} < 0")
        self._now += dt

    def jump_to(self, t: float) -> None:
        """Moves the clock to time `t`, which must not be in the past.

        Raises:
            ValueError: If `t` is earlier than the current time.

        """
        if t < self._now:
            raise ValueError(f"cannot jump back from {self._now} to {t}")
        self._now = float(t)
