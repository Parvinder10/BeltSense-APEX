from __future__ import annotations

import time


class MonotonicClock:
    """Monotonic nanosecond clock with elapsed-time and jitter utilities."""

    def __init__(self) -> None:
        self._last_ns: int | None = None

    @staticmethod
    def now_ns() -> int:
        return time.monotonic_ns()

    def step_dt_s(self, timestamp_ns: int) -> float:
        """Compute elapsed seconds since previous frame, clamped safely."""
        if self._last_ns is None:
            self._last_ns = timestamp_ns
            return 0.0
        dt_ns = timestamp_ns - self._last_ns
        self._last_ns = timestamp_ns
        if dt_ns <= 0:
            return 0.0
        return dt_ns * 1e-9

    def reset(self) -> None:
        self._last_ns = None
