from __future__ import annotations

import math

from .gestures import Vec2


class OneEuroFilter2D:
    """Adaptive low-pass filter for hand-driven pointer coordinates.

    Slow movement receives strong smoothing to suppress landmark jitter.
    Faster movement raises the cutoff frequency automatically to keep latency
    low while drawing.
    """

    def __init__(
        self,
        min_cutoff: float = 1.0,
        speed_coefficient: float = 0.015,
        derivative_cutoff: float = 0.8,
    ) -> None:
        if min_cutoff <= 0 or derivative_cutoff <= 0 or speed_coefficient < 0:
            raise ValueError("filter cutoffs must be positive")
        self.min_cutoff = min_cutoff
        self.speed_coefficient = speed_coefficient
        self.derivative_cutoff = derivative_cutoff
        self._last_timestamp: float | None = None
        self._last_raw: Vec2 | None = None
        self._filtered: Vec2 | None = None
        self._derivative: Vec2 = (0.0, 0.0)

    def reset(self) -> None:
        self._last_timestamp = None
        self._last_raw = None
        self._filtered = None
        self._derivative = (0.0, 0.0)

    @staticmethod
    def _alpha(cutoff: float, delta_seconds: float) -> float:
        tau = 1.0 / (2.0 * math.pi * cutoff)
        return 1.0 / (1.0 + tau / delta_seconds)

    def filter(self, point: Vec2, timestamp: float) -> Vec2:
        if (
            self._filtered is None
            or self._last_raw is None
            or self._last_timestamp is None
        ):
            self._filtered = point
            self._last_raw = point
            self._last_timestamp = timestamp
            self._derivative = (0.0, 0.0)
            return point

        delta = timestamp - self._last_timestamp
        if delta <= 0:
            return self._filtered

        derivative_alpha = self._alpha(self.derivative_cutoff, delta)
        raw_derivative = (
            (point[0] - self._last_raw[0]) / delta,
            (point[1] - self._last_raw[1]) / delta,
        )
        self._derivative = (
            derivative_alpha * raw_derivative[0]
            + (1.0 - derivative_alpha) * self._derivative[0],
            derivative_alpha * raw_derivative[1]
            + (1.0 - derivative_alpha) * self._derivative[1],
        )

        speed = math.hypot(self._derivative[0], self._derivative[1])
        cutoff = self.min_cutoff + self.speed_coefficient * speed
        alpha = self._alpha(cutoff, delta)
        self._filtered = (
            alpha * point[0] + (1.0 - alpha) * self._filtered[0],
            alpha * point[1] + (1.0 - alpha) * self._filtered[1],
        )
        self._last_raw = point
        self._last_timestamp = timestamp
        return self._filtered
