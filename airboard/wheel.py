from __future__ import annotations

from dataclasses import dataclass
import math

from .config import CONFIG, AppConfig
from .gestures import Vec2


@dataclass(frozen=True)
class WheelUpdate:
    target_index: int | None
    changed: bool = False
    confirmed: bool = False
    confirmed_index: int | None = None


class RadialWheel:
    """Fixed radial menu driven by displacement from an anchored palm centre."""

    def __init__(self, slot_count: int, config: AppConfig = CONFIG) -> None:
        if slot_count < 1:
            raise ValueError("slot_count must be positive")
        self.slot_count = slot_count
        self.config = config
        self.active = False
        self.anchor: Vec2 | None = None
        self.scale = 0.0
        self.opened_at: float | None = None
        self.target_index: int | None = None

    def open(self, anchor: Vec2, scale: float, timestamp: float) -> None:
        if scale <= 1e-6:
            raise ValueError("wheel scale must be positive")
        self.active = True
        self.anchor = anchor
        self.scale = scale
        self.opened_at = timestamp
        self.target_index = None

    def close(self) -> None:
        self.active = False
        self.anchor = None
        self.scale = 0.0
        self.opened_at = None
        self.target_index = None

    def is_timed_out(self, timestamp: float) -> bool:
        return (
            self.active
            and self.opened_at is not None
            and timestamp - self.opened_at >= self.config.wheel_timeout_seconds
        )

    def update(self, palm_center: Vec2, timestamp: float) -> WheelUpdate:
        if not self.active or self.anchor is None:
            return WheelUpdate(self.target_index)
        if self.is_timed_out(timestamp):
            return WheelUpdate(self.target_index)

        dx = palm_center[0] - self.anchor[0]
        dy = palm_center[1] - self.anchor[1]
        radius = math.hypot(dx, dy)
        previous = self.target_index

        if radius < self.config.wheel_dead_zone_scale * self.scale:
            current: int | None = None
        else:
            current = self.sector_for_vector(dx, dy)
        self.target_index = current

        confirmed = (
            current is not None
            and radius >= self.config.wheel_confirm_scale * self.scale
        )
        return WheelUpdate(
            target_index=current,
            changed=current != previous,
            confirmed=confirmed,
            confirmed_index=current if confirmed else None,
        )

    def sector_for_vector(self, dx: float, dy: float) -> int:
        """Map a screen-space displacement vector to a clockwise slot index."""
        angle = math.degrees(math.atan2(dy, dx))
        step = 360.0 / self.slot_count
        # Slot zero is directly above the anchor. Screen y grows downward.
        offset = (angle - (-90.0) + step / 2.0) % 360.0
        return int(offset // step) % self.slot_count
