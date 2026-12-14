from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
import math

from .config import CONFIG, AppConfig
from .gestures import GestureObservation, Vec2
from .wheel import RadialWheel


class GestureMode(str, Enum):
    WAITING = "waiting"
    DRAWING = "drawing"
    PALM_HOLD = "palm_hold"
    WHEEL_OPEN = "wheel_open"
    WAIT_RESET = "wait_reset"


class EventType(str, Enum):
    STROKE_START = "stroke_start"
    STROKE_MOVE = "stroke_move"
    STROKE_END = "stroke_end"
    WHEEL_OPEN = "wheel_open"
    WHEEL_TARGET = "wheel_target"
    TOOL_SELECTED = "tool_selected"
    WHEEL_CANCEL = "wheel_cancel"


@dataclass(frozen=True)
class GestureEvent:
    kind: EventType
    point: Vec2 | None = None
    tool_index: int | None = None
    reason: str = ""


class GestureController:
    """Arbitrate drawing, palm hold, radial wheel and reset for one hand."""

    def __init__(self, wheel: RadialWheel, config: AppConfig = CONFIG) -> None:
        self.wheel = wheel
        self.config = config
        self.mode = GestureMode.WAITING
        self.palm_progress = 0.0
        self._hold_started_at: float | None = None
        self._last_seen_at: float | None = None
        self._smoothed_point: Vec2 | None = None

    @property
    def wheel_target(self) -> int | None:
        return self.wheel.target_index

    def _logical_point(self, obs: GestureObservation, world: Vec2) -> Vec2:
        nx = world[0] / obs.aspect
        ny = world[1]
        return (
            max(0.0, min(1.0, nx)) * self.config.logical_width,
            max(0.0, min(1.0, ny)) * self.config.logical_height,
        )

    def _begin_drawing(self, obs: GestureObservation, timestamp: float, events: list[GestureEvent]) -> None:
        self.mode = GestureMode.DRAWING
        self.palm_progress = 0.0
        point = self._logical_point(obs, obs.index_tip)
        self._smoothed_point = point
        events.append(GestureEvent(EventType.STROKE_START, point=point))

    def _end_drawing(self, events: list[GestureEvent]) -> None:
        self._smoothed_point = None
        events.append(GestureEvent(EventType.STROKE_END))

    def _start_palm_hold(self, timestamp: float) -> None:
        self.mode = GestureMode.PALM_HOLD
        self._hold_started_at = timestamp
        self.palm_progress = 0.0

    def _clear_hold(self) -> None:
        self._hold_started_at = None
        self.palm_progress = 0.0

    def _cancel_wheel(self, reason: str, events: list[GestureEvent]) -> None:
        self.wheel.close()
        self._last_seen_at = None
        self.mode = GestureMode.WAIT_RESET
        events.append(GestureEvent(EventType.WHEEL_CANCEL, reason=reason))

    def reset(self) -> list[GestureEvent]:
        events: list[GestureEvent] = []
        if self.mode == GestureMode.DRAWING:
            self._end_drawing(events)
        if self.wheel.active:
            self.wheel.close()
        self.mode = GestureMode.WAITING
        self._clear_hold()
        self._last_seen_at = None
        return events

    def update(
        self, observation: GestureObservation | None, timestamp: float
    ) -> list[GestureEvent]:
        events: list[GestureEvent] = []

        if self.mode == GestureMode.WAITING:
            if observation is not None:
                if observation.is_pinching:
                    self._begin_drawing(observation, timestamp, events)
                elif observation.is_open_palm:
                    self._start_palm_hold(timestamp)
            return events

        if self.mode == GestureMode.DRAWING:
            if observation is None:
                self._end_drawing(events)
                self.mode = GestureMode.WAITING
                return events
            if observation.is_pinching:
                target = self._logical_point(observation, observation.index_tip)
                if self._smoothed_point is None:
                    self._smoothed_point = target
                else:
                    alpha = self.config.pen_smoothing_alpha
                    previous = self._smoothed_point
                    self._smoothed_point = (
                        previous[0] + alpha * (target[0] - previous[0]),
                        previous[1] + alpha * (target[1] - previous[1]),
                    )
                events.append(GestureEvent(EventType.STROKE_MOVE, point=self._smoothed_point))
            else:
                self._end_drawing(events)
                if observation.is_open_palm:
                    self._start_palm_hold(timestamp)
                else:
                    self.mode = GestureMode.WAITING
            return events

        if self.mode == GestureMode.PALM_HOLD:
            if observation is None:
                self._clear_hold()
                self.mode = GestureMode.WAITING
                return events
            if observation.is_pinching:
                self._clear_hold()
                self._begin_drawing(observation, timestamp, events)
                return events
            if not observation.is_open_palm:
                self._clear_hold()
                self.mode = GestureMode.WAITING
                return events
            if self._hold_started_at is None:
                self._hold_started_at = timestamp
            elapsed = max(0.0, timestamp - self._hold_started_at)
            self.palm_progress = min(1.0, elapsed / self.config.palm_hold_seconds)
            if self.palm_progress >= 1.0:
                self.wheel.open(observation.palm_center, observation.hand_scale, timestamp)
                self._last_seen_at = timestamp
                self.mode = GestureMode.WHEEL_OPEN
                events.append(GestureEvent(EventType.WHEEL_OPEN))
            return events

        if self.mode == GestureMode.WHEEL_OPEN:
            if self.wheel.is_timed_out(timestamp):
                self._cancel_wheel("timeout", events)
                return events
            if observation is None:
                if (
                    self._last_seen_at is None
                    or timestamp - self._last_seen_at > self.config.wheel_lost_grace_seconds
                ):
                    self._cancel_wheel("tracking_lost", events)
                return events
            if not observation.is_open_palm:
                self._cancel_wheel("posture_lost", events)
                return events

            self._last_seen_at = timestamp
            result = self.wheel.update(observation.palm_center, timestamp)
            if result.changed:
                events.append(
                    GestureEvent(EventType.WHEEL_TARGET, tool_index=result.target_index)
                )
            if result.confirmed and result.confirmed_index is not None:
                selected = result.confirmed_index
                self.wheel.close()
                self._last_seen_at = None
                self.mode = GestureMode.WAIT_RESET
                events.append(GestureEvent(EventType.TOOL_SELECTED, tool_index=selected))
            return events

        if self.mode == GestureMode.WAIT_RESET:
            if observation is None or (
                not observation.is_open_palm and not observation.is_pinching
            ):
                self.mode = GestureMode.WAITING
            return events

        return events
