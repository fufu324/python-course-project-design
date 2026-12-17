from __future__ import annotations

import threading
from pathlib import Path
from typing import Any

from studio.gestures import GESTURE_LABELS
from studio.performance import write_json_atomic
from studio.settings import (
    AppSettings,
    active_accessory_ids,
    selected_accessory_ids,
)


class M2UsageTracker:
    """Thread-safe M2 usage counters attached to the live performance report."""

    def __init__(self, *, initial_photo_count: int = 0) -> None:
        self._lock = threading.Lock()
        self._initial_photo_count = max(0, int(initial_photo_count))
        self._photos_saved_session = 0
        self._last_photo: dict[str, Any] | None = None
        self._capture_failures = 0
        self._countdown_starts = 0
        self._countdown_seconds_used = {"0": 0, "3": 0, "5": 0}
        self._gesture_enabled = False
        self._gesture_triggers = {gesture: 0 for gesture in GESTURE_LABELS}
        self._current_settings: dict[str, Any] = {}
        self._backgrounds_used: set[str] = set()
        self._background_modes_used: set[str] = set()
        self._accessories_used: set[str] = set()

    def record_settings(self, settings: AppSettings) -> None:
        with self._lock:
            self._current_settings = {
                "background_mode": settings.background_mode,
                "background_id": settings.background_id,
                "glasses_enabled": settings.glasses_enabled,
                "accessory_id": settings.accessory_id,
                "accessory_ids": list(selected_accessory_ids(settings)),
                "active_accessory_ids": list(active_accessory_ids(settings)),
                "disabled_accessory_categories": list(
                    settings.disabled_accessory_categories
                ),
                "glasses_mode": settings.glasses_mode,
                "ui_scale": settings.ui_scale,
                "countdown_seconds": settings.countdown_seconds,
                "gesture_enabled": settings.gesture_enabled,
            }
            self._gesture_enabled = bool(settings.gesture_enabled)
            self._backgrounds_used.add(settings.background_id)
            self._background_modes_used.add(settings.background_mode)
            self._accessories_used.update(selected_accessory_ids(settings))

    def record_photo(self, path: Path, *, width: int, height: int) -> None:
        with self._lock:
            self._photos_saved_session += 1
            self._last_photo = {
                "name": Path(path).name,
                "width": int(width),
                "height": int(height),
            }

    def record_capture_failure(self) -> None:
        with self._lock:
            self._capture_failures += 1

    def record_countdown_started(self, seconds: int) -> None:
        with self._lock:
            self._countdown_starts += 1
            key = str(int(seconds))
            self._countdown_seconds_used[key] = (
                self._countdown_seconds_used.get(key, 0) + 1
            )

    def record_gesture(self, gesture: str) -> None:
        with self._lock:
            self._gesture_triggers[gesture] = (
                self._gesture_triggers.get(gesture, 0) + 1
            )

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            triggers = dict(self._gesture_triggers)
            return {
                "schema_version": 1,
                "photos_in_library": (
                    self._initial_photo_count + self._photos_saved_session
                ),
                "photos_saved_session": self._photos_saved_session,
                "last_photo": (
                    dict(self._last_photo) if self._last_photo is not None else None
                ),
                "capture_failures": self._capture_failures,
                "countdown_starts": self._countdown_starts,
                "countdown_seconds_used": dict(self._countdown_seconds_used),
                "gesture": {
                    "enabled": self._gesture_enabled,
                    "total_triggers": sum(triggers.values()),
                    "triggers": triggers,
                },
                "current_settings": dict(self._current_settings),
                "backgrounds_used": sorted(self._backgrounds_used),
                "background_modes_used": sorted(self._background_modes_used),
                "accessories_used": sorted(self._accessories_used),
            }


def write_m2_report(
    path: Path,
    report: dict[str, Any],
    usage: M2UsageTracker,
) -> None:
    payload = dict(report)
    payload["m2"] = usage.snapshot()
    write_json_atomic(Path(path), payload)
