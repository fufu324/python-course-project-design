from __future__ import annotations

import threading
from typing import Any

import numpy as np


class PreviewMailbox:
    """Keep only the newest rendered frame so the UI never builds a backlog."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._frame: np.ndarray | None = None
        self._meta: dict[str, Any] = {}
        self._generation = 0
        self._consumed_generation = 0
        self._skipped_updates = 0

    def publish(self, frame: np.ndarray, meta: dict[str, Any]) -> None:
        with self._lock:
            if self._generation > self._consumed_generation:
                self._skipped_updates += 1
            self._frame = frame
            self._meta = dict(meta)
            self._generation += 1

    def take(self) -> tuple[np.ndarray, dict[str, Any]] | None:
        with self._lock:
            if self._frame is None or self._generation == self._consumed_generation:
                return None
            frame = self._frame
            meta = dict(self._meta)
            self._consumed_generation = self._generation
            return frame, meta

    @property
    def skipped_updates(self) -> int:
        with self._lock:
            return self._skipped_updates
