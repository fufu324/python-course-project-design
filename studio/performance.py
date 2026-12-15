from __future__ import annotations

import json
import math
import os
import tempfile
from collections import deque
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class LiveStats:
    fps: float
    average_ms: float
    p95_ms: float
    frame_count: int
    slow_frames: int


class PerformanceTracker:
    """Collect frame timing and recognition coverage for the M0 report."""

    def __init__(
        self,
        *,
        target_fps: float = 15.0,
        sample_window_seconds: float = 2.0,
        slow_interval_factor: float = 1.5,
    ) -> None:
        if target_fps <= 0:
            raise ValueError("target_fps must be positive")
        self.target_fps = float(target_fps)
        self.sample_window_seconds = float(sample_window_seconds)
        self._slow_interval_s = slow_interval_factor / self.target_fps

        self._first_timestamp: float | None = None
        self._last_timestamp: float | None = None
        self._frame_count = 0
        self._slow_frames = 0
        self._process_total_s = 0.0
        self._process_max_s = 0.0
        self._process_samples: list[float] = []
        self._recent_times: deque[float] = deque()
        self._recent_process: deque[float] = deque(maxlen=120)
        self._fps_buckets: list[int] = []

        self._face_present_frames = 0
        self._subject_present_frames = 0
        self._previous_face_present: bool | None = None
        self._previous_subject_present: bool | None = None
        self._face_loss_events = 0
        self._subject_loss_events = 0
        self._background_mode_frames = {"original": 0, "replace": 0, "blur": 0}
        self._glasses_enabled_frames = 0

    def record_frame(
        self,
        timestamp: float,
        processing_seconds: float,
        *,
        face_present: bool,
        subject_present: bool,
        background_mode: str,
        glasses_enabled: bool,
    ) -> None:
        processing_seconds = max(0.0, float(processing_seconds))
        if background_mode not in self._background_mode_frames:
            raise ValueError(f"Unknown background mode: {background_mode}")

        if self._first_timestamp is None:
            self._first_timestamp = timestamp
        elif self._last_timestamp is not None:
            interval = timestamp - self._last_timestamp
            if interval > self._slow_interval_s:
                self._slow_frames += 1

        self._last_timestamp = timestamp
        self._frame_count += 1
        self._process_total_s += processing_seconds
        self._process_max_s = max(self._process_max_s, processing_seconds)
        self._process_samples.append(processing_seconds)
        self._recent_process.append(processing_seconds)

        while self._recent_times and self._recent_times[0] < timestamp - self.sample_window_seconds:
            self._recent_times.popleft()
        self._recent_times.append(timestamp)

        bucket_index = int(max(0.0, timestamp - self._first_timestamp))
        while len(self._fps_buckets) <= bucket_index:
            self._fps_buckets.append(0)
        self._fps_buckets[bucket_index] += 1

        if face_present:
            self._face_present_frames += 1
        if subject_present:
            self._subject_present_frames += 1
        if self._previous_face_present is True and not face_present:
            self._face_loss_events += 1
        if self._previous_subject_present is True and not subject_present:
            self._subject_loss_events += 1
        self._previous_face_present = face_present
        self._previous_subject_present = subject_present

        self._background_mode_frames[background_mode] += 1
        if glasses_enabled:
            self._glasses_enabled_frames += 1

    def live_snapshot(self) -> LiveStats:
        if len(self._recent_times) >= 2:
            elapsed = self._recent_times[-1] - self._recent_times[0]
            fps = (len(self._recent_times) - 1) / elapsed if elapsed > 0 else 0.0
        else:
            fps = 0.0

        if self._recent_process:
            average_ms = 1000.0 * sum(self._recent_process) / len(self._recent_process)
            p95_ms = 1000.0 * _percentile(list(self._recent_process), 0.95)
        else:
            average_ms = 0.0
            p95_ms = 0.0

        return LiveStats(
            fps=fps,
            average_ms=average_ms,
            p95_ms=p95_ms,
            frame_count=self._frame_count,
            slow_frames=self._slow_frames,
        )

    def build_report(
        self,
        *,
        status: str,
        started_at: datetime,
        ended_at: datetime,
        error: str | None = None,
        canvas: tuple[int, int] = (1280, 720),
        preview: tuple[int, int] = (800, 450),
        model_init_seconds: float | None = None,
        camera_info: dict[str, Any] | None = None,
        camera_read_failures: int = 0,
        skipped_preview_updates: int = 0,
    ) -> dict[str, Any]:
        if self._first_timestamp is not None and self._last_timestamp is not None:
            timed_span = max(0.0, self._last_timestamp - self._first_timestamp)
            average_fps = (self._frame_count - 1) / timed_span if self._frame_count > 1 and timed_span > 0 else 0.0
        else:
            average_fps = 0.0

        bucket_fps = [float(count) for count in self._fps_buckets]
        complete_buckets = bucket_fps[:-1] if len(bucket_fps) > 1 else bucket_fps
        min_fps = min(complete_buckets) if complete_buckets else 0.0
        max_fps = max(complete_buckets) if complete_buckets else 0.0

        if self._process_samples:
            process_avg_ms = 1000.0 * sum(self._process_samples) / len(self._process_samples)
            process_p50_ms = 1000.0 * _percentile(self._process_samples, 0.50)
            process_p95_ms = 1000.0 * _percentile(self._process_samples, 0.95)
            process_max_ms = 1000.0 * self._process_max_s
        else:
            process_avg_ms = process_p50_ms = process_p95_ms = process_max_ms = 0.0

        frames = self._frame_count
        report = {
            "schema_version": 1,
            "status": status,
            "started_at": started_at.isoformat(timespec="seconds"),
            "ended_at": ended_at.isoformat(timespec="seconds"),
            "duration_seconds": round((ended_at - started_at).total_seconds(), 3),
            "error": error,
            "canvas": {"width": canvas[0], "height": canvas[1]},
            "preview": {"width": preview[0], "height": preview[1]},
            "target_fps": self.target_fps,
            "model_init_seconds": None if model_init_seconds is None else round(model_init_seconds, 3),
            "camera": camera_info or {},
            "frame_count": frames,
            "average_fps": round(average_fps, 2),
            "last_window_fps": round(self.live_snapshot().fps, 2),
            "min_fps_per_second": round(min_fps, 2),
            "max_fps_per_second": round(max_fps, 2),
            "fps_per_second": bucket_fps,
            "slow_frames": self._slow_frames,
            "slow_frame_ratio": round(self._slow_frames / frames, 4) if frames else 0.0,
            "processing_ms": {
                "average": round(process_avg_ms, 2),
                "p50": round(process_p50_ms, 2),
                "p95": round(process_p95_ms, 2),
                "max": round(process_max_ms, 2),
            },
            "face_present_frames": self._face_present_frames,
            "face_detection_ratio": round(self._face_present_frames / frames, 4) if frames else 0.0,
            "face_loss_events": self._face_loss_events,
            "subject_present_frames": self._subject_present_frames,
            "subject_detection_ratio": round(self._subject_present_frames / frames, 4) if frames else 0.0,
            "subject_loss_events": self._subject_loss_events,
            "background_mode_frames": dict(self._background_mode_frames),
            "glasses_enabled_frames": self._glasses_enabled_frames,
            "camera_read_failures": camera_read_failures,
            "skipped_preview_updates": skipped_preview_updates,
        }
        return report


def _percentile(values: list[float], quantile: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    index = math.ceil(quantile * len(ordered)) - 1
    index = max(0, min(len(ordered) - 1, index))
    return ordered[index]


def write_json_atomic(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            prefix=f".{path.name}.",
            suffix=".tmp",
            dir=path.parent,
            delete=False,
        ) as temp_file:
            json.dump(payload, temp_file, ensure_ascii=False, indent=2)
            temp_file.write("\n")
            temp_path = Path(temp_file.name)
        os.replace(temp_path, path)
    finally:
        if temp_path is not None and temp_path.exists():
            temp_path.unlink(missing_ok=True)
