from __future__ import annotations

import time
from dataclasses import asdict, dataclass
from typing import Any

import cv2
import numpy as np


@dataclass(frozen=True)
class CameraInfo:
    requested_index: int
    backend_id: int
    backend_name: str
    requested_width: int
    requested_height: int
    width: int
    height: int
    reported_fps: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class CameraError(RuntimeError):
    pass


class CameraReader:
    """Open the first usable camera backend and provide simple read/close access."""

    def __init__(self, index: int = 0, width: int = 1280, height: int = 720, fps: float = 30.0) -> None:
        self._capture: cv2.VideoCapture | None = None
        self._prefetched_frame: np.ndarray | None = None
        self.info: CameraInfo | None = None
        candidates = self._candidate_backends()
        errors: list[str] = []

        for backend_id, backend_name in candidates:
            capture = cv2.VideoCapture(index, backend_id)
            if not capture.isOpened():
                capture.release()
                errors.append(f"{backend_name}: unable to open")
                continue
            try:
                self._configure(capture, width, height, fps)
                frame = self._read_first_frame(capture)
            except CameraError as exc:
                errors.append(f"{backend_name}: {exc}")
                capture.release()
                continue

            self._capture = capture
            self._prefetched_frame = frame
            self.info = CameraInfo(
                requested_index=index,
                backend_id=int(backend_id),
                backend_name=backend_name,
                requested_width=width,
                requested_height=height,
                width=int(round(capture.get(cv2.CAP_PROP_FRAME_WIDTH))),
                height=int(round(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))),
                reported_fps=round(float(capture.get(cv2.CAP_PROP_FPS) or 0.0), 2),
            )
            return

        detail = "; ".join(errors) if errors else "no backend available"
        raise CameraError(
            "无法打开摄像头 0。请关闭正在占用摄像头的程序后重试。"
            f"详细信息：{detail}"
        )

    @staticmethod
    def _candidate_backends() -> list[tuple[int, str]]:
        candidates: list[tuple[int, str]] = []
        if hasattr(cv2, "CAP_DSHOW"):
            candidates.append((int(cv2.CAP_DSHOW), "DirectShow"))
        if hasattr(cv2, "CAP_MSMF"):
            candidates.append((int(cv2.CAP_MSMF), "MediaFoundation"))
        candidates.append((int(cv2.CAP_ANY), "Auto"))
        unique: list[tuple[int, str]] = []
        seen: set[int] = set()
        for backend_id, name in candidates:
            if backend_id not in seen:
                seen.add(backend_id)
                unique.append((backend_id, name))
        return unique

    @staticmethod
    def _configure(capture: cv2.VideoCapture, width: int, height: int, fps: float) -> None:
        capture.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        if hasattr(cv2, "VideoWriter_fourcc"):
            capture.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        capture.set(cv2.CAP_PROP_FRAME_WIDTH, float(width))
        capture.set(cv2.CAP_PROP_FRAME_HEIGHT, float(height))
        capture.set(cv2.CAP_PROP_FPS, float(fps))

    @staticmethod
    def _read_first_frame(capture: cv2.VideoCapture) -> np.ndarray:
        for _ in range(12):
            ok, frame = capture.read()
            if ok and frame is not None and frame.size:
                return frame
            time.sleep(0.04)
        raise CameraError("打开摄像头后未返回画面")

    def read(self) -> tuple[bool, np.ndarray | None]:
        if self._capture is None:
            return False, None
        if self._prefetched_frame is not None:
            frame = self._prefetched_frame
            self._prefetched_frame = None
            return True, frame
        ok, frame = self._capture.read()
        return bool(ok), frame

    def close(self) -> None:
        if self._capture is not None:
            self._capture.release()
            self._capture = None
        self._prefetched_frame = None
