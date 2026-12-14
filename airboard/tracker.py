from __future__ import annotations

from dataclasses import dataclass
import queue
import shutil
import threading
import time
from pathlib import Path
import urllib.request

import cv2
import mediapipe as mp
import numpy as np

from .config import CONFIG, MODEL_PATH, MODEL_URL, AppConfig
from .gestures import GestureAnalyzer, GestureObservation, extract_features
from .runtime import ensure_ascii_runtime_dir, prepare_runtime_environment


@dataclass(frozen=True)
class CameraPacket:
    timestamp: float
    frame_rgb: np.ndarray | None
    observation: GestureObservation | None
    fps: float
    error: str = ""


def ensure_model(model_path: Path = MODEL_PATH) -> Path:
    if model_path.exists() and model_path.stat().st_size > 0:
        return model_path
    model_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        urllib.request.urlretrieve(MODEL_URL, model_path)
    except OSError as error:
        raise RuntimeError(
            "手部模型不存在且下载失败，请检查 models/hand_landmarker.task。"
        ) from error
    return model_path


def safe_model_path(model_path: Path, runtime_dir: Path | None = None) -> Path:
    """Keep the native MediaPipe model path and working directory ASCII-only."""
    if str(model_path).isascii():
        return model_path
    safe_dir = runtime_dir if runtime_dir is not None else ensure_ascii_runtime_dir()
    safe = safe_dir / model_path.name
    try:
        needs_copy = (
            not safe.exists() or safe.stat().st_size != model_path.stat().st_size
        )
        if needs_copy:
            shutil.copyfile(model_path, safe)
    except OSError as error:
        raise RuntimeError("无法准备 MediaPipe 模型缓存文件。") from error
    return safe


class CameraWorker(threading.Thread):
    """Capture and infer in a background thread, publishing compact packets."""

    def __init__(
        self,
        camera_index: int,
        packets: queue.Queue[CameraPacket],
        stop_event: threading.Event,
        model_path: Path = MODEL_PATH,
        config: AppConfig = CONFIG,
    ) -> None:
        super().__init__(name="airboard-camera", daemon=True)
        self.camera_index = camera_index
        self.packets = packets
        self.stop_event = stop_event
        self.model_path = model_path
        self.config = config

    def _publish(self, packet: CameraPacket) -> None:
        while True:
            try:
                self.packets.put_nowait(packet)
                return
            except queue.Full:
                try:
                    self.packets.get_nowait()
                except queue.Empty:
                    pass

    def _open_camera(self):
        if hasattr(cv2, "CAP_DSHOW"):
            capture = cv2.VideoCapture(self.camera_index, cv2.CAP_DSHOW)
            if capture.isOpened():
                return capture
            capture.release()
        capture = cv2.VideoCapture(self.camera_index)
        return capture

    def run(self) -> None:
        capture = None
        detector = None
        try:
            prepare_runtime_environment()
            capture = self._open_camera()
            if not capture.isOpened():
                capture.release()
                raise RuntimeError(
                    "无法打开摄像头，请检查摄像头是否被其他程序占用，或尝试更换设备编号。"
                )
            capture.set(cv2.CAP_PROP_FRAME_WIDTH, 960)
            capture.set(cv2.CAP_PROP_FRAME_HEIGHT, 540)
            capture.set(cv2.CAP_PROP_FPS, 30)

            model = safe_model_path(ensure_model(self.model_path))
            vision = mp.tasks.vision
            options = vision.HandLandmarkerOptions(
                base_options=mp.tasks.BaseOptions(model_asset_path=str(model)),
                running_mode=vision.RunningMode.VIDEO,
                num_hands=1,
                min_hand_detection_confidence=0.5,
                min_hand_presence_confidence=0.5,
                min_tracking_confidence=0.5,
            )
            detector = vision.HandLandmarker.create_from_options(options)
            analyzer = GestureAnalyzer(self.config)
            connections = vision.HandLandmarksConnections.HAND_CONNECTIONS

            started_at = time.monotonic()
            last_timestamp_ms = -1
            previous_frame_at: float | None = None
            fps = 0.0

            while not self.stop_event.is_set():
                ok, frame = capture.read()
                if not ok or frame is None:
                    raise RuntimeError("读取摄像头画面失败，请检查摄像头连接。")

                frame = cv2.flip(frame, 1)
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                rgb = np.ascontiguousarray(rgb)
                timestamp = time.monotonic()
                timestamp_ms = max(
                    last_timestamp_ms + 1,
                    int((timestamp - started_at) * 1000),
                )
                last_timestamp_ms = timestamp_ms
                mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
                result = detector.detect_for_video(mp_image, timestamp_ms)

                height, width = frame.shape[:2]
                aspect = width / float(height)
                observation: GestureObservation | None = None
                annotated = frame.copy()

                if result.hand_landmarks:
                    landmarks = result.hand_landmarks[0]
                    features = extract_features(landmarks, aspect)
                    observation = analyzer.update(features)
                    points = [
                        (int(lm.x * width), int(lm.y * height)) for lm in landmarks
                    ]
                    for connection in connections:
                        cv2.line(
                            annotated,
                            points[connection.start],
                            points[connection.end],
                            (120, 203, 196),
                            2,
                            cv2.LINE_AA,
                        )
                    for index, point in enumerate(points):
                        radius = 5 if index in (4, 8) else 3
                        color = (242, 181, 70) if index == 8 else (241, 245, 243)
                        cv2.circle(annotated, point, radius, color, -1, cv2.LINE_AA)
                    if observation is not None:
                        nx, ny = observation.normalized_palm_center()
                        cv2.circle(
                            annotated,
                            (int(nx * width), int(ny * height)),
                            9,
                            (15, 118, 110),
                            2,
                            cv2.LINE_AA,
                        )
                else:
                    analyzer.reset()

                if previous_frame_at is not None:
                    delta = max(1e-6, timestamp - previous_frame_at)
                    instant = 1.0 / delta
                    fps = instant if fps <= 0 else fps * 0.88 + instant * 0.12
                previous_frame_at = timestamp
                annotated_rgb = cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB)
                self._publish(
                    CameraPacket(
                        timestamp=timestamp,
                        frame_rgb=np.ascontiguousarray(annotated_rgb),
                        observation=observation,
                        fps=fps,
                    )
                )
        except Exception as error:  # The UI needs a readable failure, never a dead thread.
            self._publish(
                CameraPacket(
                    timestamp=time.monotonic(),
                    frame_rgb=None,
                    observation=None,
                    fps=0.0,
                    error=str(error) or error.__class__.__name__,
                )
            )
        finally:
            if detector is not None:
                try:
                    detector.close()
                except Exception:
                    pass
            if capture is not None:
                try:
                    capture.release()
                except Exception:
                    pass
