from __future__ import annotations

import math
import threading
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks.python import vision as mp_vision
from mediapipe.tasks.python.core.base_options import BaseOptions


@dataclass(frozen=True)
class VisionResult:
    landmarks: np.ndarray | None
    selfie_mask: np.ndarray | None
    hand_landmarks: tuple[np.ndarray, ...] = ()
    face_transform: np.ndarray | None = None
    subject_anchor: tuple[float, float] | None = None
    faces: tuple[DetectedFace, ...] = ()


@dataclass(frozen=True)
class DetectedFace:
    landmarks: np.ndarray
    face_transform: np.ndarray | None = None
    anchor: tuple[float, float] | None = None


PRIMARY_FACE_DEPTH_MIN_TOLERANCE_CM = 8.0
PRIMARY_FACE_DEPTH_RELATIVE_TOLERANCE = 0.10
PRIMARY_FACE_SCALE_TOLERANCE = 0.08
DUPLICATE_FACE_MIN_OVERLAP = 0.55
DUPLICATE_FACE_MIN_SCALE_RATIO = 0.72


def _valid_face_points(landmarks: np.ndarray) -> np.ndarray | None:
    points = np.asarray(landmarks, dtype=np.float64)
    if points.ndim != 2 or points.shape[0] == 0 or points.shape[1] < 2:
        return None
    points = points[:, :2]
    if not np.all(np.isfinite(points)):
        return None
    return points


def face_anchor_pixels(
    landmarks: np.ndarray,
    frame_width: int,
    frame_height: int,
) -> tuple[float, float] | None:
    """Return a pixel anchor near the center of the detected face mesh."""
    if frame_width <= 0 or frame_height <= 0:
        return None
    points = _valid_face_points(landmarks)
    if points is None:
        return None
    center = points.mean(axis=0)
    return float(center[0] * frame_width), float(center[1] * frame_height)


def _face_bounds_pixels(
    landmarks: np.ndarray,
    frame_width: int,
    frame_height: int,
) -> tuple[float, float, float, float] | None:
    points = _valid_face_points(landmarks)
    if points is None:
        return None
    xs = points[:, 0] * float(frame_width)
    ys = points[:, 1] * float(frame_height)
    left = float(xs.min())
    right = float(xs.max())
    top = float(ys.min())
    bottom = float(ys.max())
    if right <= left or bottom <= top:
        return None
    return left, top, right, bottom


def _face_boxes_are_duplicate(
    first: tuple[float, float, float, float],
    second: tuple[float, float, float, float],
) -> bool:
    first_width = first[2] - first[0]
    first_height = first[3] - first[1]
    second_width = second[2] - second[0]
    second_height = second[3] - second[1]
    intersection_width = max(
        0.0, min(first[2], second[2]) - max(first[0], second[0])
    )
    intersection_height = max(
        0.0, min(first[3], second[3]) - max(first[1], second[1])
    )
    intersection = intersection_width * intersection_height
    if intersection <= 0.0:
        return False
    first_area = first_width * first_height
    second_area = second_width * second_height
    union = first_area + second_area - intersection
    if union <= 0.0 or intersection / union < DUPLICATE_FACE_MIN_OVERLAP:
        return False
    width_ratio = min(first_width, second_width) / max(first_width, second_width)
    height_ratio = min(first_height, second_height) / max(first_height, second_height)
    return min(width_ratio, height_ratio) >= DUPLICATE_FACE_MIN_SCALE_RATIO


def deduplicate_face_indices(
    face_landmarks: Sequence[np.ndarray],
    frame_width: int,
    frame_height: int,
) -> list[int]:
    """Drop duplicate detections of one face while keeping distinct people."""
    if frame_width <= 0 or frame_height <= 0:
        return []
    candidates: list[tuple[int, tuple[float, float, float, float]]] = []
    for index, landmarks in enumerate(face_landmarks):
        bounds = _face_bounds_pixels(landmarks, frame_width, frame_height)
        if bounds is not None:
            candidates.append((index, bounds))

    ordered = sorted(
        candidates,
        key=lambda item: (
            -((item[1][2] - item[1][0]) * (item[1][3] - item[1][1])),
            item[0],
        ),
    )
    kept: list[tuple[int, tuple[float, float, float, float]]] = []
    for index, bounds in ordered:
        if any(
            _face_boxes_are_duplicate(bounds, existing_bounds)
            for _existing_index, existing_bounds in kept
        ):
            continue
        kept.append((index, bounds))
    return sorted(index for index, _bounds in kept)


def _face_depth_cm(face_transform: np.ndarray | None) -> float | None:
    if face_transform is None:
        return None
    matrix = np.asarray(face_transform, dtype=np.float64)
    if matrix.ndim != 2 or matrix.shape[0] < 3 or matrix.shape[1] < 4:
        return None
    translation_z = float(matrix[2, 3])
    if not math.isfinite(translation_z) or abs(translation_z) < 1e-6:
        return None
    return abs(translation_z)


def select_primary_face(
    face_landmarks: Sequence[np.ndarray],
    face_transforms: Sequence[np.ndarray | None] | None,
    frame_width: int,
    frame_height: int,
) -> int | None:
    """Pick the closest face, using horizontal centering only as a tie-breaker."""
    if frame_width <= 0 or frame_height <= 0:
        return None
    transforms = face_transforms or ()
    frame_center_x = frame_width * 0.5
    candidates: list[tuple[int, float, float | None, float]] = []
    for index, landmarks in enumerate(face_landmarks):
        points = _valid_face_points(landmarks)
        if points is None:
            continue
        center_x = float(points[:, 0].mean() * frame_width)
        span_x = float((points[:, 0].max() - points[:, 0].min()) * frame_width)
        span_y = float((points[:, 1].max() - points[:, 1].min()) * frame_height)
        transform = transforms[index] if index < len(transforms) else None
        depth_cm = _face_depth_cm(transform)
        scale_px = math.hypot(max(span_x, 0.0), max(span_y, 0.0))
        candidates.append((index, abs(center_x - frame_center_x), depth_cm, scale_px))

    if not candidates:
        return None

    with_depth = [candidate for candidate in candidates if candidate[2] is not None]
    if with_depth:
        nearest_depth = min(float(candidate[2]) for candidate in with_depth)
        tolerance = max(
            PRIMARY_FACE_DEPTH_MIN_TOLERANCE_CM,
            nearest_depth * PRIMARY_FACE_DEPTH_RELATIVE_TOLERANCE,
        )
        nearby = [
            candidate
            for candidate in with_depth
            if float(candidate[2]) <= nearest_depth + tolerance
        ]
        return min(nearby, key=lambda candidate: (candidate[1], float(candidate[2]), candidate[0]))[0]

    largest_scale = max(candidate[3] for candidate in candidates)
    if largest_scale <= 0.0:
        return min(candidates, key=lambda candidate: (candidate[1], candidate[0]))[0]
    similar_scale = [
        candidate
        for candidate in candidates
        if candidate[3] >= largest_scale * (1.0 - PRIMARY_FACE_SCALE_TOLERANCE)
    ]
    return min(similar_scale, key=lambda candidate: (candidate[1], -candidate[3], candidate[0]))[0]


class AsyncHandTracker:
    """Run hand landmarks in the background while face and body models run."""

    def __init__(self, landmarker: mp_vision.HandLandmarker, *, input_width: int = 480) -> None:
        self._landmarker = landmarker
        self._input_width = max(160, int(input_width))
        self._condition = threading.Condition()
        self._pending_frame: np.ndarray | None = None
        self._latest_landmarks: tuple[np.ndarray, ...] = ()
        self._stop_requested = False
        self._timestamp_ms = 0
        self._thread: threading.Thread | None = None

    def start(self) -> None:
        if self._thread is not None:
            return
        self._thread = threading.Thread(target=self._run, name="m0-hand-tracker", daemon=True)
        self._thread.start()

    def submit(self, frame_rgb: np.ndarray) -> None:
        with self._condition:
            self._pending_frame = frame_rgb
            self._condition.notify()

    def latest(self) -> tuple[np.ndarray, ...]:
        with self._condition:
            return self._latest_landmarks

    def stop(self, *, timeout: float = 0.12) -> None:
        with self._condition:
            self._stop_requested = True
            self._pending_frame = None
            self._condition.notify_all()
        if self._thread is not None:
            self._thread.join(timeout=timeout)

    def _run(self) -> None:
        try:
            while True:
                with self._condition:
                    while self._pending_frame is None and not self._stop_requested:
                        self._condition.wait()
                    if self._stop_requested:
                        return
                    frame_rgb = self._pending_frame
                    self._pending_frame = None

                if frame_rgb is None:
                    continue
                height, width = frame_rgb.shape[:2]
                if width > self._input_width:
                    hand_width = self._input_width
                    hand_height = max(1, int(round(height * hand_width / width)))
                    frame_rgb = np.ascontiguousarray(
                        cv2.resize(frame_rgb, (hand_width, hand_height), interpolation=cv2.INTER_AREA)
                    )
                hand_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame_rgb)
                self._timestamp_ms += 33
                result = self._landmarker.detect_for_video(hand_image, self._timestamp_ms)
                landmarks = tuple(
                    np.array([(point.x, point.y, point.z) for point in hand], dtype=np.float32)
                    for hand in result.hand_landmarks
                )
                with self._condition:
                    self._latest_landmarks = landmarks
        except Exception:
            with self._condition:
                self._latest_landmarks = ()
            # Hand protection is best-effort; keep the face/background pipeline alive.
            return
        finally:
            try:
                self._landmarker.close()
            except Exception:
                pass


class VisionProcessor:
    """Run MediaPipe face, selfie, and hand models for the live preview."""

    def __init__(
        self,
        face_model_path: str | Path,
        segmenter_model_path: str | Path,
        hand_model_path: str | Path | None = None,
    ) -> None:
        self.face_model_path = Path(face_model_path).resolve()
        self.segmenter_model_path = Path(segmenter_model_path).resolve()
        self.hand_model_path = Path(hand_model_path).resolve() if hand_model_path is not None else None
        self._face_landmarker: mp_vision.FaceLandmarker | None = None
        self._segmenter: mp_vision.ImageSegmenter | None = None
        self._hand_landmarker: mp_vision.HandLandmarker | None = None
        self._hand_tracker: AsyncHandTracker | None = None

    def __enter__(self) -> "VisionProcessor":
        self.load()
        return self

    def __exit__(self, exc_type, exc_value, traceback) -> None:
        self.close()

    def load(self) -> None:
        if not self.face_model_path.is_file():
            raise FileNotFoundError(f"Face Landmarker model not found: {self.face_model_path}")
        if not self.segmenter_model_path.is_file():
            raise FileNotFoundError(f"Selfie segmenter model not found: {self.segmenter_model_path}")
        if self.hand_model_path is not None and not self.hand_model_path.is_file():
            raise FileNotFoundError(f"Hand landmarker model not found: {self.hand_model_path}")

        # MediaPipe's native Windows file API can reject a valid Unicode path.
        # Passing bytes also works when the project lives in a Chinese directory.
        face_options = mp_vision.FaceLandmarkerOptions(
            base_options=BaseOptions(model_asset_buffer=self.face_model_path.read_bytes()),
            running_mode=mp_vision.RunningMode.IMAGE,
            num_faces=4,
            min_face_detection_confidence=0.5,
            min_face_presence_confidence=0.5,
            min_tracking_confidence=0.5,
            output_facial_transformation_matrixes=True,
        )
        segmenter_options = mp_vision.ImageSegmenterOptions(
            base_options=BaseOptions(model_asset_buffer=self.segmenter_model_path.read_bytes()),
            running_mode=mp_vision.RunningMode.IMAGE,
            output_confidence_masks=True,
            output_category_mask=False,
        )
        hand_options = None
        if self.hand_model_path is not None:
            hand_options = mp_vision.HandLandmarkerOptions(
                base_options=BaseOptions(model_asset_buffer=self.hand_model_path.read_bytes()),
                running_mode=mp_vision.RunningMode.VIDEO,
                num_hands=2,
                min_hand_detection_confidence=0.35,
                min_hand_presence_confidence=0.35,
                min_tracking_confidence=0.35,
            )

        self._face_landmarker = mp_vision.FaceLandmarker.create_from_options(face_options)
        try:
            self._segmenter = mp_vision.ImageSegmenter.create_from_options(segmenter_options)
            if hand_options is not None:
                self._hand_landmarker = mp_vision.HandLandmarker.create_from_options(hand_options)
                self._hand_tracker = AsyncHandTracker(self._hand_landmarker)
                self._hand_tracker.start()
        except Exception:
            if self._hand_tracker is not None:
                self._hand_tracker.stop()
            for model in (self._hand_landmarker, self._segmenter, self._face_landmarker):
                if model is not None:
                    try:
                        model.close()
                    except Exception:
                        pass
            self._hand_tracker = None
            self._hand_landmarker = None
            self._segmenter = None
            self._face_landmarker = None
            raise

    def close(self) -> None:
        if self._hand_tracker is not None:
            self._hand_tracker.stop()
            self._hand_tracker = None
        self._hand_landmarker = None
        if self._segmenter is not None:
            self._segmenter.close()
            self._segmenter = None
        if self._face_landmarker is not None:
            self._face_landmarker.close()
            self._face_landmarker = None

    def process(self, frame_bgr: np.ndarray) -> VisionResult:
        if self._face_landmarker is None or self._segmenter is None:
            raise RuntimeError("VisionProcessor has not been loaded")
        if frame_bgr.ndim != 3 or frame_bgr.shape[2] != 3:
            raise ValueError("Expected an H x W x 3 BGR frame")

        rgb = np.ascontiguousarray(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB))
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        if self._hand_tracker is not None:
            self._hand_tracker.submit(rgb)

        face_result = self._face_landmarker.detect(mp_image)
        height, width = frame_bgr.shape[:2]
        raw_landmarks = [
            np.array([(point.x, point.y, point.z) for point in face], dtype=np.float32)
            for face in face_result.face_landmarks
        ]
        raw_transforms = [
            np.array(matrix, dtype=np.float32, copy=True)
            for matrix in face_result.facial_transformation_matrixes
        ]
        face_indices = deduplicate_face_indices(raw_landmarks, width, height)
        detected_landmarks = [raw_landmarks[index] for index in face_indices]
        detected_transforms: list[np.ndarray | None] = [
            raw_transforms[index] if index < len(raw_transforms) else None
            for index in face_indices
        ]
        primary_index = select_primary_face(
            detected_landmarks, detected_transforms, width, height
        )
        landmarks: np.ndarray | None = None
        face_transform: np.ndarray | None = None
        subject_anchor: tuple[float, float] | None = None
        detected_faces: list[DetectedFace] = []
        if primary_index is not None:
            order = [primary_index] + [
                index for index in range(len(detected_landmarks)) if index != primary_index
            ]
            for index in order:
                face_landmarks = detected_landmarks[index]
                transform = (
                    detected_transforms[index] if index < len(detected_transforms) else None
                )
                anchor = face_anchor_pixels(face_landmarks, width, height)
                if anchor is None:
                    continue
                detected_faces.append(DetectedFace(face_landmarks, transform, anchor))
            primary_face = detected_faces[0]
            landmarks = primary_face.landmarks
            face_transform = primary_face.face_transform
            subject_anchor = primary_face.anchor

        segment_result = self._segmenter.segment(mp_image)
        selfie_mask: np.ndarray | None = None
        if segment_result.confidence_masks:
            mask_image = segment_result.confidence_masks[0]
            mask_view = mask_image.numpy_view()
            selfie_mask = np.array(mask_view, dtype=np.float32, copy=True)
            if selfie_mask.ndim == 3:
                selfie_mask = selfie_mask[:, :, 0]

        hand_landmarks = self._hand_tracker.latest() if self._hand_tracker is not None else ()

        return VisionResult(
            landmarks=landmarks,
            selfie_mask=selfie_mask,
            hand_landmarks=tuple(hand_landmarks),
            face_transform=face_transform,
            subject_anchor=subject_anchor,
            faces=tuple(detected_faces),
        )
