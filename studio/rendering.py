from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from studio.image_io import read_image

# Eye corners stay stable while eyelids move during a blink.
LEFT_EYE_INDICES = (33, 133)
RIGHT_EYE_INDICES = (362, 263)
CANONICAL_EYE_DISTANCE_CM = 6.3
DEFAULT_DEPTH_TO_EYE_DISTANCE = 8.5
SCALE_TREND_WINDOW = 6
SCALE_TREND_MIN_RATE = 0.036
SCALE_FAST_TIME_CONSTANT = 0.055
SCALE_FAST_MAX_ALPHA = 0.85
SCALE_FAST_HOLD_SECONDS = 0.20
MASK_FALLBACK_MAX_ANALYSIS_WIDTH = 320
MASK_FALLBACK_HEAD_WIDTH_EYE_RATIO = 2.35
MASK_FALLBACK_TOP_OVERLAP = 0.20
HAT_YAW_OFFSET_RATIO = 1.65
HAT_YAW_OFFSET_LIMIT = 0.95
HAT_WIDTH_YAW_FLOOR = 0.88
HAT_CENTER_PITCH_FLOOR = 0.86
HAT_HEIGHT_PITCH_FLOOR = 0.90


def resize_cover(image: np.ndarray, width: int, height: int) -> np.ndarray:
    """Resize and center-crop an image to exactly cover the target rectangle."""
    if width <= 0 or height <= 0:
        raise ValueError("Target dimensions must be positive")
    source_height, source_width = image.shape[:2]
    if source_height <= 0 or source_width <= 0:
        raise ValueError("Image dimensions must be positive")

    if source_width == width and source_height == height:
        return np.ascontiguousarray(image)

    scale = max(width / source_width, height / source_height)
    new_width = max(width, int(math.ceil(source_width * scale)))
    new_height = max(height, int(math.ceil(source_height * scale)))
    interpolation = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR
    resized = cv2.resize(image, (new_width, new_height), interpolation=interpolation)
    left = max(0, (new_width - width) // 2)
    top = max(0, (new_height - height) // 2)
    return np.ascontiguousarray(resized[top : top + height, left : left + width])


HAND_PALM_INDICES = (0, 1, 5, 9, 13, 17)
HAND_FINGER_CHAINS = (
    (0, 1, 2, 3, 4),
    (5, 6, 7, 8),
    (9, 10, 11, 12),
    (13, 14, 15, 16),
    (17, 18, 19, 20),
)


def build_hand_protection_mask(
    hand_landmarks: tuple[np.ndarray, ...] | list[np.ndarray] | None,
    width: int,
    height: int,
    *,
    feather_sigma: float = 1.6,
) -> np.ndarray | None:
    """Build a soft foreground mask around detected fingers and palms."""
    if not hand_landmarks:
        return None
    canvas = np.zeros((height, width), dtype=np.uint8)
    scale = np.array([width, height], dtype=np.float32)
    drew_hand = False
    for hand in hand_landmarks:
        points = np.asarray(hand, dtype=np.float32)
        if points.ndim != 2 or points.shape[0] < 21 or points.shape[1] < 2:
            continue
        pixels = points[:21, :2] * scale
        if not np.all(np.isfinite(pixels)):
            continue
        span_x = float(pixels[:, 0].max() - pixels[:, 0].min())
        span_y = float(pixels[:, 1].max() - pixels[:, 1].min())
        radius = int(round(float(np.clip(max(span_x, span_y, 1.0) * 0.06, 7.0, 22.0))))
        thickness = radius * 2
        palm = np.round(pixels[list(HAND_PALM_INDICES)]).astype(np.int32)
        cv2.fillConvexPoly(canvas, cv2.convexHull(palm), 255, lineType=cv2.LINE_AA)
        for chain in HAND_FINGER_CHAINS:
            for start, end in zip(chain, chain[1:]):
                p1 = tuple(int(round(v)) for v in pixels[start])
                p2 = tuple(int(round(v)) for v in pixels[end])
                cv2.line(canvas, p1, p2, 255, thickness, cv2.LINE_AA)
        for point in pixels:
            cv2.circle(
                canvas,
                (int(round(float(point[0]))), int(round(float(point[1])))),
                radius,
                255,
                -1,
                cv2.LINE_AA,
            )
        drew_hand = True
    if not drew_hand:
        return None
    mask = canvas.astype(np.float32) / 255.0
    if feather_sigma > 0.0:
        mask = cv2.GaussianBlur(mask, (0, 0), float(feather_sigma))
    return mask


def isolate_subjects_mask(
    selfie_mask: np.ndarray | None,
    anchors: Sequence[tuple[float, float] | None] | None = None,
    *,
    threshold: float = 0.25,
) -> np.ndarray | None:
    """Keep foreground components anchored by one or more selected faces."""
    if selfie_mask is None:
        return None
    candidate = np.asarray(selfie_mask, dtype=np.float32)
    if candidate.ndim == 3:
        candidate = candidate[:, :, 0]
    if candidate.ndim != 2 or candidate.size == 0:
        return None
    clipped = np.clip(candidate, 0.0, 1.0)
    height, width = clipped.shape
    analysis_width = min(width, 320)
    if analysis_width < width:
        analysis_height = max(32, int(round(height * analysis_width / width)))
        analysis = cv2.resize(
            clipped, (analysis_width, analysis_height), interpolation=cv2.INTER_NEAREST
        )
    else:
        analysis = clipped
        analysis_height = height
    threshold_value = float(np.clip(threshold, 0.01, 0.99))
    binary = (analysis >= threshold_value).astype(np.uint8)
    if not binary.any():
        return clipped

    close_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    bridged = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, close_kernel)
    component_count, labels, stats, _ = cv2.connectedComponentsWithStats(
        bridged, connectivity=8
    )
    if component_count <= 2:
        return clipped

    min_area = max(8, int(analysis_width * analysis_height * 0.0005))
    components = [
        label
        for label in range(1, component_count)
        if int(stats[label, cv2.CC_STAT_AREA]) >= min_area
    ]
    if len(components) <= 1:
        return clipped

    anchor_points: list[tuple[int, int]] = []
    for anchor in anchors or ():
        if anchor is None:
            continue
        anchor_x, anchor_y = float(anchor[0]), float(anchor[1])
        if not math.isfinite(anchor_x) or not math.isfinite(anchor_y):
            continue
        if not (0.0 <= anchor_x < width and 0.0 <= anchor_y < height):
            continue
        anchor_points.append(
            (
                min(analysis_width - 1, int(anchor_x * analysis_width / width)),
                min(analysis_height - 1, int(anchor_y * analysis_height / height)),
            )
        )

    selected_labels: set[int] = set()
    for anchor_px, anchor_py in anchor_points:
        direct_label = int(labels[anchor_py, anchor_px])
        if direct_label in components:
            selected_labels.add(direct_label)
            continue

        def anchor_distance(label: int) -> float:
            x, y, w, h = (int(value) for value in stats[label, :4])
            dx = max(x - anchor_px, 0, anchor_px - (x + w - 1))
            dy = max(y - anchor_py, 0, anchor_py - (y + h - 1))
            return math.hypot(dx, dy)

        nearest_label = min(
            components,
            key=lambda label: (
                anchor_distance(label),
                -int(stats[label, cv2.CC_STAT_AREA]),
                label,
            ),
        )
        selected_labels.add(nearest_label)

    if not selected_labels:
        selected_labels.add(
            max(components, key=lambda label: int(stats[label, cv2.CC_STAT_AREA]))
        )

    selected = np.zeros_like(bridged, dtype=np.uint8)
    for selected_label in selected_labels:
        selected[labels == selected_label] = 1
    support_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    support = cv2.dilate(selected, support_kernel, iterations=1).astype(np.float32)
    support = cv2.resize(support, (width, height), interpolation=cv2.INTER_LINEAR)
    support = np.clip(support * 1.3, 0.0, 1.0)
    return clipped * support


def isolate_subject_mask(
    selfie_mask: np.ndarray | None,
    anchor_x: float | None = None,
    anchor_y: float | None = None,
    *,
    threshold: float = 0.25,
) -> np.ndarray | None:
    """Keep the foreground component belonging to one primary subject."""
    anchors: list[tuple[float, float] | None] = []
    if anchor_x is not None and anchor_y is not None:
        anchors.append((anchor_x, anchor_y))
    return isolate_subjects_mask(selfie_mask, anchors, threshold=threshold)


class BackgroundCompositor:
    """Apply a temporally smoothed selfie mask over a replacement background."""

    def __init__(
        self,
        replacement_bgr: np.ndarray,
        width: int,
        height: int,
        *,
        smoothing_alpha: float = 1.0,
        edge_feather_sigma: float = 1.2,
    ) -> None:
        self.width = int(width)
        self.height = int(height)
        self.smoothing_alpha = float(np.clip(smoothing_alpha, 0.0, 1.0))
        self.edge_feather_sigma = max(0.0, float(edge_feather_sigma))
        self._replacement_source = np.ascontiguousarray(replacement_bgr.copy())
        self._replacement = resize_cover(self._replacement_source, self.width, self.height)
        self._smoothed_mask: np.ndarray | None = None

    def reset(self) -> None:
        self._smoothed_mask = None

    def compose(
        self,
        frame_bgr: np.ndarray,
        confidence_mask: np.ndarray | None,
        mode: str,
        *,
        hand_mask: np.ndarray | None = None,
    ) -> np.ndarray:
        if mode not in {"replace", "blur"}:
            raise ValueError(f"Unsupported background mode: {mode}")
        if frame_bgr.shape[0] != self.height or frame_bgr.shape[1] != self.width:
            raise ValueError("Frame size does not match compositor size")

        mask: np.ndarray | None = None
        if confidence_mask is not None:
            candidate = np.asarray(confidence_mask, dtype=np.float32)
            if candidate.ndim == 3:
                candidate = candidate[:, :, 0]
            if candidate.ndim == 2 and candidate.size > 0:
                if candidate.shape != (self.height, self.width):
                    candidate = cv2.resize(
                        candidate,
                        (self.width, self.height),
                        interpolation=cv2.INTER_LINEAR,
                    )
                mask = np.clip(candidate, 0.0, 1.0)

        hand: np.ndarray | None = None
        if hand_mask is not None:
            candidate = np.asarray(hand_mask, dtype=np.float32)
            if candidate.ndim == 3:
                candidate = candidate[:, :, 0]
            if candidate.ndim == 2 and candidate.size > 0:
                if candidate.shape != (self.height, self.width):
                    candidate = cv2.resize(
                        candidate,
                        (self.width, self.height),
                        interpolation=cv2.INTER_LINEAR,
                    )
                hand = np.clip(candidate, 0.0, 1.0)

        if mask is None and hand is None:
            return self._no_subject_composite(frame_bgr, mode)

        smoothed: np.ndarray | None = None
        if mask is not None:
            if self.smoothing_alpha >= 0.999:
                smoothed = mask
                self._smoothed_mask = None
            else:
                if self._smoothed_mask is None:
                    self._smoothed_mask = mask.copy()
                else:
                    cv2.addWeighted(
                        self._smoothed_mask,
                        1.0 - self.smoothing_alpha,
                        mask,
                        self.smoothing_alpha,
                        0.0,
                        dst=self._smoothed_mask,
                    )
                smoothed = self._smoothed_mask

            if self.edge_feather_sigma > 0.0:
                smoothed = cv2.GaussianBlur(smoothed, (0, 0), self.edge_feather_sigma)

        if hand is not None:
            smoothed = hand if smoothed is None else np.maximum(smoothed, hand)

        background = self._replacement if mode == "replace" else self._blurred_background(frame_bgr)
        return cv2.blendLinear(frame_bgr, background, smoothed, 1.0 - smoothed)

    def compose_snapshot(
        self,
        frame_bgr: np.ndarray,
        confidence_mask: np.ndarray | None,
        mode: str,
        *,
        hand_mask: np.ndarray | None = None,
    ) -> np.ndarray:
        """Compose one full-size capture without changing temporal mask state."""
        if mode not in {"replace", "blur"}:
            raise ValueError(f"Unsupported background mode: {mode}")
        if frame_bgr.ndim != 3 or frame_bgr.shape[2] < 3 or frame_bgr.size == 0:
            raise ValueError("Expected a non-empty color frame")
        height, width = frame_bgr.shape[:2]

        def prepare_mask(candidate: np.ndarray | None) -> np.ndarray | None:
            if candidate is None:
                return None
            value = np.asarray(candidate, dtype=np.float32)
            if value.ndim == 3:
                value = value[:, :, 0]
            if value.ndim != 2 or value.size == 0:
                return None
            if value.shape != (height, width):
                value = cv2.resize(
                    value, (width, height), interpolation=cv2.INTER_LINEAR
                )
            return np.clip(value, 0.0, 1.0)

        mask = prepare_mask(confidence_mask)
        hand = prepare_mask(hand_mask)
        if mask is not None and self.edge_feather_sigma > 0.0:
            scale = max(width / self.width, height / self.height)
            mask = cv2.GaussianBlur(
                mask, (0, 0), self.edge_feather_sigma * scale
            )
        if hand is not None:
            mask = hand if mask is None else np.maximum(mask, hand)

        if mode == "replace":
            background = resize_cover(self._replacement_source, width, height)
        else:
            background = self._blurred_background(frame_bgr)
        if mask is None:
            return background.copy()
        return cv2.blendLinear(frame_bgr, background, mask, 1.0 - mask)

    def _no_subject_composite(self, frame_bgr: np.ndarray, mode: str) -> np.ndarray:
        self._smoothed_mask = None
        if mode == "replace":
            return self._replacement.copy()
        return self._blurred_background(frame_bgr)

    def _blurred_background(self, frame_bgr: np.ndarray) -> np.ndarray:
        height, width = frame_bgr.shape[:2]
        small_width = max(1, width // 4)
        small_height = max(1, height // 4)
        small = cv2.resize(frame_bgr, (small_width, small_height), interpolation=cv2.INTER_AREA)
        small = cv2.GaussianBlur(small, (0, 0), 5.5)
        return cv2.resize(small, (width, height), interpolation=cv2.INTER_LINEAR)


@dataclass(frozen=True)
class OverlayPose:
    eye_a_x: float
    eye_a_y: float
    eye_b_x: float
    eye_b_y: float
    opacity: float = 1.0
    yaw_radians: float = 0.0
    pitch_radians: float = 0.0
    depth_to_eye_distance: float = DEFAULT_DEPTH_TO_EYE_DISTANCE

    @property
    def center(self) -> tuple[float, float]:
        return ((self.eye_a_x + self.eye_b_x) * 0.5, (self.eye_a_y + self.eye_b_y) * 0.5)

    @property
    def eye_distance(self) -> float:
        return math.hypot(self.eye_b_x - self.eye_a_x, self.eye_b_y - self.eye_a_y)


def scale_overlay_pose(pose: OverlayPose, frame_width: int, frame_height: int) -> OverlayPose:
    """Convert a normalized landmark pose into pixel coordinates for drawing."""
    return OverlayPose(
        pose.eye_a_x * frame_width,
        pose.eye_a_y * frame_height,
        pose.eye_b_x * frame_width,
        pose.eye_b_y * frame_height,
        pose.opacity,
        pose.yaw_radians,
        pose.pitch_radians,
        pose.depth_to_eye_distance,
    )


def _wrap_angle(angle: float) -> float:
    return (angle + math.pi) % (2.0 * math.pi) - math.pi


@dataclass(frozen=True)
class HeadMaskAnchor:
    """Normalized head-top anchor estimated from a person segmentation mask."""

    center_x: float
    top_y: float
    head_width: float
    frame_aspect: float


def estimate_head_mask_anchor(
    selfie_mask: np.ndarray | None,
    center: tuple[float, float] | None = None,
    *,
    last_eye_distance: float | None = None,
    threshold: float = 0.5,
) -> HeadMaskAnchor | None:
    """Estimate a hat anchor from the top of the tracked person's mask silhouette."""
    if selfie_mask is None:
        return None
    candidate = np.asarray(selfie_mask, dtype=np.float32)
    if candidate.ndim == 3:
        candidate = candidate[:, :, 0]
    if candidate.ndim != 2 or candidate.size == 0:
        return None
    height, width = candidate.shape
    if width < 8 or height < 8:
        return None
    clipped = np.clip(candidate, 0.0, 1.0)
    frame_aspect = width / float(height)
    if width > MASK_FALLBACK_MAX_ANALYSIS_WIDTH:
        analysis_width = MASK_FALLBACK_MAX_ANALYSIS_WIDTH
        analysis_height = max(8, int(round(height * analysis_width / width)))
        analysis = cv2.resize(
            clipped, (analysis_width, analysis_height), interpolation=cv2.INTER_AREA
        )
    else:
        analysis = clipped
        analysis_width = width
        analysis_height = height

    threshold_value = float(np.clip(threshold, 0.05, 0.95))
    binary = (analysis >= threshold_value).astype(np.uint8)
    close_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    bridged = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, close_kernel)
    component_count, labels, stats, _ = cv2.connectedComponentsWithStats(
        bridged, connectivity=8
    )
    if component_count <= 1:
        return None
    min_area = max(12, int(analysis_width * analysis_height * 0.001))

    if center is None:
        center_x_norm, center_y_norm = 0.5, 0.45
    else:
        center_x_norm = float(np.clip(center[0], 0.0, 1.0))
        center_y_norm = float(np.clip(center[1], 0.0, 1.0))
    center_x_px = min(
        analysis_width - 1, max(0, int(round(center_x_norm * analysis_width)))
    )
    center_y_px = min(
        analysis_height - 1, max(0, int(round(center_y_norm * analysis_height)))
    )

    selected_label = 0
    for dy_ratio in (0.0, 0.03, 0.08, 0.15):
        probe_y = min(
            analysis_height - 1,
            center_y_px + int(round(analysis_height * dy_ratio)),
        )
        for dx_ratio in (0.0, -0.04, 0.04, -0.08, 0.08):
            probe_x = min(
                analysis_width - 1,
                max(0, center_x_px + int(round(analysis_width * dx_ratio))),
            )
            label = int(labels[probe_y, probe_x])
            if label > 0 and int(stats[label, cv2.CC_STAT_AREA]) >= min_area:
                selected_label = label
                break
        if selected_label > 0:
            break

    if selected_label == 0:
        best_distance = math.inf
        for label in range(1, component_count):
            if int(stats[label, cv2.CC_STAT_AREA]) < min_area:
                continue
            x, y, component_width, component_height = (
                int(value) for value in stats[label, :4]
            )
            dx = max(x - center_x_px, 0, center_x_px - (x + component_width - 1))
            dy = max(y - center_y_px, 0, center_y_px - (y + component_height - 1))
            distance = math.hypot(dx, dy)
            if distance < best_distance:
                best_distance = distance
                selected_label = label
        if selected_label == 0 or best_distance > analysis_width * 0.08:
            return None

    component = labels == selected_label
    band_half = 0.18
    if (
        last_eye_distance is not None
        and math.isfinite(last_eye_distance)
        and last_eye_distance > 0.0
    ):
        band_half = float(np.clip(last_eye_distance * 2.4, 0.12, 0.26))
    band_left = max(0, int(round((center_x_norm - band_half) * analysis_width)))
    band_right = min(
        analysis_width, int(round((center_x_norm + band_half) * analysis_width))
    )
    if band_right <= band_left:
        return None
    band = component[:, band_left:band_right]
    rows = np.where(band.any(axis=1))[0]
    if rows.size == 0:
        return None
    top_row = int(rows[0])
    if top_row >= analysis_height - 4:
        return None
    if center_y_px - top_row > int(analysis_height * 0.75):
        return None

    top_band_end = min(
        analysis_height, top_row + max(2, int(round(analysis_height * 0.02)))
    )
    top_columns = np.where(band[top_row:top_band_end, :].any(axis=0))[0]
    if top_columns.size == 0:
        return None
    top_center_x = band_left + 0.5 * (
        float(top_columns[0]) + float(top_columns[-1])
    )

    width_row = min(
        analysis_height - 1,
        top_row + max(2, int(round(analysis_height * 0.07))),
    )
    line = component[width_row, band_left:band_right]
    line_indices = np.where(line)[0]
    if line_indices.size == 0:
        return None
    runs: list[tuple[int, int]] = []
    run_start = int(line_indices[0])
    previous = run_start
    for value in line_indices[1:]:
        index = int(value)
        if index != previous + 1:
            runs.append((run_start, previous))
            run_start = index
        previous = index
    runs.append((run_start, previous))

    def run_midpoint(run: tuple[int, int]) -> float:
        return band_left + 0.5 * (float(run[0]) + float(run[1]))

    best_run = min(runs, key=lambda run: abs(run_midpoint(run) - top_center_x))
    head_width = (best_run[1] - best_run[0] + 1) / float(analysis_width)
    if head_width < 0.03:
        return None
    head_width = min(head_width, 0.55)
    center_x = (run_midpoint(best_run) + top_center_x) * 0.5 / analysis_width
    return HeadMaskAnchor(
        center_x=float(np.clip(center_x, 0.0, 1.0)),
        top_y=top_row / float(analysis_height),
        head_width=head_width,
        frame_aspect=frame_aspect,
    )


class AccessoryOverlay:
    """Warp and blend a transparent accessory using stable eye anchors."""

    def __init__(
        self,
        image_path: str | Path,
        *,
        category: str = "glasses",
        width_to_eye_distance: float = 2.2,
        offset_x_eye_ratio: float = 0.0,
        offset_y_eye_ratio: float = 0.0,
        decoration_path: str | Path | None = None,
        decoration_width_to_eye_distance: float = 1.0,
        decoration_offset_x_eye_ratio: float = 0.0,
        decoration_offset_y_eye_ratio: float = 0.0,
        smoothing_time_constant: float = 0.030,
        grace_seconds: float = 0.24,
        scale_smoothing_time_constant: float = 0.26,
        scale_deadband: float = 0.012,
        depth_smoothing_time_constant: float = 0.22,
        depth_deadband: float = 0.015,
        reset_after_seconds: float = 0.45,
        shadow_opacity: float = 0.28,
        shadow_blur: float = 1.6,
        shadow_offset_x: float = 1.2,
        shadow_offset_y: float = 1.6,
        default_depth_to_eye_distance: float = DEFAULT_DEPTH_TO_EYE_DISTANCE,
    ) -> None:
        image = read_image(image_path, cv2.IMREAD_UNCHANGED)
        if image is None:
            raise FileNotFoundError(f"Unable to load accessory image: {image_path}")
        if image.ndim == 2:
            image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGRA)
        elif image.shape[2] == 3:
            image = cv2.cvtColor(image, cv2.COLOR_BGR2BGRA)
        if image.shape[2] != 4:
            raise ValueError("Accessory image must have an alpha channel")

        self.image = np.ascontiguousarray(image)
        self.image_width = int(self.image.shape[1])
        self.image_height = int(self.image.shape[0])
        self.category = str(category).strip().lower() or "glasses"
        self.is_hat_overlay = self.category == "hat"
        self.width_to_eye_distance = float(width_to_eye_distance)
        self.offset_x_eye_ratio = float(offset_x_eye_ratio)
        self.offset_y_eye_ratio = float(offset_y_eye_ratio)
        alpha_rows = np.where(self.image[:, :, 3] > 32)[0]
        if alpha_rows.size:
            visible_bottom = (
                float(alpha_rows.max()) + 1.0 - self.image_height * 0.5
            )
            self.visible_bottom_eye_ratio = (
                visible_bottom / float(self.image_width) * self.width_to_eye_distance
            )
        else:
            self.visible_bottom_eye_ratio = 0.0
        self.visible_center_x = self.image_width * 0.5
        self.visible_center_y = self.image_height * 0.5
        self.hat_half_height_eye_ratio = 0.0
        if alpha_rows.size:
            alpha_columns = np.where(np.any(self.image[:, :, 3] > 32, axis=0))[0]
            if alpha_columns.size:
                visible_left = float(alpha_columns.min())
                visible_right = float(alpha_columns.max()) + 1.0
                visible_top = float(alpha_rows.min())
                visible_bottom_px = float(alpha_rows.max()) + 1.0
                self.visible_center_x = (visible_left + visible_right) * 0.5
                self.visible_center_y = (visible_top + visible_bottom_px) * 0.5
                self.hat_half_height_eye_ratio = (
                    (visible_bottom_px - visible_top) * 0.5
                    / float(self.image_width)
                    * self.width_to_eye_distance
                )
        if self.is_hat_overlay:
            self.mask_fallback_eye_top_ratio = max(
                0.80,
                MASK_FALLBACK_TOP_OVERLAP
                + max(0.60, -self.offset_y_eye_ratio - self.hat_half_height_eye_ratio),
            )
        else:
            self.mask_fallback_eye_top_ratio = max(
                0.80,
                MASK_FALLBACK_TOP_OVERLAP
                - (self.offset_y_eye_ratio + self.visible_bottom_eye_ratio),
            )
        self.smoothing_time_constant = max(0.001, float(smoothing_time_constant))
        self.scale_smoothing_time_constant = max(0.001, float(scale_smoothing_time_constant))
        self.scale_deadband = float(np.clip(scale_deadband, 0.0, 0.2))
        self.depth_smoothing_time_constant = max(0.001, float(depth_smoothing_time_constant))
        self.depth_deadband = float(np.clip(depth_deadband, 0.0, 0.2))
        self.grace_seconds = max(0.0, float(grace_seconds))
        self.reset_after_seconds = max(self.grace_seconds, float(reset_after_seconds))
        self.shadow_opacity = float(np.clip(shadow_opacity, 0.0, 0.85))
        self.shadow_blur = max(0.0, float(shadow_blur))
        self.shadow_offset_x = float(shadow_offset_x)
        self.shadow_offset_y = float(shadow_offset_y)
        self.default_depth_to_eye_distance = float(np.clip(default_depth_to_eye_distance, 4.0, 20.0))

        self.decoration_image: np.ndarray | None = None
        self.decoration_width = 0
        self.decoration_height = 0
        self.decoration_width_to_eye_distance = 0.0
        self.decoration_offset_x_eye_ratio = 0.0
        self.decoration_offset_y_eye_ratio = 0.0
        if decoration_path is not None:
            decoration = read_image(decoration_path, cv2.IMREAD_UNCHANGED)
            if decoration is None:
                raise FileNotFoundError(
                    f"Unable to load accessory image: {decoration_path}"
                )
            if decoration.ndim == 2:
                decoration = cv2.cvtColor(decoration, cv2.COLOR_GRAY2BGRA)
            elif decoration.shape[2] == 3:
                decoration = cv2.cvtColor(decoration, cv2.COLOR_BGR2BGRA)
            if decoration.shape[2] != 4:
                raise ValueError("Accessory decoration must have an alpha channel")
            if float(decoration_width_to_eye_distance) <= 0.0:
                raise ValueError("decoration_width_to_eye_distance must be positive")
            self.decoration_image = np.ascontiguousarray(decoration)
            self.decoration_width = int(decoration.shape[1])
            self.decoration_height = int(decoration.shape[0])
            self.decoration_width_to_eye_distance = float(
                decoration_width_to_eye_distance
            )
            self.decoration_offset_x_eye_ratio = float(
                decoration_offset_x_eye_ratio
            )
            self.decoration_offset_y_eye_ratio = float(
                decoration_offset_y_eye_ratio
            )

        self._smoothed_center: np.ndarray | None = None
        self._smoothed_distance = 0.0
        self._smoothed_angle = 0.0
        self._recent_distances: list[float] = []
        self._scale_history: list[float] = []
        self._recent_depths: list[float] = []
        self._smoothed_yaw = 0.0
        self._smoothed_pitch = 0.0
        self._smoothed_depth = self.default_depth_to_eye_distance
        self._scale_fast_until = -math.inf
        self._last_seen_time: float | None = None
        self._last_update_time: float | None = None

    def reset(self) -> None:
        self._smoothed_center = None
        self._smoothed_distance = 0.0
        self._smoothed_angle = 0.0
        self._recent_distances = []
        self._scale_history = []
        self._recent_depths = []
        self._smoothed_yaw = 0.0
        self._smoothed_pitch = 0.0
        self._smoothed_depth = self.default_depth_to_eye_distance
        self._scale_fast_until = -math.inf
        self._last_seen_time = None
        self._last_update_time = None

    def update(
        self,
        landmarks: np.ndarray | None,
        now: float,
        face_transform: np.ndarray | None = None,
    ) -> OverlayPose | None:
        raw_pose = self._pose_from_landmarks(landmarks, face_transform)
        return self._apply_raw_pose(raw_pose, now)

    def update_from_mask_anchor(
        self,
        anchor: HeadMaskAnchor,
        now: float,
    ) -> OverlayPose | None:
        if not self.is_hat_overlay:
            return None
        raw_pose = self._pose_from_mask_anchor(anchor)
        if raw_pose is None:
            return None
        return self._apply_raw_pose(raw_pose, now)

    def _pose_from_mask_anchor(self, anchor: HeadMaskAnchor) -> OverlayPose | None:
        if anchor.head_width <= 1e-4 or anchor.frame_aspect <= 0.0:
            return None
        eye_distance = float(
            np.clip(
                anchor.head_width / MASK_FALLBACK_HEAD_WIDTH_EYE_RATIO,
                0.015,
                0.5,
            )
        )
        center_y = anchor.top_y + (
            self.mask_fallback_eye_top_ratio * eye_distance * anchor.frame_aspect
        )
        if center_y <= 0.0 or center_y >= 1.0:
            return None
        angle = self._smoothed_angle if self._smoothed_center is not None else 0.0
        half_x = 0.5 * eye_distance * math.cos(angle)
        half_y = 0.5 * eye_distance * math.sin(angle)
        return OverlayPose(
            float(anchor.center_x - half_x),
            float(center_y - half_y),
            float(anchor.center_x + half_x),
            float(center_y + half_y),
            1.0,
            0.0,
            0.0,
            self._smoothed_depth,
        )

    def _apply_raw_pose(
        self,
        raw_pose: OverlayPose | None,
        now: float,
    ) -> OverlayPose | None:
        if raw_pose is not None:
            raw_center = np.array(raw_pose.center, dtype=np.float64)
            raw_distance = float(raw_pose.eye_distance)
            raw_angle = math.atan2(
                raw_pose.eye_b_y - raw_pose.eye_a_y,
                raw_pose.eye_b_x - raw_pose.eye_a_x,
            )
            gap = 0.0 if self._last_seen_time is None else now - self._last_seen_time
            should_reset = (
                self._smoothed_center is None or gap > self.reset_after_seconds
            )
            if should_reset:
                self._smoothed_center = raw_center
                self._smoothed_distance = raw_distance
                self._smoothed_angle = raw_angle
                self._recent_distances = [raw_distance]
                self._scale_history = [raw_distance]
                self._recent_depths = [raw_pose.depth_to_eye_distance]
                self._smoothed_yaw = raw_pose.yaw_radians
                self._smoothed_pitch = raw_pose.pitch_radians
                self._smoothed_depth = raw_pose.depth_to_eye_distance
                self._scale_fast_until = -math.inf
            else:
                delta = max(
                    0.0,
                    now - (self._last_update_time if self._last_update_time is not None else now),
                )
                alpha = 1.0 - math.exp(-delta / self.smoothing_time_constant)
                alpha = float(np.clip(alpha, 0.30, 0.85))

                center_motion = float(
                    np.linalg.norm(raw_center - self._smoothed_center)
                ) / max(raw_distance, 1e-6)
                position_alpha = alpha
                if center_motion > 0.010:
                    position_alpha = max(
                        position_alpha, min(0.96, 0.55 + (center_motion - 0.010) * 10.0)
                    )
                self._smoothed_center = self._smoothed_center + (
                    raw_center - self._smoothed_center
                ) * position_alpha

                angle_delta = _wrap_angle(raw_angle - self._smoothed_angle)
                rotation_motion = max(
                    abs(raw_pose.yaw_radians - self._smoothed_yaw),
                    abs(raw_pose.pitch_radians - self._smoothed_pitch),
                    abs(angle_delta),
                )
                rotation_alpha = alpha
                if rotation_motion > 0.010:
                    rotation_alpha = max(
                        rotation_alpha, min(0.96, 0.55 + (rotation_motion - 0.010) * 10.0)
                    )
                self._smoothed_angle = _wrap_angle(
                    self._smoothed_angle + angle_delta * rotation_alpha
                )
                self._smoothed_yaw += (raw_pose.yaw_radians - self._smoothed_yaw) * rotation_alpha
                self._smoothed_pitch += (raw_pose.pitch_radians - self._smoothed_pitch) * rotation_alpha

                # Keep the median filter for blink rejection, then accelerate only after a
                # sustained same-direction trend so forward/back motion does not lag.
                self._remember_scale(raw_distance, raw_pose.depth_to_eye_distance)
                stable_distance = float(np.median(self._recent_distances))
                if self._has_sustained_scale_motion(stable_distance, delta):
                    self._scale_fast_until = now + SCALE_FAST_HOLD_SECONDS
                fast_scale = now <= self._scale_fast_until
                scale_time_constant = (
                    SCALE_FAST_TIME_CONSTANT
                    if fast_scale
                    else self.scale_smoothing_time_constant
                )
                scale_alpha = 1.0 - math.exp(-delta / scale_time_constant)
                scale_alpha = float(
                    np.clip(
                        scale_alpha,
                        0.0,
                        SCALE_FAST_MAX_ALPHA if fast_scale else 0.5,
                    )
                )
                if abs(stable_distance - self._smoothed_distance) > (
                    self._smoothed_distance * self.scale_deadband
                ):
                    self._smoothed_distance += (
                        stable_distance - self._smoothed_distance
                    ) * scale_alpha

                stable_depth = float(np.median(self._recent_depths))
                depth_alpha = 1.0 - math.exp(-delta / self.depth_smoothing_time_constant)
                depth_alpha = float(np.clip(depth_alpha, 0.0, 0.5))
                if abs(stable_depth - self._smoothed_depth) > (
                    abs(self._smoothed_depth) * self.depth_deadband
                ):
                    self._smoothed_depth += (
                        stable_depth - self._smoothed_depth
                    ) * depth_alpha

            self._last_seen_time = now
            self._last_update_time = now
            return self._current_pose(1.0)

        if self._last_seen_time is None or self._smoothed_center is None:
            return None
        age = now - self._last_seen_time
        if age > self.grace_seconds:
            return None
        opacity = 1.0 - age / self.grace_seconds if self.grace_seconds > 0 else 0.0
        return self._current_pose(float(np.clip(opacity, 0.0, 1.0)))

    def _remember_scale(self, distance: float, depth: float) -> None:
        self._recent_distances.append(distance)
        self._scale_history.append(distance)
        self._recent_depths.append(depth)
        if len(self._recent_distances) > 5:
            del self._recent_distances[0]
        if len(self._scale_history) > SCALE_TREND_WINDOW:
            del self._scale_history[0]
        if len(self._recent_depths) > 5:
            del self._recent_depths[0]

    def _has_sustained_scale_motion(self, stable_distance: float, delta: float) -> bool:
        if len(self._scale_history) < SCALE_TREND_WINDOW or delta <= 0.0:
            return False
        steps = [
            current - previous
            for previous, current in zip(
                self._scale_history, self._scale_history[1:]
            )
        ]
        min_step = max(abs(stable_distance), 1e-6) * SCALE_TREND_MIN_RATE * delta
        if all(step > min_step for step in steps):
            return True
        return all(step < -min_step for step in steps)

    def _current_pose(self, opacity: float) -> OverlayPose:
        assert self._smoothed_center is not None
        half_x = 0.5 * self._smoothed_distance * math.cos(self._smoothed_angle)
        half_y = 0.5 * self._smoothed_distance * math.sin(self._smoothed_angle)
        return OverlayPose(
            float(self._smoothed_center[0] - half_x),
            float(self._smoothed_center[1] - half_y),
            float(self._smoothed_center[0] + half_x),
            float(self._smoothed_center[1] + half_y),
            opacity,
            self._smoothed_yaw,
            self._smoothed_pitch,
            self._smoothed_depth,
        )

    def _pose_from_landmarks(
        self,
        landmarks: np.ndarray | None,
        face_transform: np.ndarray | None = None,
    ) -> OverlayPose | None:
        if landmarks is None:
            return None
        points = np.asarray(landmarks, dtype=np.float64)
        if points.ndim != 2 or points.shape[1] < 2 or points.shape[0] <= max(LEFT_EYE_INDICES + RIGHT_EYE_INDICES):
            return None
        left_eye = points[list(LEFT_EYE_INDICES), :2].mean(axis=0)
        right_eye = points[list(RIGHT_EYE_INDICES), :2].mean(axis=0)
        distance = float(np.linalg.norm(right_eye - left_eye))
        if not math.isfinite(distance) or distance < 0.015:
            return None
        if left_eye[0] > right_eye[0]:
            left_eye, right_eye = right_eye, left_eye
        yaw, pitch, depth = self._head_pose_from_transform(face_transform)
        return OverlayPose(
            float(left_eye[0]),
            float(left_eye[1]),
            float(right_eye[0]),
            float(right_eye[1]),
            1.0,
            yaw,
            pitch,
            depth,
        )

    def _head_pose_from_transform(
        self, face_transform: np.ndarray | None
    ) -> tuple[float, float, float]:
        yaw = 0.0
        pitch = 0.0
        depth = self.default_depth_to_eye_distance
        if face_transform is None:
            return yaw, pitch, depth
        matrix = np.asarray(face_transform, dtype=np.float64)
        if matrix.ndim != 2 or matrix.shape[0] < 3 or matrix.shape[1] < 3:
            return yaw, pitch, depth
        if not np.all(np.isfinite(matrix[:3, :3])):
            return yaw, pitch, depth
        normal = matrix[:3, 2]
        normal_norm = float(np.linalg.norm(normal))
        if normal_norm > 0.2:
            normal = normal / normal_norm
            yaw = math.asin(float(np.clip(normal[0], -0.866, 0.866)))
            pitch = math.asin(float(np.clip(normal[1], -0.643, 0.643)))
        if matrix.shape[0] >= 4 and matrix.shape[1] >= 4 and math.isfinite(float(matrix[2, 3])):
            depth = float(matrix[2, 3]) / CANONICAL_EYE_DISTANCE_CM
            if depth < 0:
                depth = abs(depth)
            depth = float(np.clip(depth, 5.0, 14.0))
        return yaw, pitch, depth

    def transform_matrix(self, pose: OverlayPose, frame_width: int, frame_height: int) -> np.ndarray:
        if self.is_hat_overlay:
            return self._hat_transform_matrix(pose)
        return self._layer_transform_matrix(
            pose,
            self.image_width,
            self.image_height,
            self.width_to_eye_distance,
            self.offset_x_eye_ratio,
            self.offset_y_eye_ratio,
        )

    def _hat_transform_matrix(self, pose: OverlayPose) -> np.ndarray:
        """Build a mature 2D try-on transform without perspective distortion."""
        if pose.eye_distance <= 0.0:
            raise ValueError("Overlay pose has zero eye distance")
        if self.width_to_eye_distance <= 0.0:
            raise ValueError("width_to_eye_distance must be positive")

        distance = pose.eye_distance
        eye_dx = pose.eye_b_x - pose.eye_a_x
        eye_dy = pose.eye_b_y - pose.eye_a_y
        right = np.array([eye_dx, eye_dy], dtype=np.float64) / distance
        up = np.array([right[1], -right[0]], dtype=np.float64)
        eye_center = np.array(pose.center, dtype=np.float64)

        yaw = float(pose.yaw_radians)
        pitch = float(pose.pitch_radians)
        yaw_shift = float(
            np.clip(
                -HAT_YAW_OFFSET_RATIO * math.sin(yaw),
                -HAT_YAW_OFFSET_LIMIT,
                HAT_YAW_OFFSET_LIMIT,
            )
        )
        cos_pitch = abs(math.cos(pitch))
        cos_yaw = abs(math.cos(yaw))
        vertical_factor = HAT_CENTER_PITCH_FLOOR + (
            1.0 - HAT_CENTER_PITCH_FLOOR
        ) * cos_pitch
        horizontal_scale = HAT_WIDTH_YAW_FLOOR + (
            1.0 - HAT_WIDTH_YAW_FLOOR
        ) * cos_yaw
        vertical_scale = HAT_HEIGHT_PITCH_FLOOR + (
            1.0 - HAT_HEIGHT_PITCH_FLOOR
        ) * cos_pitch
        center_up = -float(self.offset_y_eye_ratio)
        center_right = float(self.offset_x_eye_ratio) + yaw_shift
        destination_center = (
            eye_center
            + right * (center_right * distance)
            + up * (center_up * distance * vertical_factor)
        )

        angle = math.atan2(eye_dy, eye_dx)
        cosine = math.cos(angle)
        sine = math.sin(angle)
        scale_x = (
            self.width_to_eye_distance * horizontal_scale * distance / self.image_width
        )
        scale_y = scale_x * vertical_scale
        linear = np.array(
            [
                [cosine * scale_x, -sine * scale_y],
                [sine * scale_x, cosine * scale_y],
            ],
            dtype=np.float64,
        )
        source_anchor = np.array(
            [self.visible_center_x, self.visible_center_y], dtype=np.float64
        )
        translation = destination_center - linear @ source_anchor
        return np.array(
            [
                [linear[0, 0], linear[0, 1], translation[0]],
                [linear[1, 0], linear[1, 1], translation[1]],
                [0.0, 0.0, 1.0],
            ],
            dtype=np.float64,
        )

    def decoration_transform_matrix(
        self, pose: OverlayPose, frame_width: int, frame_height: int
    ) -> np.ndarray | None:
        if self.decoration_image is None:
            return None
        return self._layer_transform_matrix(
            pose,
            self.decoration_width,
            self.decoration_height,
            self.decoration_width_to_eye_distance,
            self.decoration_offset_x_eye_ratio,
            self.decoration_offset_y_eye_ratio,
        )

    def _layer_transform_matrix(
        self,
        pose: OverlayPose,
        image_width: int,
        image_height: int,
        width_to_eye_distance: float,
        offset_x_eye_ratio: float,
        offset_y_eye_ratio: float,
    ) -> np.ndarray:
        if pose.eye_distance <= 0:
            raise ValueError("Overlay pose has zero eye distance")
        if width_to_eye_distance <= 0.0:
            raise ValueError("width_to_eye_distance must be positive")
        if image_width <= 0 or image_height <= 0:
            raise ValueError("Layer dimensions must be positive")
        eye_dx = pose.eye_b_x - pose.eye_a_x
        eye_dy = pose.eye_b_y - pose.eye_a_y
        distance = pose.eye_distance
        ux, uy = eye_dx / distance, eye_dy / distance
        up_x, up_y = uy, -ux

        source_cx = image_width * 0.5
        source_cy = image_height * 0.5
        unit_scale = width_to_eye_distance / image_width
        depth_camera = max(2.0, float(pose.depth_to_eye_distance))
        cos_yaw = math.cos(pose.yaw_radians)
        sin_yaw = math.sin(pose.yaw_radians)
        cos_pitch = math.cos(pose.pitch_radians)
        sin_pitch = math.sin(pose.pitch_radians)

        def project_local(local_x: float, local_up: float) -> tuple[float, float]:
            x_camera = local_x * cos_yaw - local_up * sin_yaw * sin_pitch
            y_camera = local_up * cos_pitch
            z_camera = -local_x * sin_yaw - local_up * cos_yaw * sin_pitch
            denominator = max(0.35 * depth_camera, depth_camera - z_camera)
            factor = depth_camera / denominator
            return x_camera * factor, y_camera * factor

        projected_left_eye = project_local(-0.5, 0.0)
        projected_right_eye = project_local(0.5, 0.0)
        projected_eye_span = projected_right_eye[0] - projected_left_eye[0]
        if abs(projected_eye_span) < 1e-6:
            raise ValueError("Overlay pose produces a degenerate perspective")

        offset_x = offset_x_eye_ratio * distance
        offset_y = offset_y_eye_ratio * distance

        def project(u: float, v: float) -> list[float]:
            local_x = (u - source_cx) * unit_scale
            local_up = -(v - source_cy) * unit_scale
            projected_x, projected_up = project_local(local_x, local_up)
            eye_progress = (
                projected_x - projected_left_eye[0]
            ) / projected_eye_span
            screen_x = (
                pose.eye_a_x
                + eye_progress * (pose.eye_b_x - pose.eye_a_x)
                + projected_up * distance * up_x
                + offset_x
            )
            screen_y = (
                pose.eye_a_y
                + eye_progress * (pose.eye_b_y - pose.eye_a_y)
                + projected_up * distance * up_y
                + offset_y
            )
            return [screen_x, screen_y]

        source_corners = np.array(
            [
                [0.0, 0.0],
                [float(image_width), 0.0],
                [float(image_width), float(image_height)],
                [0.0, float(image_height)],
            ],
            dtype=np.float32,
        )
        destination_corners = np.array(
            [project(float(u), float(v)) for u, v in source_corners],
            dtype=np.float32,
        )
        return cv2.getPerspectiveTransform(source_corners, destination_corners).astype(np.float64)

    def draw(self, frame_bgr: np.ndarray, pose: OverlayPose) -> np.ndarray:
        if pose.opacity <= 0.01 or pose.eye_distance <= 0:
            return frame_bgr
        height, width = frame_bgr.shape[:2]
        if self.decoration_image is not None:
            decoration_matrix = self.decoration_transform_matrix(pose, width, height)
            if decoration_matrix is not None:
                self._draw_layer(
                    frame_bgr,
                    pose,
                    self.decoration_image,
                    decoration_matrix,
                    shadow_opacity=0.0,
                    shadow_blur=0.0,
                    shadow_offset_x=0.0,
                    shadow_offset_y=0.0,
                )
        matrix = self.transform_matrix(pose, width, height)
        return self._draw_layer(
            frame_bgr,
            pose,
            self.image,
            matrix,
            shadow_opacity=self.shadow_opacity,
            shadow_blur=self.shadow_blur,
            shadow_offset_x=self.shadow_offset_x,
            shadow_offset_y=self.shadow_offset_y,
        )

    def _draw_layer(
        self,
        frame_bgr: np.ndarray,
        pose: OverlayPose,
        layer: np.ndarray,
        matrix: np.ndarray,
        *,
        shadow_opacity: float,
        shadow_blur: float,
        shadow_offset_x: float,
        shadow_offset_y: float,
    ) -> np.ndarray:
        height, width = frame_bgr.shape[:2]
        layer_height, layer_width = layer.shape[:2]
        x1, y1, x2, y2 = self._destination_bounds(
            matrix, width, height, layer_width, layer_height
        )
        if x2 <= x1 or y2 <= y1:
            return frame_bgr

        roi_matrix = np.array(
            [[1.0, 0.0, -float(x1)], [0.0, 1.0, -float(y1)], [0.0, 0.0, 1.0]],
            dtype=np.float64,
        ) @ matrix
        warped = cv2.warpPerspective(
            layer,
            roi_matrix.astype(np.float32),
            (x2 - x1, y2 - y1),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=(0, 0, 0, 0),
        )
        alpha = (warped[:, :, 3].astype(np.float32) / 255.0) * pose.opacity
        roi = frame_bgr[y1:y2, x1:x2].astype(np.float32)
        if shadow_opacity > 0.0:
            shadow = cv2.GaussianBlur(alpha, (0, 0), shadow_blur) if shadow_blur > 0 else alpha
            if shadow_offset_x or shadow_offset_y:
                shadow = cv2.warpAffine(
                    shadow,
                    np.array(
                        [[1.0, 0.0, shadow_offset_x], [0.0, 1.0, shadow_offset_y]],
                        dtype=np.float32,
                    ),
                    (x2 - x1, y2 - y1),
                    flags=cv2.INTER_LINEAR,
                    borderMode=cv2.BORDER_CONSTANT,
                    borderValue=0.0,
                )
            shadow = np.clip(shadow * shadow_opacity, 0.0, 0.85)
            roi *= 1.0 - shadow[:, :, None]
        alpha_map = alpha[:, :, None]
        blended = roi * (1.0 - alpha_map) + warped[:, :, :3].astype(np.float32) * alpha_map
        frame_bgr[y1:y2, x1:x2] = np.clip(blended + 0.5, 0.0, 255.0).astype(np.uint8)
        return frame_bgr

    def _destination_bounds(
        self,
        matrix: np.ndarray,
        width: int,
        height: int,
        image_width: int,
        image_height: int,
    ) -> tuple[int, int, int, int]:
        corners = np.array(
            [
                [0.0, 0.0],
                [float(image_width), 0.0],
                [float(image_width), float(image_height)],
                [0.0, float(image_height)],
            ],
            dtype=np.float32,
        ).reshape(-1, 1, 2)
        transformed = cv2.perspectiveTransform(corners, matrix).reshape(-1, 2)
        x_min = max(0, int(math.floor(transformed[:, 0].min())) - 2)
        y_min = max(0, int(math.floor(transformed[:, 1].min())) - 2)
        x_max = min(width, int(math.ceil(transformed[:, 0].max())) + 2)
        y_max = min(height, int(math.ceil(transformed[:, 1].max())) + 2)
        return x_min, y_min, x_max, y_max


BANK_DUPLICATE_MAX_CENTER_DISTANCE_RATIO = 0.85
BANK_DUPLICATE_MIN_SCALE_RATIO = 0.72


def _poses_belong_to_same_face(first: OverlayPose, second: OverlayPose) -> bool:
    first_distance = first.eye_distance
    second_distance = second.eye_distance
    if first_distance <= 1e-6 or second_distance <= 1e-6:
        return False
    scale_ratio = min(first_distance, second_distance) / max(
        first_distance, second_distance
    )
    if scale_ratio < BANK_DUPLICATE_MIN_SCALE_RATIO:
        return False
    center_distance = math.hypot(
        first.center[0] - second.center[0],
        first.center[1] - second.center[1],
    )
    return center_distance <= (
        BANK_DUPLICATE_MAX_CENTER_DISTANCE_RATIO * min(first_distance, second_distance)
    )


class AccessoryOverlayBank:
    """Track several faces independently so multi-person glasses do not swap."""

    def __init__(
        self,
        image_path: str | Path,
        *,
        max_wearers: int = 4,
        match_distance: float = 0.20,
        overlay_options: dict[str, object] | None = None,
    ) -> None:
        self.max_wearers = max(1, int(max_wearers))
        self.match_distance = max(0.02, float(match_distance))
        options = overlay_options or {}
        self._overlays = [
            AccessoryOverlay(image_path, **options) for _ in range(self.max_wearers)
        ]
        self._enable_mask_fallback = self._overlays[0].is_hat_overlay
        self._centers: list[tuple[float, float] | None] = [None] * self.max_wearers
        self._last_seen: list[float | None] = [None] * self.max_wearers

    def reset(self) -> None:
        for overlay in self._overlays:
            overlay.reset()
        self._centers = [None] * self.max_wearers
        self._last_seen = [None] * self.max_wearers

    def update(
        self,
        faces: Sequence[tuple[np.ndarray, np.ndarray | None]],
        now: float,
        selfie_mask: np.ndarray | None = None,
    ) -> tuple[OverlayPose, ...]:
        observations: list[tuple[OverlayPose, np.ndarray, np.ndarray | None]] = []
        for landmarks, transform in faces:
            raw_pose = self._overlays[0]._pose_from_landmarks(landmarks, transform)
            if raw_pose is not None:
                if any(
                    _poses_belong_to_same_face(raw_pose, existing_pose)
                    for existing_pose, _existing_landmarks, _existing_transform in observations
                ):
                    continue
                observations.append((raw_pose, landmarks, transform))

        assignments: list[int | None] = [None] * self.max_wearers
        matched_detections: set[int] = set()
        pairs: list[tuple[float, int, int]] = []
        for detection_index, (raw_pose, _landmarks, _transform) in enumerate(observations):
            for slot, center in enumerate(self._centers):
                last_seen = self._last_seen[slot]
                if center is None or last_seen is None:
                    continue
                if now - last_seen > self._overlays[slot].reset_after_seconds:
                    continue
                distance = math.hypot(
                    raw_pose.center[0] - center[0], raw_pose.center[1] - center[1]
                )
                if distance <= self.match_distance:
                    pairs.append((distance, detection_index, slot))

        pairs.sort()
        used_slots: set[int] = set()
        for _distance, detection_index, slot in pairs:
            if detection_index in matched_detections or slot in used_slots:
                continue
            assignments[slot] = detection_index
            matched_detections.add(detection_index)
            used_slots.add(slot)

        for detection_index in range(len(observations)):
            if detection_index in matched_detections:
                continue
            available = [slot for slot in range(self.max_wearers) if slot not in used_slots]
            if not available:
                break

            def slot_priority(slot: int) -> tuple[int, float]:
                last_seen = self._last_seen[slot]
                is_inactive = (
                    self._centers[slot] is None
                    or last_seen is None
                    or now - last_seen > self._overlays[slot].reset_after_seconds
                )
                return (0 if is_inactive else 1, last_seen if last_seen is not None else -math.inf)

            slot = min(available, key=slot_priority)
            if slot in used_slots:
                continue
            last_seen = self._last_seen[slot]
            if (
                self._centers[slot] is not None
                and last_seen is not None
                and now - last_seen <= self._overlays[slot].reset_after_seconds
            ):
                self._overlays[slot].reset()
            assignments[slot] = detection_index
            matched_detections.add(detection_index)
            used_slots.add(slot)

        poses: list[OverlayPose] = []
        mask_fallback_slot: int | None = None
        mask_fallback_anchor: HeadMaskAnchor | None = None
        if self._enable_mask_fallback and selfie_mask is not None:
            fallback_candidates = sorted(
                (
                    (last_seen, slot)
                    for slot, last_seen in enumerate(self._last_seen)
                    if assignments[slot] is None
                    and self._centers[slot] is not None
                    and last_seen is not None
                    and now - last_seen <= self._overlays[slot].reset_after_seconds
                ),
                reverse=True,
            )
            for _last_seen, candidate_slot in fallback_candidates:
                candidate_overlay = self._overlays[candidate_slot]
                last_eye_distance = (
                    candidate_overlay._smoothed_distance
                    if candidate_overlay._smoothed_distance > 0.0
                    else None
                )
                anchor = estimate_head_mask_anchor(
                    selfie_mask,
                    self._centers[candidate_slot],
                    last_eye_distance=last_eye_distance,
                )
                if anchor is not None:
                    mask_fallback_slot = candidate_slot
                    mask_fallback_anchor = anchor
                    break

        for slot, overlay in enumerate(self._overlays):
            detection_index = assignments[slot]
            if detection_index is not None:
                raw_pose, landmarks, transform = observations[detection_index]
                pose = overlay.update(landmarks, now, transform)
                if pose is not None:
                    poses.append(pose)
                    self._centers[slot] = raw_pose.center
                    self._last_seen[slot] = now
            else:
                if mask_fallback_slot == slot and mask_fallback_anchor is not None:
                    pose = overlay.update_from_mask_anchor(mask_fallback_anchor, now)
                    if pose is not None:
                        poses.append(pose)
                        self._last_seen[slot] = now
                        continue
                pose = overlay.update(None, now)
                if pose is not None:
                    poses.append(pose)
                else:
                    self._centers[slot] = None
                    self._last_seen[slot] = None
        return tuple(poses)

    def draw(self, frame_bgr: np.ndarray, poses: Sequence[OverlayPose]) -> np.ndarray:
        for pose in sorted(poses, key=lambda item: item.eye_distance):
            self._overlays[0].draw(frame_bgr, pose)
        return frame_bgr
