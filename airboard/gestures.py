from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Sequence

from .config import CONFIG, AppConfig

Vec2 = tuple[float, float]

# MediaPipe hand landmark indices.
WRIST = 0
THUMB_TIP = 4
INDEX_MCP, INDEX_PIP, INDEX_DIP, INDEX_TIP = 5, 6, 7, 8
MIDDLE_MCP, MIDDLE_PIP, MIDDLE_DIP, MIDDLE_TIP = 9, 10, 11, 12
RING_MCP, RING_PIP, RING_DIP, RING_TIP = 13, 14, 15, 16
PINKY_MCP, PINKY_PIP, PINKY_DIP, PINKY_TIP = 17, 18, 19, 20
FINGER_JOINTS = (
    (INDEX_MCP, INDEX_PIP, INDEX_DIP, INDEX_TIP),
    (MIDDLE_MCP, MIDDLE_PIP, MIDDLE_DIP, MIDDLE_TIP),
    (RING_MCP, RING_PIP, RING_DIP, RING_TIP),
    (PINKY_MCP, PINKY_PIP, PINKY_DIP, PINKY_TIP),
)
PALM_IDS = (WRIST, INDEX_MCP, MIDDLE_MCP, RING_MCP, PINKY_MCP)


@dataclass(frozen=True)
class HandFeatures:
    """Scale-normalized hand measurements for one video frame.

    Coordinates use a width-normalized world space: x is multiplied by the
    frame aspect ratio and y is unchanged. This makes distances and angles
    isotropic on the camera preview.
    """

    aspect: float
    palm_center: Vec2
    index_tip: Vec2
    hand_scale: float
    pinch_ratio: float
    finger_scores: tuple[float, float, float, float]
    pinch_point: Vec2 | None = None


@dataclass(frozen=True)
class GestureObservation:
    aspect: float
    palm_center: Vec2
    index_tip: Vec2
    hand_scale: float
    pinch_ratio: float
    finger_extended: tuple[bool, bool, bool, bool]
    is_pinching: bool
    is_open_palm: bool
    is_fist: bool
    pinch_point: Vec2 | None = None

    def normalized_palm_center(self) -> Vec2:
        return self.palm_center[0] / self.aspect, self.palm_center[1]

    def normalized_index_tip(self) -> Vec2:
        return self.index_tip[0] / self.aspect, self.index_tip[1]

    def pointer(self) -> Vec2:
        if self.is_pinching and self.pinch_point is not None:
            return self.pinch_point
        return self.index_tip


def _subtract(a: Vec2, b: Vec2) -> Vec2:
    return a[0] - b[0], a[1] - b[1]


def _distance(a: Vec2, b: Vec2) -> float:
    return math.hypot(a[0] - b[0], a[1] - b[1])


def _joint_angle(a: Vec2, b: Vec2, c: Vec2) -> float:
    """Return the angle ABC in degrees, in the range [0, 180]."""
    u = _subtract(a, b)
    v = _subtract(c, b)
    lengths = math.hypot(*u) * math.hypot(*v)
    if lengths < 1e-12:
        return 0.0
    cosine = max(-1.0, min(1.0, (u[0] * v[0] + u[1] * v[1]) / lengths))
    return math.degrees(math.acos(cosine))


def extract_features(landmarks: Sequence[object], aspect: float) -> HandFeatures | None:
    """Convert 21 MediaPipe landmarks into invariant gesture features."""
    if aspect <= 0 or len(landmarks) < 21:
        return None
    world: list[Vec2] = []
    for landmark in landmarks:
        world.append((float(landmark.x) * aspect, float(landmark.y)))

    scale = _distance(world[WRIST], world[MIDDLE_MCP])
    if scale < 1e-6:
        return None

    palm_center = (
        sum(world[i][0] for i in PALM_IDS) / len(PALM_IDS),
        sum(world[i][1] for i in PALM_IDS) / len(PALM_IDS),
    )
    pinch_ratio = _distance(world[THUMB_TIP], world[INDEX_TIP]) / scale
    pinch_point = (
        (world[THUMB_TIP][0] + world[INDEX_TIP][0]) / 2.0,
        (world[THUMB_TIP][1] + world[INDEX_TIP][1]) / 2.0,
    )

    scores: list[float] = []
    for mcp, pip, dip, tip in FINGER_JOINTS:
        # Both interphalangeal bends must be open for an extended finger.
        score = min(
            _joint_angle(world[mcp], world[pip], world[dip]),
            _joint_angle(world[pip], world[dip], world[tip]),
        )
        scores.append(score)

    return HandFeatures(
        aspect=aspect,
        palm_center=palm_center,
        index_tip=world[INDEX_TIP],
        hand_scale=scale,
        pinch_ratio=pinch_ratio,
        finger_scores=tuple(scores),
        pinch_point=pinch_point,
    )


class GestureAnalyzer:
    """Stateful hysteresis for finger extension and pinch detection."""

    def __init__(self, config: AppConfig = CONFIG) -> None:
        self.config = config
        self._extended: list[bool | None] = [None, None, None, None]
        self._pinching = False
        self._pinch_down_count = 0
        self._pinch_up_count = 0

    def reset(self) -> None:
        self._extended = [None, None, None, None]
        self._pinching = False
        self._pinch_down_count = 0
        self._pinch_up_count = 0

    def update(self, features: HandFeatures | None) -> GestureObservation | None:
        if features is None:
            self.reset()
            return None

        extended: list[bool] = []
        for index, score in enumerate(features.finger_scores):
            previous = self._extended[index]
            if previous is None:
                state = score >= self.config.finger_extend_angle
            elif previous:
                state = score >= self.config.finger_curl_angle
            else:
                state = score >= self.config.finger_extend_angle
            self._extended[index] = state
            extended.append(state)

        is_fist = not any(extended)
        if not self._pinching:
            self._pinch_up_count = 0
            if not is_fist and features.pinch_ratio <= self.config.pinch_down_ratio:
                self._pinch_down_count += 1
                if self._pinch_down_count >= self.config.pinch_confirm_frames:
                    self._pinching = True
                    self._pinch_down_count = 0
            else:
                self._pinch_down_count = 0
        else:
            self._pinch_down_count = 0
            if features.pinch_ratio >= self.config.pinch_up_ratio:
                self._pinch_up_count += 1
                if (
                    self._pinch_up_count
                    >= self.config.pinch_release_confirm_frames
                ):
                    self._pinching = False
                    self._pinch_up_count = 0
            else:
                self._pinch_up_count = 0

        return GestureObservation(
            aspect=features.aspect,
            palm_center=features.palm_center,
            index_tip=features.index_tip,
            hand_scale=features.hand_scale,
            pinch_ratio=features.pinch_ratio,
            finger_extended=(extended[0], extended[1], extended[2], extended[3]),
            is_pinching=self._pinching,
            is_open_palm=all(extended),
            is_fist=is_fist,
            pinch_point=(
                features.pinch_point
                if features.pinch_point is not None
                else features.index_tip
            ),
        )
