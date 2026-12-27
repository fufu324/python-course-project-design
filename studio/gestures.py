from __future__ import annotations

import math
from dataclasses import dataclass
from collections.abc import Sequence

import numpy as np

GESTURE_OPEN_PALM = "open_palm"
GESTURE_VICTORY = "victory"
GESTURE_LABELS: dict[str, str] = {
    GESTURE_OPEN_PALM: "张开手掌",
    GESTURE_VICTORY: "比 V",
}


@dataclass(frozen=True)
class GestureFeedback:
    """Snapshot of gesture recognition progress for interface feedback."""

    phase: str
    gesture: str | None = None
    candidate_frames: int = 0
    confirm_frames: int = 1


# MediaPipe hand landmark indices for each finger: base, middle joint, tip.
_FINGER_CHAINS: tuple[tuple[int, int, int], ...] = (
    (5, 6, 8),    # index
    (9, 10, 12),  # middle
    (13, 14, 16), # ring
    (17, 18, 20), # pinky
)
_EXTENDED_MIN_COSINE = 0.55
_FOLDED_MAX_COSINE = 0.42


def _joint_cosine(points: np.ndarray, first: int, joint: int, tip: int) -> float:
    incoming = points[joint] - points[first]
    outgoing = points[tip] - points[joint]
    incoming_norm = float(np.linalg.norm(incoming))
    outgoing_norm = float(np.linalg.norm(outgoing))
    if incoming_norm < 1e-6 or outgoing_norm < 1e-6:
        return -1.0
    return float(np.dot(incoming, outgoing) / (incoming_norm * outgoing_norm))


def classify_hand_landmarks(landmarks: Sequence[Sequence[float]] | np.ndarray) -> str | None:
    """Classify a small, safe set of high-confidence hand gestures.

    The classifier uses joint-angle consistency instead of raw screen directions,
    so it works when the hand is rotated or the camera is mirrored.
    """
    try:
        raw = np.asarray(landmarks, dtype=np.float64)
    except (TypeError, ValueError):
        return None
    if raw.ndim != 2 or raw.shape[0] < 21 or raw.shape[1] < 2:
        return None
    points = raw[:21, :2]
    if not np.all(np.isfinite(points)):
        return None
    extent = points.max(axis=0) - points.min(axis=0)
    if float(np.max(extent)) < 0.02:
        return None

    cosines = tuple(
        _joint_cosine(points, first, joint, tip)
        for first, joint, tip in _FINGER_CHAINS
    )
    index_extended, middle_extended, ring_extended, pinky_extended = (
        value >= _EXTENDED_MIN_COSINE for value in cosines
    )

    if index_extended and middle_extended and ring_extended and pinky_extended:
        return GESTURE_OPEN_PALM
    if (
        index_extended
        and middle_extended
        and cosines[2] <= _FOLDED_MAX_COSINE
        and cosines[3] <= _FOLDED_MAX_COSINE
    ):
        return GESTURE_VICTORY
    return None


class GestureController:
    """Debounce live hand landmarks into one action per deliberate gesture."""

    def __init__(
        self,
        *,
        confirm_frames: int = 4,
        release_frames: int = 2,
        cooldown_seconds: float = 1.15,
    ) -> None:
        self.confirm_frames = max(1, int(confirm_frames))
        self.release_frames = max(1, int(release_frames))
        self.cooldown_seconds = max(0.0, float(cooldown_seconds))
        self.reset()

    def reset(self) -> None:
        self._candidate: str | None = None
        self._candidate_frames = 0
        self._latched_gesture: str | None = None
        self._absence_frames = 0
        self._last_triggered_at = -math.inf
        self._feedback = GestureFeedback(
            phase="idle",
            confirm_frames=self.confirm_frames,
        )

    @property
    def feedback(self) -> GestureFeedback:
        return self._feedback

    def update(
        self,
        hand_landmarks: Sequence[Sequence[Sequence[float]]] | None,
        now: float,
    ) -> str | None:
        detected: str | None = None
        for hand in hand_landmarks or ():
            gesture = classify_hand_landmarks(hand)
            if gesture is not None:
                detected = gesture
                break

        if detected is None:
            self._candidate = None
            self._candidate_frames = 0
            if self._latched_gesture is not None:
                self._absence_frames += 1
                if self._absence_frames >= self.release_frames:
                    self._latched_gesture = None
                    self._absence_frames = 0
            self._feedback = GestureFeedback(
                phase="idle",
                confirm_frames=self.confirm_frames,
            )
            return None

        # Release requires consecutive misses, even when the gesture changes.
        self._absence_frames = 0
        if detected == self._candidate:
            self._candidate_frames += 1
        else:
            self._candidate = detected
            self._candidate_frames = 1

        if self._candidate_frames < self.confirm_frames:
            self._feedback = GestureFeedback(
                phase="recognizing",
                gesture=detected,
                candidate_frames=self._candidate_frames,
                confirm_frames=self.confirm_frames,
            )
            return None
        if self._latched_gesture == detected:
            self._feedback = GestureFeedback(
                phase="triggered",
                gesture=detected,
                candidate_frames=self.confirm_frames,
                confirm_frames=self.confirm_frames,
            )
            return None
        if self._latched_gesture is not None:
            self._feedback = GestureFeedback(
                phase="idle",
                confirm_frames=self.confirm_frames,
            )
            return None

        try:
            current_time = float(now)
        except (TypeError, ValueError):
            self._feedback = GestureFeedback(
                phase="idle",
                confirm_frames=self.confirm_frames,
            )
            return None
        if not math.isfinite(current_time):
            self._feedback = GestureFeedback(
                phase="idle",
                confirm_frames=self.confirm_frames,
            )
            return None
        if current_time - self._last_triggered_at < self.cooldown_seconds:
            self._feedback = GestureFeedback(
                phase="cooldown",
                gesture=detected,
                candidate_frames=self.confirm_frames,
                confirm_frames=self.confirm_frames,
            )
            return None

        self._latched_gesture = detected
        self._last_triggered_at = current_time
        self._feedback = GestureFeedback(
            phase="triggered",
            gesture=detected,
            candidate_frames=self.confirm_frames,
            confirm_frames=self.confirm_frames,
        )
        return detected
