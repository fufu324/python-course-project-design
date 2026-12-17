from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field

import numpy as np

from studio.catalog import order_accessory_ids_for_draw
from studio.rendering import (
    AccessoryOverlayBank,
    BackgroundCompositor,
    OverlayPose,
    build_hand_protection_mask,
    isolate_subjects_mask,
    scale_overlay_pose,
)
from studio.settings import (
    AppSettings,
    active_accessory_ids,
    selected_accessory_ids,
)
from studio.vision import VisionResult

MIN_CAPTURE_WIDTH = 960
MIN_CAPTURE_HEIGHT = 540
CAPTURE_ASPECT_WIDTH = 16
CAPTURE_ASPECT_HEIGHT = 9


def capture_size_for_frame(
    frame_width: int,
    frame_height: int,
    *,
    minimum_width: int = MIN_CAPTURE_WIDTH,
    minimum_height: int = MIN_CAPTURE_HEIGHT,
) -> tuple[int, int]:
    """Return the 16:9 capture size, center-cropped without going below the minimum."""
    width = int(frame_width)
    height = int(frame_height)
    if width <= 0 or height <= 0:
        raise ValueError("Camera frame dimensions must be positive")
    if minimum_width <= 0 or minimum_height <= 0:
        raise ValueError("Minimum capture dimensions must be positive")

    if width * CAPTURE_ASPECT_HEIGHT >= height * CAPTURE_ASPECT_WIDTH:
        cropped_width = height * CAPTURE_ASPECT_WIDTH / CAPTURE_ASPECT_HEIGHT
        cropped_height = float(height)
    else:
        cropped_width = float(width)
        cropped_height = width * CAPTURE_ASPECT_HEIGHT / CAPTURE_ASPECT_WIDTH

    scale = max(
        1.0,
        minimum_width / cropped_width,
        minimum_height / cropped_height,
    )
    target_width = int(round(cropped_width * scale))
    target_height = int(round(cropped_height * scale))
    return (
        max(minimum_width, target_width),
        max(minimum_height, target_height),
    )


@dataclass(frozen=True)
class RenderOutput:
    frame: np.ndarray
    face_present: bool
    subject_present: bool
    face_count: int
    glasses_pose_count: int
    normalized_poses: tuple[OverlayPose, ...] = ()
    normalized_poses_by_accessory: Mapping[str, tuple[OverlayPose, ...]] = field(
        default_factory=dict
    )


class StudioRenderer:
    """Apply M1 background, accessory, and person-range selections to vision output."""

    def __init__(
        self,
        compositors: Mapping[str, BackgroundCompositor],
        overlay_banks: Mapping[str, AccessoryOverlayBank],
        *,
        width: int,
        height: int,
    ) -> None:
        self._compositors = dict(compositors)
        self._overlay_banks = dict(overlay_banks)
        self.width = int(width)
        self.height = int(height)
        self._last_background_id: str | None = None
        self._last_selected_accessory_ids: frozenset[str] | None = None
        self._last_glasses_mode: str | None = None

    def _resolve_overlay_banks(
        self, active_ids: Sequence[str]
    ) -> dict[str, AccessoryOverlayBank]:
        resolved: dict[str, AccessoryOverlayBank] = {}
        for accessory_id in active_ids:
            try:
                resolved[accessory_id] = self._overlay_banks[accessory_id]
            except KeyError as exc:
                raise ValueError(
                    f"Accessory asset is not loaded: {accessory_id}"
                ) from exc
        return resolved

    def render(
        self,
        frame_bgr: np.ndarray,
        vision_result: VisionResult,
        settings: AppSettings,
        now: float,
    ) -> RenderOutput:
        try:
            compositor = self._compositors[settings.background_id]
        except KeyError as exc:
            raise ValueError(
                f"Background asset is not loaded: {settings.background_id}"
            ) from exc
        selected_ids = selected_accessory_ids(settings)
        active_ids = active_accessory_ids(settings)
        overlay_banks = self._resolve_overlay_banks(selected_ids)

        if settings.background_mode not in {"original", "replace", "blur"}:
            raise ValueError(f"Unsupported background mode: {settings.background_mode}")

        if settings.background_id != self._last_background_id:
            compositor.reset()
            self._last_background_id = settings.background_id

        selected_set = frozenset(selected_ids)
        if self._last_selected_accessory_ids is None:
            for bank in overlay_banks.values():
                bank.reset()
        else:
            for accessory_id in selected_set.symmetric_difference(
                self._last_selected_accessory_ids
            ):
                bank = self._overlay_banks.get(accessory_id)
                if bank is not None:
                    bank.reset()
            if settings.glasses_mode != self._last_glasses_mode:
                for bank in overlay_banks.values():
                    bank.reset()
        self._last_selected_accessory_ids = selected_set
        self._last_glasses_mode = settings.glasses_mode

        multi_person = settings.glasses_mode == "multi"
        selected_faces = vision_result.faces if multi_person else vision_result.faces[:1]
        glasses_inputs = [
            (face.landmarks, face.face_transform) for face in selected_faces
        ]
        normalized_poses_by_accessory: dict[str, tuple[OverlayPose, ...]] = {}
        for accessory_id in selected_ids:
            normalized_poses_by_accessory[accessory_id] = tuple(
                overlay_banks[accessory_id].update(
                    glasses_inputs,
                    now,
                    vision_result.selfie_mask,
                )
            )

        hand_mask = None
        if settings.background_mode != "original":
            hand_mask = build_hand_protection_mask(
                vision_result.hand_landmarks, self.width, self.height
            )
        subject_mask = isolate_subjects_mask(
            vision_result.selfie_mask,
            [face.anchor for face in selected_faces],
        )
        if settings.background_mode == "original":
            composed = frame_bgr.copy()
        else:
            composed = compositor.compose(
                frame_bgr,
                subject_mask,
                settings.background_mode,
                hand_mask=hand_mask,
            )

        if settings.glasses_enabled:
            for accessory_id in order_accessory_ids_for_draw(active_ids):
                normalized_poses = normalized_poses_by_accessory[accessory_id]
                if not normalized_poses:
                    continue
                pixel_poses = [
                    scale_overlay_pose(pose, self.width, self.height)
                    for pose in normalized_poses
                ]
                composed = overlay_banks[accessory_id].draw(composed, pixel_poses)

        subject_present = bool(
            subject_mask is not None and float(np.max(subject_mask)) >= 0.25
        )
        pose_count = sum(
            len(normalized_poses_by_accessory.get(accessory_id, ()))
            for accessory_id in active_ids
        )
        return RenderOutput(
            frame=composed,
            face_present=vision_result.landmarks is not None,
            subject_present=subject_present,
            face_count=len(vision_result.faces),
            glasses_pose_count=pose_count if settings.glasses_enabled else 0,
            normalized_poses=normalized_poses_by_accessory.get(settings.accessory_id, ()),
            normalized_poses_by_accessory=normalized_poses_by_accessory,
        )

    def render_capture(
        self,
        frame_bgr: np.ndarray,
        vision_result: VisionResult,
        settings: AppSettings,
        normalized_poses: Mapping[str, Sequence[OverlayPose]] | Sequence[OverlayPose],
    ) -> np.ndarray:
        """Recompose the current raw frame at capture size without updating tracking."""
        try:
            compositor = self._compositors[settings.background_id]
        except KeyError as exc:
            raise ValueError(
                f"Background asset is not loaded: {settings.background_id}"
            ) from exc
        active_ids = active_accessory_ids(settings)
        selected_ids = selected_accessory_ids(settings)
        overlay_banks = self._resolve_overlay_banks(selected_ids)
        if settings.background_mode not in {"original", "replace", "blur"}:
            raise ValueError(f"Unsupported background mode: {settings.background_mode}")

        if isinstance(normalized_poses, Mapping):
            poses_by_accessory = {
                accessory_id: tuple(normalized_poses.get(accessory_id, ()))
                for accessory_id in active_ids
            }
        else:
            poses_by_accessory = {accessory_id: () for accessory_id in active_ids}
            poses_by_accessory[settings.accessory_id] = tuple(normalized_poses)

        selected_faces = (
            vision_result.faces
            if settings.glasses_mode == "multi"
            else vision_result.faces[:1]
        )
        if settings.background_mode == "original":
            composed = frame_bgr.copy()
        else:
            height, width = frame_bgr.shape[:2]
            hand_mask = build_hand_protection_mask(
                vision_result.hand_landmarks, width, height
            )
            subject_mask = isolate_subjects_mask(
                vision_result.selfie_mask,
                [face.anchor for face in selected_faces],
            )
            composed = compositor.compose_snapshot(
                frame_bgr,
                subject_mask,
                settings.background_mode,
                hand_mask=hand_mask,
            )

        width = int(frame_bgr.shape[1])
        height = int(frame_bgr.shape[0])
        if settings.glasses_enabled:
            for accessory_id in order_accessory_ids_for_draw(active_ids):
                accessory_poses = poses_by_accessory.get(accessory_id, ())
                if not accessory_poses:
                    continue
                pixel_poses = [
                    scale_overlay_pose(pose, width, height)
                    for pose in accessory_poses
                ]
                composed = overlay_banks[accessory_id].draw(composed, pixel_poses)
        return composed
