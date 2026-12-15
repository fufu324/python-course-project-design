from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np

from studio.rendering import (
    AccessoryOverlayBank,
    BackgroundCompositor,
    build_hand_protection_mask,
    isolate_subjects_mask,
    scale_overlay_pose,
)
from studio.settings import AppSettings
from studio.vision import VisionResult


@dataclass(frozen=True)
class RenderOutput:
    frame: np.ndarray
    face_present: bool
    subject_present: bool
    face_count: int
    glasses_pose_count: int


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
        self._last_accessory_key: tuple[str, str] | None = None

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
            raise ValueError(f"Background asset is not loaded: {settings.background_id}") from exc
        try:
            overlay_bank = self._overlay_banks[settings.accessory_id]
        except KeyError as exc:
            raise ValueError(f"Accessory asset is not loaded: {settings.accessory_id}") from exc

        if settings.background_mode not in {"original", "replace", "blur"}:
            raise ValueError(f"Unsupported background mode: {settings.background_mode}")

        if settings.background_id != self._last_background_id:
            compositor.reset()
            self._last_background_id = settings.background_id
        accessory_key = (settings.accessory_id, settings.glasses_mode)
        if accessory_key != self._last_accessory_key:
            overlay_bank.reset()
            self._last_accessory_key = accessory_key

        multi_person = settings.glasses_mode == "multi"
        selected_faces = vision_result.faces if multi_person else vision_result.faces[:1]
        glasses_inputs = [
            (face.landmarks, face.face_transform) for face in selected_faces
        ]
        normalized_poses = overlay_bank.update(glasses_inputs, now)
        pixel_poses = [
            scale_overlay_pose(pose, self.width, self.height) for pose in normalized_poses
        ]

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
        if settings.glasses_enabled and pixel_poses:
            composed = overlay_bank.draw(composed, pixel_poses)
        subject_present = bool(
            subject_mask is not None and float(np.max(subject_mask)) >= 0.25
        )
        return RenderOutput(
            frame=composed,
            face_present=vision_result.landmarks is not None,
            subject_present=subject_present,
            face_count=len(vision_result.faces),
            glasses_pose_count=len(pixel_poses) if settings.glasses_enabled else 0,
        )
