from __future__ import annotations

import math
import unittest

import cv2
import numpy as np

from studio.catalog import get_accessory
from studio.m1_renderer import StudioRenderer
from studio.rendering import (
    MASK_FALLBACK_HEAD_WIDTH_EYE_RATIO,
    MASK_FALLBACK_TOP_OVERLAP,
    AccessoryOverlay,
    AccessoryOverlayBank,
    HeadMaskAnchor,
    OverlayPose,
    BackgroundCompositor,
    estimate_head_mask_anchor,
)
from studio.settings import AppSettings
from studio.vision import DetectedFace, VisionResult


def make_landmarks(
    left_eye: tuple[float, float],
    right_eye: tuple[float, float],
) -> np.ndarray:
    landmarks = np.zeros((478, 3), dtype=np.float32)
    for index in (33, 133):
        landmarks[index, :2] = left_eye
    for index in (362, 263):
        landmarks[index, :2] = right_eye
    return landmarks


def make_person_mask(
    width: int = 320,
    height: int = 180,
    heads: tuple[tuple[float, float, float], ...] = ((0.5, 0.20, 0.20),),
) -> np.ndarray:
    """Build a clean person mask; each head is (center_x, top_y, head_width)."""
    mask = np.zeros((height, width), dtype=np.float32)
    for center_x_norm, top_y_norm, head_width_norm in heads:
        center_x = int(round(center_x_norm * width))
        top_y = int(round(top_y_norm * height))
        head_width = max(6, int(round(head_width_norm * width)))
        half_width = head_width // 2
        cap_height = max(4, head_width // 8)
        cv2.ellipse(
            mask,
            (center_x, top_y + cap_height),
            (half_width, cap_height),
            0,
            0,
            360,
            1.0,
            thickness=-1,
        )
        cv2.rectangle(
            mask,
            (center_x - half_width, top_y + cap_height),
            (center_x + half_width, min(height - 1, top_y + int(height * 0.8))),
            1.0,
            thickness=-1,
        )
    return mask


class HeadMaskAnchorTests(unittest.TestCase):
    def test_mask_anchor_finds_head_top_center_and_width(self) -> None:
        mask = make_person_mask(heads=((0.50, 0.20, 0.20),))

        anchor = estimate_head_mask_anchor(
            mask,
            (0.50, 0.65),
            last_eye_distance=0.08,
        )

        self.assertIsNotNone(anchor)
        assert anchor is not None
        self.assertAlmostEqual(anchor.center_x, 0.50, delta=0.02)
        self.assertAlmostEqual(anchor.top_y, 0.20, delta=0.02)
        self.assertAlmostEqual(anchor.head_width, 0.20, delta=0.03)
        self.assertAlmostEqual(anchor.frame_aspect, 320.0 / 180.0, places=3)

    def test_mask_anchor_uses_the_tracked_person_component(self) -> None:
        mask = make_person_mask(
            heads=((0.20, 0.26, 0.14), (0.80, 0.20, 0.18))
        )

        left = estimate_head_mask_anchor(mask, (0.20, 0.65), last_eye_distance=0.06)
        right = estimate_head_mask_anchor(mask, (0.80, 0.65), last_eye_distance=0.08)

        self.assertIsNotNone(left)
        self.assertIsNotNone(right)
        assert left is not None and right is not None
        self.assertAlmostEqual(left.center_x, 0.20, delta=0.03)
        self.assertAlmostEqual(right.center_x, 0.80, delta=0.03)
        self.assertGreater(left.top_y, right.top_y)

    def test_mask_anchor_rejects_missing_or_unrelated_masks(self) -> None:
        self.assertIsNone(estimate_head_mask_anchor(None, (0.5, 0.5)))
        self.assertIsNone(
            estimate_head_mask_anchor(np.zeros((180, 320), dtype=np.float32), (0.5, 0.5))
        )
        mask = make_person_mask(heads=((0.15, 0.20, 0.10),))
        self.assertIsNone(estimate_head_mask_anchor(mask, (0.90, 0.50)))


class HatTwoDProjectionTests(unittest.TestCase):
    def setUp(self) -> None:
        self.beret = get_accessory("beret")
        self.overlay = AccessoryOverlay(
            self.beret.path, **self.beret.overlay_options()
        )

    def project_center(
        self,
        overlay: AccessoryOverlay,
        pose: OverlayPose,
        frame_width: int = 640,
        frame_height: int = 360,
    ) -> np.ndarray:
        matrix = overlay.transform_matrix(pose, frame_width, frame_height)
        center = np.array(
            [
                overlay.visible_center_x if overlay.is_hat_overlay else overlay.image_width * 0.5,
                overlay.visible_center_y if overlay.is_hat_overlay else overlay.image_height * 0.5,
                1.0,
            ],
            dtype=np.float64,
        )
        projected = matrix @ center
        return projected[:2] / projected[2]

    def project_corners(
        self,
        overlay: AccessoryOverlay,
        pose: OverlayPose,
    ) -> np.ndarray:
        matrix = overlay.transform_matrix(pose, 640, 360)
        corners = np.array(
            [
                [0.0, 0.0, 1.0],
                [overlay.image_width, 0.0, 1.0],
                [overlay.image_width, overlay.image_height, 1.0],
                [0.0, overlay.image_height, 1.0],
            ],
            dtype=np.float64,
        )
        projected = (matrix @ corners.T).T
        return projected[:, :2] / projected[:, 2:3]

    def test_catalog_marks_hats_for_two_d_projection(self) -> None:
        options = self.beret.overlay_options()
        self.assertEqual(options["category"], "hat")
        self.assertTrue(self.overlay.is_hat_overlay)
        self.assertGreater(self.overlay.visible_center_y, 0.0)
        self.assertGreater(self.overlay.hat_half_height_eye_ratio, 0.0)

        glasses = get_accessory("round")
        glasses_overlay = AccessoryOverlay(
            glasses.path, **glasses.overlay_options()
        )
        self.assertEqual(glasses.overlay_options()["category"], "glasses")
        self.assertFalse(glasses_overlay.is_hat_overlay)

    def test_looking_up_keeps_hat_supported_with_mild_foreshortening(self) -> None:
        front_pose = OverlayPose(288.0, 180.0, 352.0, 180.0)
        up_pose = OverlayPose(
            288.0, 180.0, 352.0, 180.0, pitch_radians=0.70
        )

        front_center = self.project_center(self.overlay, front_pose)
        up_center = self.project_center(self.overlay, up_pose)
        front_above_eyes = 180.0 - float(front_center[1])
        up_above_eyes = 180.0 - float(up_center[1])

        self.assertAlmostEqual(
            front_above_eyes, -self.beret.offset_y_eye_ratio * 64.0, delta=1.0
        )
        self.assertLess(up_above_eyes, front_above_eyes)
        self.assertGreater(up_above_eyes, front_above_eyes * 0.93)

        front_corners = self.project_corners(self.overlay, front_pose)
        up_corners = self.project_corners(self.overlay, up_pose)
        front_span = float(np.ptp(front_corners[:, 1]))
        up_span = float(np.ptp(up_corners[:, 1]))
        self.assertLess(up_span, front_span)
        self.assertGreater(up_span, front_span * 0.95)

    def test_hat_offset_rotates_with_head_roll_while_glasses_stay_screen_anchored(
        self,
    ) -> None:
        eye_center = np.array([320.0, 180.0])
        angle = math.radians(45.0)
        direction = np.array([math.cos(angle), math.sin(angle)])
        half_span = 32.0 * direction
        pose = OverlayPose(
            float(eye_center[0] - half_span[0]),
            float(eye_center[1] - half_span[1]),
            float(eye_center[0] + half_span[0]),
            float(eye_center[1] + half_span[1]),
        )

        hat_center = self.project_center(self.overlay, pose)
        upward = np.array([math.sin(angle), -math.cos(angle)])
        expected_hat = eye_center + (
            -self.beret.offset_y_eye_ratio * 64.0 * upward
        )
        np.testing.assert_allclose(hat_center, expected_hat, atol=2.0)

        glasses = get_accessory("round")
        glasses_overlay = AccessoryOverlay(
            glasses.path, **glasses.overlay_options()
        )
        glasses_center = self.project_center(glasses_overlay, pose)
        expected_glasses = eye_center + np.array(
            [0.0, glasses.offset_y_eye_ratio * 64.0]
        )
        np.testing.assert_allclose(glasses_center, expected_glasses, atol=2.0)

    def test_side_turn_shifts_hat_toward_crown_without_perspective_warp(self) -> None:
        eye_center = np.array([320.0, 180.0])
        front_pose = OverlayPose(288.0, 180.0, 352.0, 180.0)
        left_pose = OverlayPose(
            288.0, 180.0, 352.0, 180.0, yaw_radians=-0.55, pitch_radians=-0.20
        )
        right_pose = OverlayPose(
            288.0, 180.0, 352.0, 180.0, yaw_radians=0.55, pitch_radians=0.20
        )
        front_center = self.project_center(self.overlay, front_pose)
        left_center = self.project_center(self.overlay, left_pose)
        right_center = self.project_center(self.overlay, right_pose)
        self.assertGreater(left_center[0], front_center[0] + 25.0)
        self.assertLess(right_center[0], front_center[0] - 25.0)

        front_corners = self.project_corners(self.overlay, front_pose)
        left_corners = self.project_corners(self.overlay, left_pose)
        front_width = float(np.linalg.norm(front_corners[1] - front_corners[0]))
        left_width = float(np.linalg.norm(left_corners[1] - left_corners[0]))
        self.assertGreater(left_width, front_width * 0.96)
        horizontal_side = left_corners[1] - left_corners[0]
        vertical_side = left_corners[3] - left_corners[0]
        self.assertAlmostEqual(
            float(np.dot(horizontal_side, vertical_side)) / (left_width * left_width),
            0.0,
            delta=0.015,
        )


class HatMaskFallbackTests(unittest.TestCase):
    def setUp(self) -> None:
        self.beret = get_accessory("beret")
        self.mask = make_person_mask(heads=((0.50, 0.20, 0.20),))

    def make_bank(
        self,
        option=None,
        *,
        max_wearers: int = 4,
    ) -> AccessoryOverlayBank:
        selected = option or self.beret
        return AccessoryOverlayBank(
            selected.path,
            max_wearers=max_wearers,
            overlay_options=selected.overlay_options(),
        )

    def test_mask_anchor_pose_places_hat_bottom_on_the_head_top(self) -> None:
        overlay = AccessoryOverlay(
            self.beret.path, **self.beret.overlay_options()
        )
        anchor = HeadMaskAnchor(
            center_x=0.50,
            top_y=0.20,
            head_width=0.20,
            frame_aspect=320.0 / 180.0,
        )

        pose = overlay.update_from_mask_anchor(anchor, now=1.0)

        self.assertIsNotNone(pose)
        assert pose is not None
        expected_distance = 0.20 / MASK_FALLBACK_HEAD_WIDTH_EYE_RATIO
        self.assertAlmostEqual(pose.eye_distance, expected_distance, places=5)
        self.assertAlmostEqual(pose.center[0], 0.50, places=5)
        bottom_above_eyes = (
            -self.beret.offset_y_eye_ratio - overlay.hat_half_height_eye_ratio
        )
        bottom_y = (
            pose.center[1]
            - bottom_above_eyes * pose.eye_distance * anchor.frame_aspect
        )
        expected_bottom_y = anchor.top_y + (
            MASK_FALLBACK_TOP_OVERLAP * expected_distance * anchor.frame_aspect
        )
        self.assertAlmostEqual(bottom_y, expected_bottom_y, delta=0.005)

    def test_hat_persists_beyond_grace_while_mask_is_present(self) -> None:
        bank = self.make_bank()
        face = make_landmarks((0.45, 0.55), (0.55, 0.55))
        self.assertEqual(
            len(bank.update([(face, None)], now=1.0, selfie_mask=self.mask)), 1
        )

        for now in (1.033, 1.1, 1.3, 1.6):
            poses = bank.update([], now=now, selfie_mask=self.mask)
            self.assertEqual(len(poses), 1, now)
            self.assertGreater(poses[0].opacity, 0.99)
        self.assertAlmostEqual(poses[0].center[0], 0.50, delta=0.02)

        fading = bank.update([], now=1.7, selfie_mask=None)
        self.assertEqual(len(fading), 1)
        self.assertLess(fading[0].opacity, 0.9)
        self.assertEqual(bank.update([], now=1.9, selfie_mask=None), ())

    def test_glasses_keep_existing_grace_and_do_not_use_mask_fallback(self) -> None:
        glasses = get_accessory("round")
        bank = self.make_bank(glasses)
        face = make_landmarks((0.45, 0.55), (0.55, 0.55))
        self.assertEqual(
            len(bank.update([(face, None)], now=1.0, selfie_mask=self.mask)), 1
        )

        self.assertEqual(
            len(bank.update([], now=1.1, selfie_mask=self.mask)), 1
        )
        self.assertEqual(
            bank.update([], now=1.3, selfie_mask=self.mask), ()
        )

    def test_multi_person_mask_fallback_never_duplicates_a_hat(self) -> None:
        bank = self.make_bank(max_wearers=2)
        left = make_landmarks((0.16, 0.55), (0.24, 0.55))
        right = make_landmarks((0.75, 0.55), (0.85, 0.55))
        self.assertEqual(
            len(bank.update([(left, None), (right, None)], now=1.0)), 2
        )

        two_people = make_person_mask(
            heads=((0.20, 0.20, 0.14), (0.80, 0.20, 0.18))
        )
        bank.update([], now=1.033, selfie_mask=two_people)
        poses = bank.update([], now=1.3, selfie_mask=two_people)
        self.assertEqual(len(poses), 1)

    def test_multi_person_mask_fallback_skips_a_slot_without_mask_support(self) -> None:
        bank = self.make_bank(max_wearers=2)
        left = make_landmarks((0.16, 0.55), (0.24, 0.55))
        right = make_landmarks((0.75, 0.55), (0.85, 0.55))
        self.assertEqual(
            len(bank.update([(left, None), (right, None)], now=1.0)), 2
        )

        only_left_person = make_person_mask(heads=((0.20, 0.20, 0.14),))
        bank.update([], now=1.033, selfie_mask=only_left_person)
        poses = bank.update([], now=1.3, selfie_mask=only_left_person)
        self.assertEqual(len(poses), 1)
        self.assertAlmostEqual(poses[0].center[0], 0.20, delta=0.06)


class RendererHatMaskFallbackIntegrationTests(unittest.TestCase):
    def test_renderer_forwards_selfie_mask_to_hat_bank(self) -> None:
        option = get_accessory("beret")
        bank = AccessoryOverlayBank(
            option.path,
            max_wearers=2,
            overlay_options=option.overlay_options(),
        )
        face = make_landmarks((0.45, 0.55), (0.55, 0.55))

        compositor = BackgroundCompositor(
            np.zeros((180, 320, 3), dtype=np.uint8), 320, 180
        )
        renderer = StudioRenderer(
            {"studio_room": compositor},
            {"beret": bank},
            width=320,
            height=180,
        )
        frame = np.zeros((180, 320, 3), dtype=np.uint8)
        mask = make_person_mask()
        initial_result = VisionResult(
            landmarks=face,
            selfie_mask=mask,
            faces=(DetectedFace(face, None, (160.0, 99.0)),),
        )
        dropped_result = VisionResult(
            landmarks=None,
            selfie_mask=mask,
            faces=(),
        )
        settings = AppSettings(
            background_mode="original",
            accessory_id="beret",
            glasses_enabled=True,
        )

        initial = renderer.render(frame, initial_result, settings, now=1.0)
        self.assertEqual(initial.glasses_pose_count, 1)
        output = renderer.render(frame, dropped_result, settings, now=1.1)

        self.assertEqual(output.glasses_pose_count, 1)
        self.assertEqual(len(output.normalized_poses), 1)
        self.assertGreater(output.normalized_poses[0].opacity, 0.99)


class AccessoryOverlayBankDuplicateTests(unittest.TestCase):
    def setUp(self) -> None:
        option = get_accessory("beret")
        self.bank = AccessoryOverlayBank(
            option.path,
            max_wearers=2,
            overlay_options=option.overlay_options(),
        )

    def test_duplicate_observations_for_one_face_use_one_slot(self) -> None:
        face = make_landmarks((0.42, 0.50), (0.58, 0.50))

        first = self.bank.update([(face, None), (face.copy(), None)], now=1.0)
        repeated = self.bank.update(
            [(face.copy(), None), (face.copy(), None)],
            now=1.033,
        )

        self.assertEqual(len(first), 1)
        self.assertEqual(len(repeated), 1)
        self.assertAlmostEqual(repeated[0].center[0], 0.50, places=4)

    def test_two_distinct_faces_still_use_two_slots(self) -> None:
        left = make_landmarks((0.16, 0.55), (0.24, 0.55))
        right = make_landmarks((0.75, 0.55), (0.85, 0.55))

        poses = self.bank.update([(left, None), (right, None)], now=1.0)

        self.assertEqual(len(poses), 2)
        self.assertLess(poses[0].center[0], poses[1].center[0])


if __name__ == "__main__":
    unittest.main()


