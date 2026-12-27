from __future__ import annotations

import math
import unittest
from pathlib import Path

import cv2
import numpy as np

from studio.rendering import (
    AccessoryOverlay,
    AccessoryOverlayBank,
    build_hand_protection_mask,
    BackgroundCompositor,
    isolate_subject_mask,
    isolate_subjects_mask,
    OverlayPose,
    resize_cover,
    scale_overlay_pose,
)
from tests.helpers import make_test_directory, remove_test_directory


def write_test_png(path: Path, image: np.ndarray) -> bool:
    # cv2.imwrite cannot open all Windows paths, even for test fixtures.
    ok, data = cv2.imencode(".png", image)
    if not ok:
        raise ValueError("Test PNG encoding failed")
    return path.write_bytes(data.tobytes()) == data.nbytes


def make_landmarks(eye_a: tuple[float, float], eye_b: tuple[float, float]) -> np.ndarray:
    points = np.zeros((478, 3), dtype=np.float32)
    for index in (33, 133, 159, 145):
        points[index, :2] = eye_a
    for index in (362, 263, 386, 374):
        points[index, :2] = eye_b
    return points


def make_blink_landmarks(
    eye_a: tuple[float, float],
    eye_b: tuple[float, float],
    *,
    lid_drop: float = 0.0,
) -> np.ndarray:
    points = np.zeros((478, 3), dtype=np.float32)
    for center, (outer, inner, upper, lower) in (
        (eye_a, (33, 133, 159, 145)),
        (eye_b, (362, 263, 386, 374)),
    ):
        cx, cy = center
        points[outer, :2] = (cx - 0.02, cy)
        points[inner, :2] = (cx + 0.02, cy)
        points[upper, :2] = (cx, cy - 0.012 + lid_drop)
        points[lower, :2] = (cx, cy + 0.012 + lid_drop)
    return points


class RenderingTests(unittest.TestCase):
    def test_resize_cover_returns_exact_target_and_preserves_square_pixels(self) -> None:
        source = np.zeros((50, 100, 3), dtype=np.uint8)
        source[:, :, 0] = np.arange(100, dtype=np.uint8)
        result = resize_cover(source, 100, 100)
        self.assertEqual(result.shape, (100, 100, 3))
        self.assertGreater(int(result[50, 0, 0]), 15)
        self.assertLess(int(result[50, 99, 0]), 85)
        self.assertAlmostEqual(float(result[50, 99, 0]) - float(result[50, 0, 0]), 49.0, delta=5.0)

    def test_background_compositor_blends_replacement_and_foreground(self) -> None:
        width, height = 32, 20
        replacement = np.full((height, width, 3), (255, 0, 0), dtype=np.uint8)
        frame = np.full((height, width, 3), (0, 0, 255), dtype=np.uint8)
        compositor = BackgroundCompositor(replacement, width, height, smoothing_alpha=1.0, edge_feather_sigma=0.0)

        background_only = compositor.compose(frame, np.zeros((8, 8), dtype=np.float32), "replace")
        np.testing.assert_array_equal(background_only, replacement)

        compositor.reset()
        foreground_only = compositor.compose(frame, np.ones((8, 8), dtype=np.float32), "replace")
        np.testing.assert_array_equal(foreground_only, frame)

        compositor.reset()
        half = np.full((8, 8), 0.5, dtype=np.float32)
        blended = compositor.compose(frame, half, "replace")
        blue, green, red = (int(v) for v in blended[0, 0])
        self.assertIn(blue, (127, 128))
        self.assertEqual(green, 0)
        self.assertIn(red, (127, 128))

    def test_background_compositor_handles_missing_mask(self) -> None:
        width, height = 24, 16
        replacement = np.full((height, width, 3), (20, 80, 160), dtype=np.uint8)
        frame = np.full((height, width, 3), (240, 240, 240), dtype=np.uint8)
        compositor = BackgroundCompositor(replacement, width, height, edge_feather_sigma=0.0)
        np.testing.assert_array_equal(compositor.compose(frame, None, "replace"), replacement)
        blurred = compositor.compose(frame, None, "blur")
        self.assertEqual(blurred.shape, frame.shape)
        self.assertTrue(np.all(blurred == 240))

    def test_snapshot_composition_uses_source_size_without_touching_smoothed_mask(self) -> None:
        width, height = 4, 2
        source = np.zeros((4, 8, 3), dtype=np.uint8)
        source[:, :, 0] = (np.arange(8) * 20).astype(np.uint8)
        compositor = BackgroundCompositor(
            source,
            width,
            height,
            smoothing_alpha=0.5,
            edge_feather_sigma=0.0,
        )
        frame = np.full((height, width, 3), 255, dtype=np.uint8)
        compositor.compose(
            frame, np.ones((height, width), dtype=np.float32), "replace"
        )

        capture_frame = np.full((4, 8, 3), 10, dtype=np.uint8)
        snapshot = compositor.compose_snapshot(
            capture_frame,
            np.zeros((height, width), dtype=np.float32),
            "replace",
        )
        np.testing.assert_array_equal(snapshot, source)

        after = compositor.compose(
            frame, np.zeros((height, width), dtype=np.float32), "replace"
        )
        self.assertGreater(int(after[0, 0, 0]), 0)

    def test_accessory_overlay_draws_at_eye_center_and_keeps_outside_clean(self) -> None:
        temp_dir = make_test_directory()
        try:
            asset_path = temp_dir / "glasses.png"
            asset = np.zeros((50, 100, 4), dtype=np.uint8)
            asset[:, :, 2] = 255
            asset[:, :, 3] = 255
            self.assertTrue(write_test_png(asset_path, asset))

            overlay = AccessoryOverlay(asset_path, width_to_eye_distance=2.0)
            frame = np.zeros((240, 360, 3), dtype=np.uint8)
            pose = OverlayPose(100.0, 100.0, 200.0, 100.0)
            result = overlay.draw(frame, pose)

            self.assertEqual(result[100, 150, 2], 255)
            self.assertEqual(result[100, 150, 0], 0)
            self.assertTrue(np.all(result[10, 10] == 0))
            self.assertTrue(np.all(result[220, 340] == 0))
        finally:
            remove_test_directory(temp_dir)

    def test_accessory_overlay_rotates_with_eye_line(self) -> None:
        temp_dir = make_test_directory()
        try:
            asset_path = temp_dir / "glasses.png"
            asset = np.zeros((20, 100, 4), dtype=np.uint8)
            asset[:, :, 1] = 255
            asset[:, :, 3] = 255
            write_test_png(asset_path, asset)

            overlay = AccessoryOverlay(asset_path, width_to_eye_distance=1.0)
            frame = np.zeros((320, 360, 3), dtype=np.uint8)
            pose = OverlayPose(100.0, 100.0, 200.0, 200.0)
            result = overlay.draw(frame, pose)
            self.assertGreater(int(result[150, 150, 1]), 200)
            self.assertGreater(int(result[110, 110, 1]), 50)
            self.assertEqual(int(result[190, 110, 1]), 0)
        finally:
            remove_test_directory(temp_dir)

    def test_accessory_tracker_smooths_fades_and_resets_after_gap(self) -> None:
        temp_dir = make_test_directory()
        try:
            asset_path = temp_dir / "glasses.png"
            write_test_png(asset_path, np.full((10, 10, 4), 255, dtype=np.uint8))
            overlay = AccessoryOverlay(
                asset_path,
                smoothing_time_constant=0.05,
                grace_seconds=0.24,
                reset_after_seconds=0.45,
            )
            first = overlay.update(make_landmarks((0.30, 0.40), (0.50, 0.40)), now=1.00)
            self.assertIsNotNone(first)
            self.assertAlmostEqual(first.center[0], 0.40, places=5)

            second = overlay.update(make_landmarks((0.34, 0.40), (0.54, 0.40)), now=1.05)
            self.assertIsNotNone(second)
            self.assertGreater(second.center[0], 0.40)
            self.assertLess(second.center[0], 0.44)

            fading = overlay.update(None, now=1.10)
            self.assertIsNotNone(fading)
            self.assertGreater(fading.opacity, 0.0)
            self.assertLess(fading.opacity, 1.0)

            self.assertIsNone(overlay.update(None, now=1.40))
            reset_pose = overlay.update(make_landmarks((0.60, 0.40), (0.80, 0.40)), now=2.00)
            self.assertIsNotNone(reset_pose)
            self.assertAlmostEqual(reset_pose.center[0], 0.70, places=5)
        finally:
            remove_test_directory(temp_dir)

    def test_resize_cover_skips_resampling_when_size_matches(self) -> None:
        source = np.arange(4 * 6 * 3, dtype=np.uint8).reshape(4, 6, 3)
        result = resize_cover(source, 6, 4)
        np.testing.assert_array_equal(result, source)
        self.assertTrue(result.flags["C_CONTIGUOUS"])

    def test_background_compositor_does_not_keep_old_mask_ghosts(self) -> None:
        width, height = 24, 16
        replacement = np.full((height, width, 3), (255, 0, 0), dtype=np.uint8)
        frame = np.full((height, width, 3), (0, 0, 255), dtype=np.uint8)
        compositor = BackgroundCompositor(replacement, width, height, edge_feather_sigma=0.0)
        compositor.compose(frame, np.ones((height, width), dtype=np.float32), "replace")
        cleared = compositor.compose(frame, np.zeros((height, width), dtype=np.float32), "replace")
        np.testing.assert_array_equal(cleared, replacement)

    def test_normalized_pose_scales_to_pixels_for_accessory_draw(self) -> None:
        temp_dir = make_test_directory()
        try:
            asset_path = temp_dir / "glasses.png"
            asset = np.zeros((50, 100, 4), dtype=np.uint8)
            asset[:, :, 2] = 255
            asset[:, :, 3] = 255
            self.assertTrue(write_test_png(asset_path, asset))

            overlay = AccessoryOverlay(asset_path, width_to_eye_distance=2.0)
            normalized = overlay.update(make_landmarks((0.30, 0.40), (0.50, 0.40)), now=1.0)
            self.assertIsNotNone(normalized)
            pose_px = scale_overlay_pose(normalized, 360, 240)
            frame = np.zeros((240, 360, 3), dtype=np.uint8)
            result = overlay.draw(frame, pose_px)
            self.assertEqual(int(result[96, 144, 2]), 255)
            self.assertEqual(int(result[10, 10, 2]), 0)
        finally:
            remove_test_directory(temp_dir)

    def test_blinking_eyelids_do_not_move_accessory_pose(self) -> None:
        temp_dir = make_test_directory()
        try:
            asset_path = temp_dir / "glasses.png"
            write_test_png(asset_path, np.full((20, 40, 4), 255, dtype=np.uint8))
            overlay = AccessoryOverlay(asset_path)
            eye_a = (0.35, 0.42)
            eye_b = (0.55, 0.42)

            opened = overlay.update(
                make_blink_landmarks(eye_a, eye_b, lid_drop=0.0),
                now=1.0,
            )
            blinked = overlay.update(
                make_blink_landmarks(eye_a, eye_b, lid_drop=0.03),
                now=1.033,
            )
            self.assertIsNotNone(opened)
            self.assertIsNotNone(blinked)
            assert opened is not None and blinked is not None
            self.assertAlmostEqual(blinked.center[0], opened.center[0], places=7)
            self.assertAlmostEqual(blinked.center[1], opened.center[1], places=7)
            self.assertAlmostEqual(blinked.eye_distance, opened.eye_distance, places=7)

            overlay.reset()
            moved = overlay.update(
                make_blink_landmarks((0.35, 0.45), (0.55, 0.45), lid_drop=0.03),
                now=2.0,
            )
            self.assertIsNotNone(moved)
            assert moved is not None
            self.assertAlmostEqual(moved.center[1], 0.45, places=7)
        finally:
            remove_test_directory(temp_dir)

    def test_blink_scale_jitter_is_filtered_and_recovers(self) -> None:
        temp_dir = make_test_directory()
        try:
            asset_path = temp_dir / "glasses.png"
            write_test_png(asset_path, np.full((20, 40, 4), 255, dtype=np.uint8))
            overlay = AccessoryOverlay(asset_path)
            center_x = 0.45
            opened = overlay.update(
                make_landmarks((center_x - 0.10, 0.42), (center_x + 0.10, 0.42)),
                now=1.0,
            )
            self.assertIsNotNone(opened)
            assert opened is not None

            # Eye corners briefly drift inward during a blink; the lens size must not follow.
            max_deviation = 0.0
            now = 1.0
            blink_distances = (0.194, 0.188, 0.184, 0.188, 0.194, 0.20, 0.20)
            for distance in blink_distances:
                now += 1.0 / 30.0
                half = distance * 0.5
                pose = overlay.update(
                    make_landmarks((center_x - half, 0.42), (center_x + half, 0.42)),
                    now=now,
                )
                self.assertIsNotNone(pose)
                assert pose is not None
                self.assertAlmostEqual(pose.center[0], center_x, delta=0.002)
                deviation = abs(pose.eye_distance - opened.eye_distance) / opened.eye_distance
                max_deviation = max(max_deviation, deviation)
            self.assertLess(max_deviation, 0.03)

            for _ in range(30):
                now += 1.0 / 30.0
                settled = overlay.update(
                    make_landmarks((center_x - 0.10, 0.42), (center_x + 0.10, 0.42)),
                    now=now,
                )
            self.assertIsNotNone(settled)
            assert settled is not None
            self.assertAlmostEqual(
                settled.eye_distance,
                opened.eye_distance,
                delta=opened.eye_distance * 0.012,
            )
        finally:
            remove_test_directory(temp_dir)

    def test_accessory_scale_follows_sustained_approach_and_recede(self) -> None:
        temp_dir = make_test_directory()
        try:
            asset_path = temp_dir / "glasses.png"
            write_test_png(asset_path, np.full((20, 40, 4), 255, dtype=np.uint8))
            overlay = AccessoryOverlay(asset_path)
            center_x = 0.45
            now = 1.0
            pose = overlay.update(
                make_landmarks((center_x - 0.10, 0.42), (center_x + 0.10, 0.42)),
                now=now,
            )
            self.assertIsNotNone(pose)

            for step in range(1, 16):
                now += 1.0 / 30.0
                half = (0.20 + 0.10 * step / 15.0) * 0.5
                pose = overlay.update(
                    make_landmarks((center_x - half, 0.42), (center_x + half, 0.42)),
                    now=now,
                )
            self.assertIsNotNone(pose)
            assert pose is not None
            # Sustained movement should track during motion, not only after it stops.
            self.assertGreaterEqual(pose.eye_distance, 0.30 * 0.92)
            for _ in range(5):
                now += 1.0 / 30.0
                pose = overlay.update(
                    make_landmarks((center_x - 0.15, 0.42), (center_x + 0.15, 0.42)),
                    now=now,
                )
            self.assertIsNotNone(pose)
            assert pose is not None
            self.assertAlmostEqual(pose.eye_distance, 0.30, delta=0.30 * 0.03)
            for _ in range(25):
                now += 1.0 / 30.0
                pose = overlay.update(
                    make_landmarks((center_x - 0.15, 0.42), (center_x + 0.15, 0.42)),
                    now=now,
                )
            self.assertIsNotNone(pose)
            assert pose is not None
            self.assertAlmostEqual(pose.eye_distance, 0.30, delta=0.30 * 0.02)

            for step in range(1, 16):
                now += 1.0 / 30.0
                half = (0.30 - 0.14 * step / 15.0) * 0.5
                pose = overlay.update(
                    make_landmarks((center_x - half, 0.42), (center_x + half, 0.42)),
                    now=now,
                )
            self.assertIsNotNone(pose)
            assert pose is not None
            progress = (0.30 - pose.eye_distance) / (0.30 - 0.16)
            self.assertGreaterEqual(progress, 0.75)
            for _ in range(5):
                now += 1.0 / 30.0
                pose = overlay.update(
                    make_landmarks((center_x - 0.08, 0.42), (center_x + 0.08, 0.42)),
                    now=now,
                )
            self.assertIsNotNone(pose)
            assert pose is not None
            self.assertAlmostEqual(pose.eye_distance, 0.16, delta=0.16 * 0.03)
            for _ in range(25):
                now += 1.0 / 30.0
                pose = overlay.update(
                    make_landmarks((center_x - 0.08, 0.42), (center_x + 0.08, 0.42)),
                    now=now,
                )
            self.assertIsNotNone(pose)
            assert pose is not None
            self.assertAlmostEqual(pose.eye_distance, 0.16, delta=0.16 * 0.02)
        finally:
            remove_test_directory(temp_dir)

    def test_accessory_scale_follows_sustained_motion_at_target_frame_rate(self) -> None:
        temp_dir = make_test_directory()
        try:
            asset_path = temp_dir / "glasses.png"
            write_test_png(asset_path, np.full((20, 40, 4), 255, dtype=np.uint8))
            overlay = AccessoryOverlay(asset_path)
            center_x = 0.45
            now = 1.0
            pose = overlay.update(
                make_landmarks((center_x - 0.10, 0.42), (center_x + 0.10, 0.42)),
                now=now,
            )
            self.assertIsNotNone(pose)

            for step in range(1, 16):
                now += 1.0 / 15.0
                half = (0.20 + 0.10 * step / 15.0) * 0.5
                pose = overlay.update(
                    make_landmarks((center_x - half, 0.42), (center_x + half, 0.42)),
                    now=now,
                )
            assert pose is not None
            self.assertGreaterEqual(pose.eye_distance, 0.30 * 0.92)
            for _ in range(5):
                now += 1.0 / 15.0
                pose = overlay.update(
                    make_landmarks((center_x - 0.15, 0.42), (center_x + 0.15, 0.42)),
                    now=now,
                )
            assert pose is not None
            self.assertAlmostEqual(pose.eye_distance, 0.30, delta=0.30 * 0.03)

            for step in range(1, 16):
                now += 1.0 / 15.0
                half = (0.30 - 0.14 * step / 15.0) * 0.5
                pose = overlay.update(
                    make_landmarks((center_x - half, 0.42), (center_x + half, 0.42)),
                    now=now,
                )
            assert pose is not None
            progress = (0.30 - pose.eye_distance) / (0.30 - 0.16)
            self.assertGreaterEqual(progress, 0.75)
            for _ in range(5):
                now += 1.0 / 15.0
                pose = overlay.update(
                    make_landmarks((center_x - 0.08, 0.42), (center_x + 0.08, 0.42)),
                    now=now,
                )
            assert pose is not None
            self.assertAlmostEqual(pose.eye_distance, 0.16, delta=0.16 * 0.03)
        finally:
            remove_test_directory(temp_dir)

    def test_head_pose_adds_perspective_to_accessory_warp(self) -> None:
        temp_dir = make_test_directory()
        try:
            asset_path = temp_dir / "glasses.png"
            asset = np.zeros((50, 100, 4), dtype=np.uint8)
            asset[:, :, 2] = 255
            asset[:, :, 3] = 255
            self.assertTrue(write_test_png(asset_path, asset))

            overlay = AccessoryOverlay(asset_path, width_to_eye_distance=2.0)
            transform = np.eye(4, dtype=np.float32)
            yaw = 0.55
            transform[0, 2] = math.sin(yaw)
            transform[2, 2] = math.cos(yaw)
            transform[2, 3] = -50.0
            pose = overlay.update(
                make_landmarks((0.30, 0.40), (0.50, 0.40)),
                now=1.0,
                face_transform=transform,
            )
            self.assertIsNotNone(pose)
            assert pose is not None
            self.assertAlmostEqual(pose.yaw_radians, yaw, places=5)
            self.assertAlmostEqual(pose.depth_to_eye_distance, 50.0 / 6.3, places=4)

            matrix = overlay.transform_matrix(scale_overlay_pose(pose, 640, 360), 640, 360)
            self.assertGreater(abs(float(matrix[2, 0])), 1e-5)
            edge = np.array([[[0.0, 0.0]], [[50.0, 0.0]], [[100.0, 0.0]]], dtype=np.float32)
            projected = cv2.perspectiveTransform(edge, matrix).reshape(-1, 2)
            left_width = float(projected[1, 0] - projected[0, 0])
            right_width = float(projected[2, 0] - projected[1, 0])
            self.assertGreater(left_width, right_width * 1.03)
        finally:
            remove_test_directory(temp_dir)

    def test_hand_mask_covers_fingers_and_not_gaps(self) -> None:
        pixels = np.zeros((21, 2), dtype=np.float32)
        pixels[0] = (640, 500)
        pixels[1:5] = [(575, 430), (545, 400), (525, 365), (512, 330)]
        pixels[5:9] = [(600, 345), (600, 305), (600, 265), (600, 225)]
        pixels[9:13] = [(640, 335), (640, 285), (640, 240), (640, 195)]
        pixels[13:17] = [(675, 340), (680, 300), (685, 260), (688, 220)]
        pixels[17:21] = [(705, 355), (720, 325), (730, 295), (738, 265)]
        normalized = pixels / np.array([1280.0, 720.0], dtype=np.float32)
        hand = np.column_stack([normalized, np.zeros(21, dtype=np.float32)])
        mask = build_hand_protection_mask([hand], 1280, 720)
        self.assertIsNotNone(mask)
        assert mask is not None
        for x, y in ((600, 225), (640, 195), (688, 220), (738, 265), (512, 330)):
            self.assertGreater(float(mask[y, x]), 0.5)
        self.assertGreater(float(mask[380, 640]), 0.8)
        self.assertLess(float(mask[210, 620]), 0.25)

    def test_hand_mask_can_keep_fingers_when_selfie_mask_is_empty(self) -> None:
        width, height = 32, 20
        replacement = np.full((height, width, 3), (255, 0, 0), dtype=np.uint8)
        frame = np.full((height, width, 3), (0, 0, 255), dtype=np.uint8)
        hand = np.zeros((height, width), dtype=np.float32)
        hand[8:12, 10:22] = 1.0
        compositor = BackgroundCompositor(replacement, width, height, edge_feather_sigma=0.0)
        result = compositor.compose(
            frame, np.zeros((height, width), dtype=np.float32), "replace", hand_mask=hand
        )
        np.testing.assert_array_equal(result[10, 15], frame[10, 15])
        np.testing.assert_array_equal(result[2, 2], replacement[2, 2])

    def test_subject_mask_isolation_removes_background_person(self) -> None:
        mask = np.zeros((80, 120), dtype=np.float32)
        mask[12:68, 8:44] = 0.96
        mask[20:62, 72:112] = 0.84
        isolated = isolate_subject_mask(mask, 25.0, 40.0)
        self.assertIsNotNone(isolated)
        assert isolated is not None
        self.assertGreater(float(isolated[40, 25]), 0.9)
        self.assertEqual(float(isolated[40, 90]), 0.0)
        self.assertEqual(float(isolated[10, 10]), 0.0)

    def test_subject_mask_isolation_falls_back_to_largest_component(self) -> None:
        mask = np.zeros((80, 120), dtype=np.float32)
        mask[8:72, 8:60] = 0.9
        mask[28:52, 84:104] = 0.8
        isolated = isolate_subject_mask(mask)
        self.assertIsNotNone(isolated)
        assert isolated is not None
        self.assertGreater(float(isolated[40, 30]), 0.8)
        self.assertEqual(float(isolated[40, 94]), 0.0)

    def test_subject_mask_isolation_preserves_single_subject(self) -> None:
        mask = np.zeros((48, 64), dtype=np.float32)
        mask[10:38, 18:46] = np.linspace(0.2, 1.0, 28, dtype=np.float32)[None, :]
        isolated = isolate_subject_mask(mask, 30.0, 24.0)
        self.assertIsNotNone(isolated)
        assert isolated is not None
        np.testing.assert_array_equal(isolated, mask)

    def test_side_head_pose_keeps_lens_centers_on_detected_eyes(self) -> None:
        temp_dir = make_test_directory()
        try:
            asset_path = temp_dir / "glasses.png"
            asset = np.zeros((50, 100, 4), dtype=np.uint8)
            asset[:, :, 3] = 255
            write_test_png(asset_path, asset)

            overlay = AccessoryOverlay(asset_path, width_to_eye_distance=2.0)
            pose = OverlayPose(
                200.0,
                180.0,
                300.0,
                180.0,
                yaw_radians=0.60,
                pitch_radians=0.12,
                depth_to_eye_distance=8.0,
            )
            matrix = overlay.transform_matrix(pose, 640, 360)
            anchors = np.array([[[25.0, 25.0]], [[75.0, 25.0]]], dtype=np.float32)
            projected = cv2.perspectiveTransform(anchors, matrix).reshape(-1, 2)
            self.assertAlmostEqual(float(projected[0, 0]), 200.0, places=3)
            self.assertAlmostEqual(float(projected[0, 1]), 180.0, places=3)
            self.assertAlmostEqual(float(projected[1, 0]), 300.0, places=3)
            self.assertAlmostEqual(float(projected[1, 1]), 180.0, places=3)
            bridge = np.array([[[50.0, 25.0]]], dtype=np.float32)
            bridge_projected = cv2.perspectiveTransform(bridge, matrix).reshape(-1, 2)
            self.assertGreater(abs(float(bridge_projected[0, 0]) - 250.0), 0.5)
            corners = np.array(
                [[[0.0, 0.0]], [[100.0, 0.0]], [[100.0, 50.0]], [[0.0, 50.0]]],
                dtype=np.float32,
            )
            projected_corners = cv2.perspectiveTransform(corners, matrix).reshape(-1, 2)
            overall_width = float(projected_corners[:, 0].max() - projected_corners[:, 0].min())
            self.assertGreater(overall_width, 195.0)
            self.assertLess(overall_width, 215.0)
        finally:
            remove_test_directory(temp_dir)

    def test_accessory_tracker_reacts_quickly_to_large_motion(self) -> None:
        temp_dir = make_test_directory()
        try:
            asset_path = temp_dir / "glasses.png"
            write_test_png(asset_path, np.full((10, 10, 4), 255, dtype=np.uint8))
            overlay = AccessoryOverlay(
                asset_path,
                smoothing_time_constant=0.03,
            )
            first = overlay.update(make_landmarks((0.25, 0.40), (0.35, 0.40)), now=1.0)
            second = overlay.update(make_landmarks((0.35, 0.40), (0.45, 0.40)), now=1.033)
            self.assertIsNotNone(first)
            self.assertIsNotNone(second)
            assert first is not None and second is not None
            self.assertGreater(second.center[0], first.center[0] + 0.045)
        finally:
            remove_test_directory(temp_dir)

    def test_subject_mask_isolation_keeps_all_anchored_people(self) -> None:
        mask = np.zeros((80, 120), dtype=np.float32)
        mask[12:68, 8:30] = 0.95
        mask[18:64, 44:66] = 0.90
        mask[20:60, 86:108] = 0.80
        isolated = isolate_subjects_mask(mask, [(20.0, 40.0), (55.0, 40.0)])
        self.assertIsNotNone(isolated)
        assert isolated is not None
        self.assertGreater(float(isolated[40, 20]), 0.9)
        self.assertGreater(float(isolated[40, 55]), 0.85)
        self.assertEqual(float(isolated[40, 97]), 0.0)

    def test_accessory_decoration_layer_draws_behind_frame_and_follows_pose(self) -> None:
        temp_dir = make_test_directory()
        try:
            main_path = temp_dir / "frame.png"
            decoration_path = temp_dir / "decoration.png"
            frame_asset = np.zeros((50, 100, 4), dtype=np.uint8)
            frame_asset[20:30, 30:70] = (255, 0, 0, 255)
            write_test_png(main_path, frame_asset)
            decoration_asset = np.zeros((140, 140, 4), dtype=np.uint8)
            decoration_asset[55:85, 30:110] = (0, 255, 0, 255)
            write_test_png(decoration_path, decoration_asset)

            overlay = AccessoryOverlay(
                main_path,
                width_to_eye_distance=2.0,
                decoration_path=decoration_path,
                decoration_width_to_eye_distance=3.0,
                shadow_opacity=0.0,
            )
            frame = np.zeros((300, 400, 3), dtype=np.uint8)
            pose = OverlayPose(150.0, 150.0, 250.0, 150.0)

            result = overlay.draw(frame, pose)

            self.assertGreater(int(result[125, 200, 1]), 200)
            self.assertGreater(int(result[150, 200, 0]), 200)
            self.assertEqual(int(result[10, 10].sum()), 0)
        finally:
            remove_test_directory(temp_dir)

    def test_decoration_layer_shares_head_pose_perspective(self) -> None:
        temp_dir = make_test_directory()
        try:
            main_path = temp_dir / "frame.png"
            decoration_path = temp_dir / "decoration.png"
            write_test_png(main_path, np.zeros((20, 40, 4), dtype=np.uint8))
            write_test_png(
                decoration_path,
                np.full((140, 140, 4), 255, dtype=np.uint8),
            )
            overlay = AccessoryOverlay(
                main_path,
                decoration_path=decoration_path,
                decoration_width_to_eye_distance=3.0,
            )
            edge = np.array(
                [[[0.0, 0.0]], [[70.0, 0.0]], [[140.0, 0.0]]],
                dtype=np.float32,
            )

            front = overlay.decoration_transform_matrix(
                OverlayPose(200.0, 180.0, 300.0, 180.0), 640, 360
            )
            side = overlay.decoration_transform_matrix(
                OverlayPose(
                    200.0,
                    180.0,
                    300.0,
                    180.0,
                    yaw_radians=0.58,
                    pitch_radians=0.08,
                ),
                640,
                360,
            )
            assert front is not None and side is not None
            front_points = cv2.perspectiveTransform(edge, front).reshape(-1, 2)
            side_points = cv2.perspectiveTransform(edge, side).reshape(-1, 2)
            front_left = float(front_points[1, 0] - front_points[0, 0])
            front_right = float(front_points[2, 0] - front_points[1, 0])
            side_left = float(side_points[1, 0] - side_points[0, 0])
            side_right = float(side_points[2, 0] - side_points[1, 0])
            self.assertAlmostEqual(front_left, front_right, delta=1e-3)
            self.assertGreater(side_left, side_right * 1.03)
        finally:
            remove_test_directory(temp_dir)

    def test_decoration_scale_tracks_approach_and_capture_resolution(self) -> None:
        temp_dir = make_test_directory()
        try:
            main_path = temp_dir / "frame.png"
            decoration_path = temp_dir / "decoration.png"
            write_test_png(main_path, np.zeros((20, 40, 4), dtype=np.uint8))
            write_test_png(
                decoration_path,
                np.full((140, 140, 4), 255, dtype=np.uint8),
            )
            overlay = AccessoryOverlay(
                main_path,
                width_to_eye_distance=2.0,
                decoration_path=decoration_path,
                decoration_width_to_eye_distance=2.0,
            )
            edge = np.array(
                [[[0.0, 0.0]], [[140.0, 0.0]]], dtype=np.float32
            )

            far_pose = OverlayPose(270.0, 300.0, 330.0, 300.0)
            near_pose = OverlayPose(240.0, 300.0, 360.0, 300.0)
            far_matrix = overlay.decoration_transform_matrix(far_pose, 600, 600)
            near_matrix = overlay.decoration_transform_matrix(near_pose, 600, 600)
            capture_matrix = overlay.decoration_transform_matrix(
                scale_overlay_pose(near_pose, 2.0, 2.0), 1200, 1200
            )
            assert far_matrix is not None
            assert near_matrix is not None
            assert capture_matrix is not None
            far_points = cv2.perspectiveTransform(edge, far_matrix).reshape(-1, 2)
            near_points = cv2.perspectiveTransform(edge, near_matrix).reshape(-1, 2)
            capture_points = cv2.perspectiveTransform(edge, capture_matrix).reshape(-1, 2)
            far_width = float(far_points[1, 0] - far_points[0, 0])
            near_width = float(near_points[1, 0] - near_points[0, 0])
            capture_width = float(capture_points[1, 0] - capture_points[0, 0])
            self.assertAlmostEqual(near_width / far_width, 2.0, delta=0.01)
            self.assertAlmostEqual(capture_width / near_width, 2.0, delta=0.01)
        finally:
            remove_test_directory(temp_dir)

    def test_overlay_bank_keeps_identity_when_face_order_changes(self) -> None:
        temp_dir = make_test_directory()
        try:
            asset_path = temp_dir / "glasses.png"
            write_test_png(asset_path, np.full((20, 40, 4), 255, dtype=np.uint8))
            bank = AccessoryOverlayBank(
                asset_path,
                max_wearers=2,
                overlay_options={"width_to_eye_distance": 2.0},
            )
            left = make_landmarks((0.20, 0.40), (0.32, 0.40))
            right = make_landmarks((0.70, 0.40), (0.82, 0.40))
            first = bank.update([(left, None), (right, None)], now=1.0)
            shifted_left = make_landmarks((0.22, 0.40), (0.34, 0.40))
            shifted_right = make_landmarks((0.72, 0.40), (0.84, 0.40))
            second = bank.update([(shifted_right, None), (shifted_left, None)], now=1.033)
            self.assertEqual(len(first), 2)
            self.assertEqual(len(second), 2)
            self.assertLess(first[0].center[0], first[1].center[0])
            self.assertLess(second[0].center[0], second[1].center[0])
            self.assertAlmostEqual(second[0].center[0], 0.28, delta=0.006)
            self.assertAlmostEqual(second[1].center[0], 0.78, delta=0.006)
        finally:
            remove_test_directory(temp_dir)


if __name__ == "__main__":
    unittest.main()
