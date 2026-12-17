from __future__ import annotations

import unittest
from dataclasses import replace

import numpy as np

from studio.catalog import get_accessory
from studio.camera import CameraError
from studio.m1_app import describe_failure
from studio.m1_renderer import StudioRenderer, capture_size_for_frame
from studio.photos import PhotoSaveError
from studio.rendering import (
    AccessoryOverlayBank,
    BackgroundCompositor,
    OverlayPose,
)
from studio.settings import AppSettings
from studio.vision import DetectedFace, VisionResult


class StubOverlayBank:
    def __init__(self) -> None:
        self.reset_calls = 0
        self.seen_face_counts: list[int] = []
        self.draw_calls = 0
        self.update_calls = 0
        self.last_draw_shape: tuple[int, ...] | None = None
        self.last_draw_poses: tuple[OverlayPose, ...] = ()
        self.poses: tuple[OverlayPose, ...] = (
            OverlayPose(0.3, 0.4, 0.5, 0.4),
        )

    def reset(self) -> None:
        self.reset_calls += 1

    def update(self, faces, _now, selfie_mask=None):
        self.update_calls += 1
        self.seen_face_counts.append(len(faces))
        return self.poses

    def draw(self, frame_bgr, poses):
        self.draw_calls += 1
        self.last_draw_shape = frame_bgr.shape
        self.last_draw_poses = tuple(poses)
        return frame_bgr


class RecordingOverlayBank(StubOverlayBank):
    def __init__(self, name: str, draw_order: list[str]) -> None:
        super().__init__()
        self.name = name
        self.draw_order = draw_order

    def draw(self, frame_bgr, poses):
        self.draw_order.append(self.name)
        return super().draw(frame_bgr, poses)


def make_face(center: float) -> DetectedFace:
    landmarks = np.zeros((478, 3), dtype=np.float32)
    landmarks[:, 0] = np.linspace(center - 0.05, center + 0.05, 478)
    landmarks[:, 1] = 0.4
    return DetectedFace(landmarks, None, (center * 32.0, 8.0))


class RendererSelectionTests(unittest.TestCase):
    def setUp(self) -> None:
        self.width = 32
        self.height = 20
        background_a = np.full((self.height, self.width, 3), (10, 20, 30), dtype=np.uint8)
        background_b = np.full((self.height, self.width, 3), (200, 100, 50), dtype=np.uint8)
        self.compositors = {
            "a": BackgroundCompositor(
                background_a,
                self.width,
                self.height,
                smoothing_alpha=1.0,
                edge_feather_sigma=0.0,
            ),
            "b": BackgroundCompositor(
                background_b,
                self.width,
                self.height,
                smoothing_alpha=1.0,
                edge_feather_sigma=0.0,
            ),
        }
        self.bank = StubOverlayBank()
        self.renderer = StudioRenderer(
            self.compositors,
            {"glasses": self.bank},
            width=self.width,
            height=self.height,
        )
        self.frame = np.full((self.height, self.width, 3), (0, 0, 255), dtype=np.uint8)
        self.faces = (make_face(0.3), make_face(0.7))
        self.vision = VisionResult(
            landmarks=self.faces[0].landmarks,
            selfie_mask=np.zeros((self.height, self.width), dtype=np.float32),
            faces=self.faces,
        )

    def test_background_selection_switches_compositor_output(self) -> None:
        settings_a = AppSettings(background_id="a", accessory_id="glasses")
        output_a = self.renderer.render(self.frame, self.vision, settings_a, now=1.0)
        self.assertEqual(tuple(int(value) for value in output_a.frame[0, 0]), (10, 20, 30))

        settings_b = AppSettings(background_id="b", accessory_id="glasses")
        output_b = self.renderer.render(self.frame, self.vision, settings_b, now=1.1)
        self.assertEqual(tuple(int(value) for value in output_b.frame[0, 0]), (200, 100, 50))

    def test_single_mode_uses_primary_face_and_multi_mode_uses_all_faces(self) -> None:
        single = AppSettings(
            background_id="a",
            accessory_id="glasses",
            glasses_mode="single",
            glasses_enabled=True,
        )
        result_single = self.renderer.render(self.frame, self.vision, single, now=1.0)
        self.assertEqual(self.bank.seen_face_counts[-1], 1)
        self.assertEqual(result_single.face_count, 2)
        self.assertEqual(result_single.glasses_pose_count, 1)
        self.assertEqual(self.bank.draw_calls, 1)

        multi = AppSettings(
            background_id="a",
            accessory_id="glasses",
            glasses_mode="multi",
            glasses_enabled=True,
        )
        result_multi = self.renderer.render(self.frame, self.vision, multi, now=1.1)
        self.assertEqual(self.bank.seen_face_counts[-1], 2)
        self.assertEqual(result_multi.face_count, 2)
        self.assertEqual(self.bank.draw_calls, 2)
        self.assertGreaterEqual(self.bank.reset_calls, 2)

    def test_disabling_glasses_skips_overlay_draw(self) -> None:
        settings = AppSettings(
            background_id="a",
            accessory_id="glasses",
            glasses_enabled=False,
        )
        self.renderer.render(self.frame, self.vision, settings, now=1.0)
        self.assertEqual(self.bank.draw_calls, 0)
        self.assertEqual(self.bank.seen_face_counts[-1], 1)

    def test_unknown_asset_ids_raise_clear_errors(self) -> None:
        with self.assertRaises(ValueError):
            self.renderer.render(
                self.frame,
                self.vision,
                AppSettings(background_id="missing", accessory_id="glasses"),
                now=1.0,
            )
        with self.assertRaises(ValueError):
            self.renderer.render(
                self.frame,
                self.vision,
                AppSettings(background_id="a", accessory_id="missing"),
                now=1.0,
            )


    def test_ar_toggle_hides_frame_and_cat_stickers_together(self) -> None:
        width, height = 640, 360
        frame = np.full((height, width, 3), (180, 200, 220), dtype=np.uint8)
        compositor = BackgroundCompositor(
            np.zeros((height, width, 3), dtype=np.uint8), width, height
        )
        option = get_accessory("cat_eye")
        bank = AccessoryOverlayBank(
            option.path,
            max_wearers=2,
            overlay_options=option.overlay_options(),
        )
        renderer = StudioRenderer(
            {"bg": compositor}, {"cat": bank}, width=width, height=height
        )
        landmarks = np.zeros((478, 3), dtype=np.float32)
        for index in (33, 133):
            landmarks[index, :2] = (0.375, 0.47)
        for index in (362, 263):
            landmarks[index, :2] = (0.50, 0.47)
        face = DetectedFace(landmarks, None, (320.0, 180.0))
        vision = VisionResult(
            landmarks=landmarks,
            selfie_mask=np.zeros((height, width), dtype=np.float32),
            faces=(face,),
        )
        base = dict(
            background_mode="original",
            background_id="bg",
            accessory_id="cat",
        )

        enabled = renderer.render(
            frame, vision, AppSettings(**base, glasses_enabled=True), now=1.0
        )
        changed = np.any(enabled.frame != frame, axis=2)
        self.assertGreater(int(changed[80:140].sum()), 100)
        self.assertGreater(int(changed[145:205].sum()), 100)

        disabled = renderer.render(
            frame, vision, AppSettings(**base, glasses_enabled=False), now=1.1
        )
        np.testing.assert_array_equal(disabled.frame, frame)
        self.assertEqual(disabled.glasses_pose_count, 0)

    def test_capture_uses_target_resolution_and_reuses_preview_poses(self) -> None:
        settings = AppSettings(
            background_id="a",
            accessory_id="glasses",
            glasses_enabled=True,
        )
        preview = self.renderer.render(self.frame, self.vision, settings, now=1.0)
        capture_frame = np.full((40, 64, 3), (7, 8, 9), dtype=np.uint8)
        update_calls = self.bank.update_calls

        captured = self.renderer.render_capture(
            capture_frame, self.vision, settings, preview.normalized_poses
        )

        self.assertEqual(captured.shape, (40, 64, 3))
        self.assertEqual(self.bank.update_calls, update_calls)
        self.assertEqual(self.bank.last_draw_shape, (40, 64, 3))
        self.assertEqual(len(self.bank.last_draw_poses), 1)
        self.assertAlmostEqual(self.bank.last_draw_poses[0].eye_a_x, 0.3 * 64)
        self.assertAlmostEqual(self.bank.last_draw_poses[0].eye_a_y, 0.4 * 40)
        self.assertAlmostEqual(self.bank.last_draw_poses[0].eye_b_x, 0.5 * 64)


class CaptureSizeTests(unittest.TestCase):
    def test_uses_camera_resolution_and_center_crops_to_16_9(self) -> None:
        cases = {
            (1280, 720): (1280, 720),
            (1920, 1080): (1920, 1080),
            (1280, 960): (1280, 720),
            (1920, 1200): (1920, 1080),
            (1024, 768): (1024, 576),
            (1366, 768): (1365, 768),
            (640, 480): (960, 540),
            (800, 450): (960, 540),
            (100, 600): (960, 540),
            (4000, 100): (960, 540),
        }
        for source, expected in cases.items():
            with self.subTest(source=source):
                size = capture_size_for_frame(*source)
                self.assertEqual(size, expected)
                self.assertGreaterEqual(size[0], 960)
                self.assertGreaterEqual(size[1], 540)

    def test_invalid_capture_dimensions_are_rejected(self) -> None:
        for source in ((0, 720), (1280, 0), (-1, 720)):
            with self.subTest(source=source), self.assertRaises(ValueError):
                capture_size_for_frame(*source)


class RenderCaptureTests(unittest.TestCase):
    def setUp(self) -> None:
        self.work_width = 8
        self.work_height = 4
        self.replacement = np.zeros((8, 16, 3), dtype=np.uint8)
        self.replacement[:, :, 0] = (np.arange(16) * 12).astype(np.uint8)
        self.replacement[:, :, 1] = 60
        self.replacement[:, :, 2] = 120
        compositor = BackgroundCompositor(
            self.replacement,
            self.work_width,
            self.work_height,
            smoothing_alpha=1.0,
            edge_feather_sigma=0.0,
        )
        self.renderer = StudioRenderer(
            {"a": compositor},
            {"glasses": StubOverlayBank()},
            width=self.work_width,
            height=self.work_height,
        )
        landmarks = np.zeros((478, 3), dtype=np.float32)
        landmarks[:, 0] = np.linspace(0.20, 0.30, 478)
        landmarks[:, 1] = 0.5
        self.face = DetectedFace(landmarks, None, (2.0, 2.0))
        self.settings = AppSettings(
            background_mode="replace",
            background_id="a",
            accessory_id="glasses",
            glasses_enabled=False,
            glasses_mode="single",
        )
        self.frame = np.full((4, 8, 3), (0, 0, 255), dtype=np.uint8)
        self.capture_frame = np.full((8, 16, 3), (0, 0, 255), dtype=np.uint8)

    def test_capture_scales_subject_mask_and_uses_full_resolution_background(self) -> None:
        selfie_mask = np.zeros((4, 8), dtype=np.float32)
        selfie_mask[:, :4] = 1.0
        vision = VisionResult(
            landmarks=self.face.landmarks,
            selfie_mask=selfie_mask,
            faces=(self.face,),
        )
        preview = self.renderer.render(
            self.frame, vision, self.settings, now=1.0
        )

        captured = self.renderer.render_capture(
            self.capture_frame, vision, self.settings, preview.normalized_poses
        )

        self.assertEqual(captured.shape, (8, 16, 3))
        np.testing.assert_array_equal(captured[4, 2], self.capture_frame[4, 2])
        np.testing.assert_array_equal(captured[4, 14], self.replacement[4, 14])

    def test_capture_keeps_hand_protection_at_target_size(self) -> None:
        pixels = np.array(
            [
                [640, 500], [575, 430], [545, 400], [525, 365], [512, 330],
                [600, 345], [600, 305], [600, 265], [600, 225],
                [640, 335], [640, 285], [640, 240], [640, 195],
                [675, 340], [680, 300], [685, 260], [688, 220],
                [705, 355], [720, 325], [730, 295], [738, 265],
            ],
            dtype=np.float32,
        )
        normalized = pixels / np.array([1280.0, 720.0], dtype=np.float32)
        hand = np.column_stack([normalized, np.zeros(21, dtype=np.float32)])
        vision = VisionResult(
            landmarks=None,
            selfie_mask=np.zeros((4, 8), dtype=np.float32),
            hand_landmarks=(hand,),
            faces=(),
        )
        preview = self.renderer.render(
            self.frame, vision, self.settings, now=1.0
        )

        captured = self.renderer.render_capture(
            self.capture_frame, vision, self.settings, preview.normalized_poses
        )

        np.testing.assert_array_equal(captured[4, 8], self.capture_frame[4, 8])


class FailureMessageTests(unittest.TestCase):
    def test_known_failures_have_actionable_chinese_messages(self) -> None:
        self.assertIn("MediaPipe", describe_failure(FileNotFoundError("model not found")))
        self.assertIn("背景素材", describe_failure(FileNotFoundError("Unable to load background asset")))
        self.assertIn("眼镜素材", describe_failure(FileNotFoundError("Unable to load accessory image")))
        self.assertIn("摄像头", describe_failure(CameraError("摄像头无法打开")))
        self.assertIn("照片", describe_failure(PhotoSaveError("照片保存失败：磁盘已满")))

    def test_generic_failure_keeps_message_and_handles_empty_message(self) -> None:
        self.assertEqual(describe_failure(RuntimeError("读取中断")), "读取中断")
        self.assertIn("RuntimeError", describe_failure(RuntimeError()))


class RendererCombinationTests(unittest.TestCase):
    def setUp(self) -> None:
        self.width = 32
        self.height = 20
        compositor = BackgroundCompositor(
            np.zeros((self.height, self.width, 3), dtype=np.uint8),
            self.width,
            self.height,
        )
        self.draw_order: list[str] = []
        self.banks = {
            accessory_id: RecordingOverlayBank(accessory_id, self.draw_order)
            for accessory_id in ("round", "beret", "floral")
        }
        self.renderer = StudioRenderer(
            {"bg": compositor},
            self.banks,
            width=self.width,
            height=self.height,
        )
        self.frame = np.zeros((self.height, self.width, 3), dtype=np.uint8)
        faces = (make_face(0.3), make_face(0.7))
        self.vision = VisionResult(
            landmarks=faces[0].landmarks,
            selfie_mask=np.zeros((self.height, self.width), dtype=np.float32),
            faces=faces,
        )
        self.settings = AppSettings(
            background_mode="original",
            background_id="bg",
            accessory_id="round",
            extra_accessory_ids=("beret", "floral"),
            glasses_enabled=True,
            glasses_mode="multi",
        )

    def test_combines_all_categories_with_hat_sticker_glasses_draw_order(self) -> None:
        output = self.renderer.render(self.frame, self.vision, self.settings, now=1.0)

        self.assertEqual(self.draw_order, ["beret", "floral", "round"])
        self.assertEqual(output.glasses_pose_count, 3)
        self.assertEqual(
            set(output.normalized_poses_by_accessory),
            {"round", "beret", "floral"},
        )
        for bank in self.banks.values():
            self.assertEqual(bank.update_calls, 1)
            self.assertEqual(bank.seen_face_counts, [2])
            self.assertEqual(bank.draw_calls, 1)

    def test_ar_toggle_hides_every_combined_overlay(self) -> None:
        self.renderer.render(self.frame, self.vision, self.settings, now=1.0)
        self.draw_order.clear()

        output = self.renderer.render(
            self.frame,
            self.vision,
            replace(self.settings, glasses_enabled=False),
            now=1.1,
        )

        self.assertEqual(self.draw_order, [])
        self.assertEqual(output.glasses_pose_count, 0)

    def test_capture_reuses_every_combined_pose_at_target_resolution(self) -> None:
        preview = self.renderer.render(
            self.frame, self.vision, self.settings, now=1.0
        )
        self.draw_order.clear()
        capture_frame = np.full((40, 64, 3), (7, 8, 9), dtype=np.uint8)

        captured = self.renderer.render_capture(
            capture_frame,
            self.vision,
            self.settings,
            preview.normalized_poses_by_accessory,
        )

        self.assertEqual(captured.shape, (40, 64, 3))
        self.assertEqual(self.draw_order, ["beret", "floral", "round"])
        for bank in self.banks.values():
            self.assertEqual(bank.update_calls, 1)
            self.assertEqual(bank.draw_calls, 2)
            self.assertEqual(bank.last_draw_shape, (40, 64, 3))
            self.assertAlmostEqual(bank.last_draw_poses[0].eye_a_x, 0.3 * 64)
            self.assertAlmostEqual(bank.last_draw_poses[0].eye_a_y, 0.4 * 40)


    def test_disabled_category_hides_only_that_bank_in_preview_and_capture(self) -> None:
        settings = replace(
            self.settings,
            disabled_accessory_categories=("hat",),
        )

        preview = self.renderer.render(self.frame, self.vision, settings, now=1.0)

        self.assertEqual(self.draw_order, ["floral", "round"])
        self.assertEqual(preview.glasses_pose_count, 2)
        self.assertEqual(self.banks["beret"].update_calls, 1)
        self.assertEqual(self.banks["beret"].draw_calls, 0)
        self.assertEqual(self.banks["floral"].draw_calls, 1)
        self.assertEqual(self.banks["round"].draw_calls, 1)

        self.draw_order.clear()
        capture_frame = np.full((40, 64, 3), (7, 8, 9), dtype=np.uint8)
        self.renderer.render_capture(
            capture_frame,
            self.vision,
            settings,
            preview.normalized_poses_by_accessory,
        )

        self.assertEqual(self.draw_order, ["floral", "round"])
        self.assertEqual(self.banks["beret"].draw_calls, 0)
        self.assertEqual(self.banks["beret"].update_calls, 1)


if __name__ == "__main__":
    unittest.main()
