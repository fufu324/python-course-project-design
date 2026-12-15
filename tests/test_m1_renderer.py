from __future__ import annotations

import unittest

import numpy as np

from studio.camera import CameraError
from studio.m1_app import describe_failure
from studio.m1_renderer import StudioRenderer
from studio.photos import PhotoSaveError
from studio.rendering import BackgroundCompositor, OverlayPose
from studio.settings import AppSettings
from studio.vision import DetectedFace, VisionResult


class StubOverlayBank:
    def __init__(self) -> None:
        self.reset_calls = 0
        self.seen_face_counts: list[int] = []
        self.draw_calls = 0
        self.poses: tuple[OverlayPose, ...] = (
            OverlayPose(0.3, 0.4, 0.5, 0.4),
        )

    def reset(self) -> None:
        self.reset_calls += 1

    def update(self, faces, _now):
        self.seen_face_counts.append(len(faces))
        return self.poses

    def draw(self, frame_bgr, _poses):
        self.draw_calls += 1
        return frame_bgr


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


if __name__ == "__main__":
    unittest.main()
