from __future__ import annotations

import array
import json
import sys
import unittest
import wave
from dataclasses import replace
from datetime import datetime, timedelta, timezone

import numpy as np

from studio.m1_renderer import StudioRenderer
from studio.paths import SHUTTER_SOUND_PATH
from studio.performance import PerformanceTracker
from studio.rendering import BackgroundCompositor, OverlayPose
from studio.settings import AppSettings, SettingsStore, UI_SCALES, normalize_settings
from studio.sound import ShutterSoundPlayer
from studio.vision import DetectedFace, VisionResult
from tests.helpers import make_test_directory, remove_test_directory


class SettingsEnhancementTests(unittest.TestCase):
    def test_original_background_mode_is_valid(self) -> None:
        settings, issues = normalize_settings({"background_mode": "original"})
        self.assertEqual(issues, ())
        self.assertEqual(settings.background_mode, "original")

    def test_ui_scale_and_original_mode_round_trip(self) -> None:
        directory = make_test_directory()
        try:
            path = directory / "settings.json"
            store = SettingsStore(path)
            expected = AppSettings(background_mode="original", ui_scale=UI_SCALES[-1])

            self.assertEqual(store.save(expected), expected)
            self.assertEqual(store.load().settings, expected)

            persisted = json.loads(path.read_text(encoding="utf-8"))
            self.assertEqual(persisted["background_mode"], "original")
            self.assertEqual(persisted["ui_scale"], UI_SCALES[-1])
        finally:
            remove_test_directory(directory)

    def test_every_configured_ui_scale_is_accepted(self) -> None:
        for scale in UI_SCALES:
            with self.subTest(scale=scale):
                settings, issues = normalize_settings({"ui_scale": scale})
                self.assertEqual(issues, ())
                self.assertEqual(settings.ui_scale, scale)

    def test_invalid_ui_scale_values_fall_back_and_are_reported(self) -> None:
        invalid_values = ("large", True, float("nan"), float("inf"), 1.15, None)
        for value in invalid_values:
            with self.subTest(value=value):
                settings, issues = normalize_settings({"ui_scale": value})
                self.assertEqual(settings.ui_scale, 1.0)
                self.assertIn("界面缩放", issues)

    def test_store_warning_mentions_ui_scale(self) -> None:
        directory = make_test_directory()
        try:
            path = directory / "settings.json"
            payload = replace(AppSettings(), background_mode="blur").to_dict()
            payload["ui_scale"] = "large"
            path.write_text(json.dumps(payload), encoding="utf-8")

            result = SettingsStore(path).load()

            self.assertEqual(result.settings.background_mode, "blur")
            self.assertEqual(result.settings.ui_scale, 1.0)
            self.assertIn("界面缩放", result.warning or "")
        finally:
            remove_test_directory(directory)


class ShutterSoundTests(unittest.TestCase):
    def test_bundled_shutter_wav_is_mono_16_bit_and_short(self) -> None:
        self.assertTrue(SHUTTER_SOUND_PATH.is_file())
        with wave.open(str(SHUTTER_SOUND_PATH), "rb") as stream:
            self.assertEqual(stream.getnchannels(), 1)
            self.assertEqual(stream.getsampwidth(), 2)
            self.assertEqual(stream.getframerate(), 44100)
            frame_count = stream.getnframes()
            frames = stream.readframes(frame_count)

        duration = frame_count / 44100
        self.assertAlmostEqual(duration, 0.22, places=2)
        samples = array.array("h")
        samples.frombytes(frames)
        if sys.byteorder != "little":
            samples.byteswap()
        self.assertEqual(len(samples), frame_count)
        self.assertGreater(max(abs(sample) for sample in samples), 1000)

    def test_player_uses_async_callback_and_clears_previous_error(self) -> None:
        seen_paths: list[str] = []
        calls = {"count": 0}

        def toggle_playback(path: str) -> bool:
            seen_paths.append(path)
            calls["count"] += 1
            if calls["count"] == 1:
                raise RuntimeError("audio device busy")
            return True

        player = ShutterSoundPlayer(SHUTTER_SOUND_PATH, play_sound=toggle_playback)

        self.assertFalse(player.play())
        self.assertIn("RuntimeError", player.last_error or "")
        self.assertIn("audio device busy", player.last_error or "")

        self.assertTrue(player.play())
        self.assertIsNone(player.last_error)
        self.assertEqual(seen_paths, [str(SHUTTER_SOUND_PATH)] * 2)

    def test_missing_sound_file_reports_error_without_calling_playback(self) -> None:
        directory = make_test_directory()
        try:
            called = False

            def unexpected_playback(_path: str) -> bool:
                nonlocal called
                called = True
                return True

            player = ShutterSoundPlayer(
                directory / "missing.wav",
                play_sound=unexpected_playback,
            )

            self.assertFalse(player.play())
            self.assertFalse(called)
            self.assertIn("not found", player.last_error or "")
        finally:
            remove_test_directory(directory)

    def test_unavailable_playback_returns_false_with_reason(self) -> None:
        player = ShutterSoundPlayer(
            SHUTTER_SOUND_PATH,
            play_sound=lambda _path: False,
        )

        self.assertFalse(player.play())
        self.assertIn("unavailable", player.last_error or "")


class StubOverlayBank:
    def __init__(self, marker_pixel: tuple[int, int, int]) -> None:
        self.marker_pixel = marker_pixel
        self.reset_calls = 0
        self.draw_calls = 0
        self.poses: tuple[OverlayPose, ...] = (OverlayPose(0.3, 0.4, 0.5, 0.4),)

    def reset(self) -> None:
        self.reset_calls += 1

    def update(self, _faces, _now, selfie_mask=None):
        return self.poses

    def draw(self, frame_bgr: np.ndarray, _poses):
        self.draw_calls += 1
        marked = frame_bgr.copy()
        marked[0, 0] = self.marker_pixel
        return marked


class RendererOriginalModeTests(unittest.TestCase):
    def setUp(self) -> None:
        self.width = 32
        self.height = 20
        background = np.full(
            (self.height, self.width, 3),
            (10, 20, 30),
            dtype=np.uint8,
        )
        compositor = BackgroundCompositor(
            background,
            self.width,
            self.height,
            smoothing_alpha=1.0,
            edge_feather_sigma=0.0,
        )
        self.marker = (1, 2, 3)
        self.bank = StubOverlayBank(self.marker)
        self.renderer = StudioRenderer(
            {"a": compositor},
            {"glasses": self.bank},
            width=self.width,
            height=self.height,
        )
        self.frame = np.full(
            (self.height, self.width, 3),
            (0, 0, 255),
            dtype=np.uint8,
        )
        self.frame[:, 16:] = (40, 50, 60)
        landmarks = np.zeros((478, 3), dtype=np.float32)
        landmarks[:, 0] = np.linspace(0.25, 0.35, 478)
        landmarks[:, 1] = 0.4
        face = DetectedFace(landmarks, None, (9.6, 8.0))
        self.vision = VisionResult(
            landmarks=landmarks,
            selfie_mask=np.ones((self.height, self.width), dtype=np.float32),
            faces=(face,),
        )

    def test_original_mode_keeps_camera_frame_and_draws_accessory(self) -> None:
        settings = AppSettings(
            background_mode="original",
            background_id="a",
            accessory_id="glasses",
            glasses_enabled=True,
            glasses_mode="single",
        )

        output = self.renderer.render(self.frame, self.vision, settings, now=1.0)

        self.assertIsNot(output.frame, self.frame)
        self.assertEqual(self.bank.draw_calls, 1)
        self.assertEqual(output.glasses_pose_count, 1)
        self.assertEqual(tuple(int(v) for v in output.frame[0, 0]), self.marker)
        np.testing.assert_array_equal(output.frame[1:], self.frame[1:])

    def test_original_mode_with_glasses_disabled_returns_unmodified_frame(self) -> None:
        settings = AppSettings(
            background_mode="original",
            background_id="a",
            accessory_id="glasses",
            glasses_enabled=False,
        )

        output = self.renderer.render(self.frame, self.vision, settings, now=1.0)

        np.testing.assert_array_equal(output.frame, self.frame)
        self.assertEqual(self.bank.draw_calls, 0)
        self.assertEqual(output.glasses_pose_count, 0)

    def test_unknown_background_mode_raises_clear_error(self) -> None:
        settings = AppSettings(
            background_mode="green_screen",
            background_id="a",
            accessory_id="glasses",
            glasses_enabled=False,
        )
        with self.assertRaisesRegex(ValueError, "Unsupported background mode"):
            self.renderer.render(self.frame, self.vision, settings, now=1.0)


class PerformanceOriginalModeTests(unittest.TestCase):
    def test_original_frames_are_counted_in_report(self) -> None:
        tracker = PerformanceTracker(target_fps=15.0)
        modes = ("original", "original", "replace", "blur")
        for index, mode in enumerate(modes):
            tracker.record_frame(
                index * 0.1,
                0.02,
                face_present=True,
                subject_present=True,
                background_mode=mode,
                glasses_enabled=True,
            )

        started = datetime(2026, 1, 1, tzinfo=timezone(timedelta(hours=8)))
        report = tracker.build_report(
            status="completed",
            started_at=started,
            ended_at=started + timedelta(seconds=1),
        )

        self.assertEqual(
            report["background_mode_frames"],
            {"original": 2, "replace": 1, "blur": 1},
        )
        self.assertEqual(report["frame_count"], 4)

    def test_unknown_background_mode_is_rejected_without_mutating_tracker(self) -> None:
        tracker = PerformanceTracker(target_fps=15.0)
        with self.assertRaises(ValueError):
            tracker.record_frame(
                0.0,
                0.02,
                face_present=True,
                subject_present=True,
                background_mode="green_screen",
                glasses_enabled=False,
            )
        started = datetime(2026, 1, 1, tzinfo=timezone.utc)
        report = tracker.build_report(
            status="completed",
            started_at=started,
            ended_at=started + timedelta(seconds=1),
        )
        self.assertEqual(report["frame_count"], 0)


if __name__ == "__main__":
    unittest.main()
