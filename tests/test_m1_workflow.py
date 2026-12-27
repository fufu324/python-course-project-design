from __future__ import annotations

import gc
import json
import re
import time
import tkinter as tk
import unittest
from contextlib import contextmanager
from unittest.mock import patch

import cv2
import numpy as np

from studio.image_io import read_image
from studio.catalog import ACCESSORY_IDS, BACKGROUND_IDS
from studio.m1_app import (
    ACTION_BAR_HEIGHT,
    BACKGROUND_MODE_CYCLE,
    CAMERA_REQUEST_HEIGHT,
    CAMERA_REQUEST_WIDTH,
    CARD_BG,
    CARD_DISABLED_BG,
    FLASH_ALPHAS,
    FLASH_STEP_MS,
    HEADER_HEIGHT,
    HELP_SCREEN_MARGIN,
    HELP_WIDTH,
    HELP_WINDOW_CHROME,
    HINT_BAR_HEIGHT,
    PRIMARY_COLOR,
    RAIL_GAP,
    RAIL_WIDTH,
    STATUS_STRIP_HEIGHT,
    WINDOW_GEOMETRY,
    WINDOW_MARGIN,
    WINDOW_MIN_SIZE,
    M1Application,
)
from studio.settings import BACKGROUND_MODES, UI_SCALES
from studio.vision import VisionResult
from tests.helpers import make_test_directory, remove_test_directory


class FakeVisionProcessor:
    def __init__(self, *_args, **_kwargs) -> None:
        self.loaded = False
        self.closed = False

    def load(self) -> None:
        self.loaded = True

    def process(self, frame_bgr: np.ndarray) -> VisionResult:
        height, width = frame_bgr.shape[:2]
        return VisionResult(
            landmarks=None,
            selfie_mask=np.zeros((height, width), dtype=np.float32),
            faces=(),
        )

    def close(self) -> None:
        self.closed = True


class FakeCameraReader:
    def __init__(self, *_args, **_kwargs) -> None:
        self.info = None
        self.closed = False

    def read(self) -> tuple[bool, np.ndarray]:
        frame = np.full((540, 960, 3), 72, dtype=np.uint8)
        frame[:, :, 1] = 108
        frame[:, :, 2] = 144
        return True, frame

    def close(self) -> None:
        self.closed = True


class RecordingFakeCameraReader(FakeCameraReader):
    frame_bgr = np.full((540, 960, 3), 96, dtype=np.uint8)
    init_records: list[tuple[int, int, int, float]] = []

    def __init__(
        self,
        index: int = 0,
        width: int = 0,
        height: int = 0,
        fps: float = 0.0,
    ) -> None:
        super().__init__()
        self.init_records.append((index, width, height, fps))

    def read(self) -> tuple[bool, np.ndarray]:
        return True, self.frame_bgr.copy()


class FakeShutterSoundPlayer:
    def __init__(self, result: bool = True) -> None:
        self.result = result
        self.play_calls = 0

    def play(self) -> bool:
        self.play_calls += 1
        return self.result


class M1WorkflowTests(unittest.TestCase):
    def setUp(self) -> None:
        self.directory = make_test_directory()
        self.settings_path = self.directory / "settings.json"
        self.photos_dir = self.directory / "photos"

    def tearDown(self) -> None:
        remove_test_directory(self.directory)
        gc.collect()

    @contextmanager
    def _create_app(
        self,
        *,
        idle: bool = False,
        camera_class=FakeCameraReader,
    ):
        with (
            patch("studio.m1_app.VisionProcessor", FakeVisionProcessor),
            patch("studio.m1_app.CameraReader", camera_class),
            patch("studio.m1_app.SETTINGS_PATH", self.settings_path),
            patch("studio.m1_app.PHOTOS_DIR", self.photos_dir),
            patch("studio.m1_app.M2_REPORT_PATH", self.directory / "m2_report.json"),
        ):
            app = M1Application()
            app.root.withdraw()
            if idle:
                for attribute in (
                    "_start_worker_job",
                    "_poll_events_job",
                    "_poll_preview_job",
                ):
                    app._cancel_job(attribute)
            try:
                yield app
            finally:
                if app._worker_active and not app._closing:
                    app._on_window_close()
                if app._worker_active:
                    self._pump_until(
                        app,
                        lambda: not app._worker_active,
                        timeout=3.0,
                    )
                if app._worker_thread is not None:
                    app._worker_thread.join(timeout=3.0)
                app._closing = True
                app._cancel_polling(keep_events=False)
                try:
                    app.root.destroy()
                except Exception:
                    pass

    def _persisted_settings(self) -> dict:
        return json.loads(self.settings_path.read_text(encoding="utf-8"))

    @staticmethod
    def _preview_center_matches(app: M1Application, color: np.ndarray) -> bool:
        frame = app._last_preview_frame
        if frame is None or frame.size == 0:
            return False
        return bool(np.array_equal(frame[frame.shape[0] // 2, frame.shape[1] // 2], color))

    def test_ui_workflow_persists_selection_captures_photo_and_closes(self) -> None:
        with self._create_app() as app:
            sound = FakeShutterSoundPlayer()
            app._shutter_sound = sound
            flash_triggers: list[bool] = []
            trigger_flash = app._trigger_capture_flash

            def record_flash_trigger() -> None:
                flash_triggers.append(True)
                trigger_flash()

            app._trigger_capture_flash = record_flash_trigger  # type: ignore[method-assign]
            self.assertTrue(self._pump_until(app, lambda: app._worker_state == "running"))
            generation = app._worker_generation

            app._select_background(BACKGROUND_IDS[1])
            app._select_accessory(ACCESSORY_IDS[2])
            app._change_person_mode("multi")
            app._zoom_ui(1)

            self.assertEqual(app._worker_generation, generation)
            self.assertEqual(app._worker_state, "running")
            self.assertAlmostEqual(app._settings_snapshot().ui_scale, 1.1)
            self.assertEqual(app.zoom_percent_var.get(), "110%")
            self.assertEqual(str(app.capture_button.cget("state")), tk.NORMAL)
            persisted = self._persisted_settings()
            self.assertEqual(persisted["background_id"], BACKGROUND_IDS[1])
            self.assertEqual(persisted["accessory_id"], ACCESSORY_IDS[2])
            self.assertEqual(persisted["glasses_mode"], "multi")
            self.assertEqual(persisted["ui_scale"], 1.1)

            request_generation = app._worker_generation
            app._request_capture()
            self.assertEqual(sound.play_calls, 0)
            self.assertTrue(
                self._pump_until(
                    app,
                    lambda: app._last_photo_path is not None and not app._capture_pending,
                )
            )
            self.assertEqual(app._worker_generation, request_generation)
            self.assertEqual(app._photo_count, 1)
            self.assertEqual(sound.play_calls, 1)
            self.assertEqual(flash_triggers, [True])
            self.assertGreater(FLASH_ALPHAS[0], 0.9)
            self.assertTrue(all(a > b for a, b in zip(FLASH_ALPHAS, FLASH_ALPHAS[1:])))
            flash_duration_ms = len(FLASH_ALPHAS) * FLASH_STEP_MS
            self.assertLessEqual(flash_duration_ms, 180)
            self.assertTrue(self._pump_until(app, lambda: not app._flash_active, timeout=1.0))
            self.assertIsNone(app._flash_job)
            self.assertIs(app._photo, app._last_preview_photo)
            assert app._last_photo_path is not None
            saved = read_image(app._last_photo_path, cv2.IMREAD_COLOR)
            self.assertIsNotNone(saved)
            assert saved is not None
            self.assertEqual(saved.shape, (540, 960, 3))

            app._on_window_close()
            self.assertTrue(
                self._pump_until(app, lambda: not app._worker_active, timeout=3.0)
            )
            self.assertFalse(app._worker_active)

    def test_camera_requests_1280x720_and_saves_full_resolution_photo(self) -> None:
        frame = np.full((720, 1280, 3), 90, dtype=np.uint8)
        frame[:, :, 1] = 120
        frame[:, :, 2] = 160

        class HighResolutionCamera(RecordingFakeCameraReader):
            frame_bgr = frame
            init_records = []

        with self._create_app(camera_class=HighResolutionCamera) as app:
            self.assertTrue(self._pump_until(app, lambda: app._worker_state == "running"))
            self.assertEqual(
                HighResolutionCamera.init_records,
                [(0, CAMERA_REQUEST_WIDTH, CAMERA_REQUEST_HEIGHT, 30.0)],
            )
            self.assertEqual(
                (CAMERA_REQUEST_WIDTH, CAMERA_REQUEST_HEIGHT),
                (1280, 720),
            )

            app._change_background_mode("original")
            app._request_capture()
            self.assertTrue(
                self._pump_until(
                    app,
                    lambda: app._last_photo_path is not None
                    and not app._capture_pending,
                )
            )
            assert app._last_photo_path is not None
            saved = read_image(app._last_photo_path, cv2.IMREAD_COLOR)
            self.assertIsNotNone(saved)
            assert saved is not None
            self.assertEqual(saved.shape, (720, 1280, 3))
            hint = app.hint_var.get()
            self.assertIn("1280", hint)
            self.assertIn("720", hint)

    def test_non_16_9_camera_frame_is_center_cropped_for_capture(self) -> None:
        frame = np.full((960, 1280, 3), (0, 0, 255), dtype=np.uint8)
        frame[120:840, :, :] = (0, 255, 0)
        green = np.array([0, 255, 0], dtype=np.uint8)

        class FourThreeCamera(RecordingFakeCameraReader):
            frame_bgr = frame
            init_records = []

        with self._create_app(camera_class=FourThreeCamera) as app:
            self.assertTrue(self._pump_until(app, lambda: app._worker_state == "running"))
            app._change_background_mode("original")
            self.assertTrue(
                self._pump_until(
                    app,
                    lambda: self._preview_center_matches(app, green),
                )
            )
            app._request_capture()
            self.assertTrue(
                self._pump_until(
                    app,
                    lambda: app._last_photo_path is not None
                    and not app._capture_pending,
                )
            )
            assert app._last_photo_path is not None
            saved = read_image(app._last_photo_path, cv2.IMREAD_COLOR)
            assert saved is not None
            self.assertEqual(saved.shape, (720, 1280, 3))
            np.testing.assert_array_equal(saved[2, 2], green)
            np.testing.assert_array_equal(saved[-3, -3], green)

    def test_low_resolution_camera_frame_is_scaled_to_at_least_960x540(self) -> None:
        frame = np.full((480, 640, 3), (0, 0, 255), dtype=np.uint8)
        frame[60:420, :, :] = (0, 255, 0)
        green = np.array([0, 255, 0], dtype=np.uint8)

        class LowResolutionCamera(RecordingFakeCameraReader):
            frame_bgr = frame
            init_records = []

        with self._create_app(camera_class=LowResolutionCamera) as app:
            self.assertTrue(self._pump_until(app, lambda: app._worker_state == "running"))
            app._change_background_mode("original")
            self.assertTrue(
                self._pump_until(
                    app,
                    lambda: self._preview_center_matches(app, green),
                )
            )
            app._request_capture()
            self.assertTrue(
                self._pump_until(
                    app,
                    lambda: app._last_photo_path is not None
                    and not app._capture_pending,
                )
            )
            assert app._last_photo_path is not None
            saved = read_image(app._last_photo_path, cv2.IMREAD_COLOR)
            assert saved is not None
            self.assertEqual(saved.shape, (540, 960, 3))
            np.testing.assert_array_equal(saved[5, 5], green)
            np.testing.assert_array_equal(saved[-6, -6], green)

    def test_capture_render_and_save_failures_do_not_trigger_feedback(self) -> None:
        with self._create_app() as app:
            sound = FakeShutterSoundPlayer()
            app._shutter_sound = sound
            flash_triggers: list[bool] = []
            app._trigger_capture_flash = lambda: flash_triggers.append(True)
            self.assertTrue(self._pump_until(app, lambda: app._worker_state == "running"))
            initial_photo_count = app._photo_count

            def fail_save(_frame: np.ndarray):
                raise OSError("disk full")

            app._photo_store.save = fail_save  # type: ignore[method-assign]
            with patch("studio.m1_app.messagebox.showerror") as showerror:
                self.assertTrue(app._request_capture())
                self.assertTrue(
                    self._pump_until(
                        app,
                        lambda: not app._capture_pending
                        and showerror.call_count >= 1,
                    )
                )
            self.assertEqual(sound.play_calls, 0)
            self.assertEqual(flash_triggers, [])
            self.assertFalse(app._flash_active)
            self.assertEqual(app._photo_count, initial_photo_count)
            self.assertEqual(app._worker_state, "running")

            with (
                patch(
                    "studio.m1_renderer.StudioRenderer.render_capture",
                    side_effect=RuntimeError("capture render failed"),
                ),
                patch("studio.m1_app.messagebox.showerror") as showerror,
            ):
                self.assertTrue(app._request_capture())
                self.assertTrue(
                    self._pump_until(
                        app,
                        lambda: not app._capture_pending
                        and showerror.call_count >= 1,
                    )
                )
            self.assertEqual(sound.play_calls, 0)
            self.assertEqual(flash_triggers, [])
            self.assertFalse(app._flash_active)
            self.assertEqual(app._photo_count, initial_photo_count)
            self.assertEqual(app._worker_state, "running")

    def test_shutter_and_flash_feedback_only_run_after_successful_save(self) -> None:
        with self._create_app(idle=True) as app:
            sound = FakeShutterSoundPlayer()
            app._shutter_sound = sound
            app._worker_state = "running"
            app._restore_ui_state()

            app._request_capture()
            self.assertEqual(sound.play_calls, 0)
            self.assertFalse(app._flash_active)
            app._capture_event.clear()
            app._capture_pending = False

            before_count = app._photo_count
            app._handle_photo_saved({"path": str(self.photos_dir / "photo.png")})
            self.assertEqual(sound.play_calls, 1)
            self.assertTrue(app._flash_active)
            self.assertEqual(app._flash_index, 1)
            self.assertEqual(app._photo_count, before_count + 1)

            app._cancel_job("_flash_job")
            app._flash_active = False
            app._flash_index = 0

            with patch("studio.m1_app.messagebox.showerror") as showerror:
                app._handle_photo_failed({"message": "磁盘空间不足"})
            showerror.assert_called_once()
            self.assertEqual(sound.play_calls, 1)
            self.assertFalse(app._flash_active)

            app._shutter_sound = FakeShutterSoundPlayer(result=False)
            app._handle_photo_saved({"path": str(self.photos_dir / "photo2.png")})
            self.assertTrue(app._flash_active)
            self.assertEqual(app._photo_count, before_count + 2)

    @staticmethod
    def _prepare_idle_running_app(app: M1Application) -> FakeShutterSoundPlayer:
        app._worker_state = "running"
        app._restore_ui_state()
        sound = FakeShutterSoundPlayer()
        app._shutter_sound = sound
        app._trigger_capture_flash = lambda: None  # type: ignore[method-assign]
        return sound

    def test_countdown_persists_and_runs_before_single_capture(self) -> None:
        with self._create_app(idle=True) as app:
            self._prepare_idle_running_app(app)
            self.assertEqual(set(app._countdown_buttons), {0, 3, 5})
            self.assertFalse(app._countdown_overlay.winfo_manager())

            app._select_countdown(3)
            self.assertEqual(app._settings_snapshot().countdown_seconds, 3)
            self.assertEqual(self._persisted_settings()["countdown_seconds"], 3)
            self.assertEqual(app._countdown_buttons[3].cget("bg"), PRIMARY_COLOR)

            app._on_capture_click()
            self.assertEqual(app._countdown_remaining, 3)
            self.assertFalse(app._capture_pending)
            self.assertFalse(app._capture_event.is_set())
            self.assertEqual(app._countdown_overlay.winfo_manager(), "place")
            self.assertEqual(str(app._countdown_overlay.cget("text")), "3")
            self.assertEqual(app._status_text, "倒计时 · 3 秒")
            self.assertIn("取消倒计时", str(app.capture_button.cget("text")))
            self.assertEqual(str(app.capture_button.cget("state")), tk.NORMAL)
            self.assertEqual(str(app._countdown_buttons[3].cget("state")), tk.DISABLED)

            for expected in (2, 1):
                app._cancel_job("_countdown_job")
                app._tick_countdown()
                self.assertEqual(app._countdown_remaining, expected)
                self.assertEqual(str(app._countdown_overlay.cget("text")), str(expected))
                self.assertFalse(app._capture_pending)

            app._cancel_job("_countdown_job")
            app._tick_countdown()
            self.assertIsNone(app._countdown_remaining)
            self.assertTrue(app._capture_pending)
            self.assertTrue(app._capture_event.is_set())
            self.assertFalse(app._countdown_overlay.winfo_manager())
            self.assertEqual(str(app.capture_button.cget("state")), tk.DISABLED)
            self.assertIn("正在保存", str(app.capture_button.cget("text")))
            self.assertEqual(app._status_text, "正在拍照")

            app._capture_event.clear()
            app._handle_photo_saved(
                {
                    "path": str(self.photos_dir / "countdown.png"),
                    "width": 960,
                    "height": 540,
                }
            )
            self.assertFalse(app._capture_pending)

    def test_countdown_cancel_through_button_and_escape_does_not_capture(self) -> None:
        with self._create_app(idle=True) as app:
            self._prepare_idle_running_app(app)
            app._select_countdown(5)

            app._on_space_key(None)
            app._on_space_release(None)
            self.assertEqual(app._countdown_remaining, 5)
            app._on_capture_click()
            self.assertIsNone(app._countdown_remaining)
            self.assertFalse(app._capture_pending)
            self.assertFalse(app._capture_event.is_set())
            self.assertFalse(app._countdown_overlay.winfo_manager())
            self.assertEqual(app._status_text, "就绪")
            self.assertIn("已取消倒计时", app.hint_var.get())
            self.assertIn("拍照保存", str(app.capture_button.cget("text")))

            app._on_space_key(None)
            app._on_space_release(None)
            self.assertEqual(app._countdown_remaining, 5)
            self.assertEqual(app._on_escape_key(None), "break")
            self.assertFalse(app._closing)
            self.assertIsNone(app._countdown_remaining)
            self.assertFalse(app._capture_pending)
            self.assertFalse(app._capture_event.is_set())

    def test_countdown_setting_does_not_delay_long_press_burst(self) -> None:
        with self._create_app(idle=True) as app:
            self._prepare_idle_running_app(app)
            app._select_countdown(5)
            initial_photo_count = app._photo_count
            with (
                patch("studio.m1_app.BURST_HOLD_MS", 15),
                patch("studio.m1_app.BURST_INTERVAL_MS", 1000),
            ):
                app._on_capture_button_press(None)
                self.assertTrue(
                    self._pump_until(
                        app,
                        lambda: app._burst_active and app._capture_pending,
                        timeout=1.0,
                    )
                )
                self.assertIsNone(app._countdown_remaining)
                self.assertTrue(app._capture_event.is_set())

                app._on_capture_button_release(None)
                app._on_capture_click()
                app._capture_event.clear()
                app._handle_photo_saved(
                    {"path": str(self.photos_dir / "countdown_burst.png")}
                )
                self.assertFalse(app._burst_active)
                self.assertIsNone(app._countdown_remaining)
                self.assertEqual(app._photo_count, initial_photo_count + 1)

    def test_countdown_clears_on_scale_change_and_worker_error(self) -> None:
        with self._create_app(idle=True) as app:
            self._prepare_idle_running_app(app)
            app._select_countdown(3)
            app._on_capture_click()
            self.assertEqual(app._countdown_remaining, 3)

            app._set_ui_scale(1.1)
            self.assertIsNone(app._countdown_remaining)
            self.assertIsNone(app._countdown_job)
            self.assertFalse(app._countdown_overlay.winfo_manager())
            self.assertEqual(app._settings_snapshot().countdown_seconds, 3)
            self.assertEqual(app._status_text, "就绪")
            self.assertIn("已取消倒计时", app.hint_var.get())

            app._on_capture_click()
            self.assertEqual(app._countdown_remaining, 3)
            app._handle_worker_error({"message": "camera lost", "running": True})
            self.assertIsNone(app._countdown_remaining)
            self.assertIsNone(app._countdown_job)
            self.assertFalse(app._countdown_overlay.winfo_manager())
            self.assertEqual(str(app.capture_button.cget("state")), tk.DISABLED)

    def test_short_capture_click_requests_one_photo_without_burst(self) -> None:
        with self._create_app(idle=True) as app:
            self._prepare_idle_running_app(app)

            app._on_capture_button_press(None)
            self.assertEqual(app._capture_hold_source, "button")
            self.assertFalse(app._capture_pending)

            app._on_capture_button_release(None)
            self.assertIsNone(app._capture_hold_source)
            self.assertFalse(app._burst_active)
            self.assertFalse(app._capture_pending)

            app._on_capture_click()
            self.assertTrue(app._capture_pending)
            self.assertTrue(app._capture_event.is_set())
            self.assertFalse(app._burst_active)
            self.assertEqual(str(app.capture_button.cget("state")), tk.DISABLED)

    def test_long_press_button_burst_counts_successes_and_stops_on_release(self) -> None:
        with self._create_app(idle=True) as app:
            sound = self._prepare_idle_running_app(app)
            initial_photo_count = app._photo_count
            with (
                patch("studio.m1_app.BURST_HOLD_MS", 15),
                patch("studio.m1_app.BURST_INTERVAL_MS", 25),
            ):
                app._on_capture_button_press(None)
                self.assertTrue(
                    self._pump_until(
                        app,
                        lambda: app._burst_active and app._capture_pending,
                        timeout=1.0,
                    )
                )
                self.assertTrue(app._capture_event.is_set())
                self.assertIn("连拍中", str(app.capture_button.cget("text")))
                self.assertEqual(str(app.capture_button.cget("state")), tk.NORMAL)

                app._capture_event.clear()
                app._handle_photo_saved({"path": str(self.photos_dir / "burst1.png")})
                self.assertEqual(app._burst_count, 1)
                self.assertIn("1 张", str(app.capture_button.cget("text")))
                self.assertIn("已拍 1 张", app.hint_var.get())

                self.assertTrue(
                    self._pump_until(
                        app,
                        lambda: app._capture_pending and app._capture_event.is_set(),
                        timeout=1.0,
                    )
                )
                app._capture_event.clear()
                app._handle_photo_saved({"path": str(self.photos_dir / "burst2.png")})
                self.assertEqual(app._burst_count, 2)
                self.assertIn("2 张", str(app.capture_button.cget("text")))

                app._on_capture_button_release(None)
                app._on_capture_click()
                self.assertFalse(app._burst_active)
                self.assertIsNone(app._burst_next_job)
                self.assertEqual(app._burst_count, 2)
                self.assertEqual(str(app.capture_button.cget("text")), "拍照保存  Space")
                self.assertEqual(str(app.capture_button.cget("state")), tk.NORMAL)
                self.assertIn("连拍完成：共 2 张", app.hint_var.get())
                self.assertEqual(app._photo_count, initial_photo_count + 2)
                self.assertEqual(sound.play_calls, 2)
                self.assertFalse(app._capture_pending)
                self.assertFalse(app._capture_event.is_set())

    def test_releasing_burst_waits_for_inflight_photo_and_counts_it(self) -> None:
        with self._create_app(idle=True) as app:
            self._prepare_idle_running_app(app)
            with patch("studio.m1_app.BURST_HOLD_MS", 15):
                app._on_capture_button_press(None)
                self.assertTrue(
                    self._pump_until(
                        app,
                        lambda: app._burst_active and app._capture_pending,
                        timeout=1.0,
                    )
                )

                app._on_capture_button_release(None)
                app._on_capture_click()
                self.assertTrue(app._burst_active)
                self.assertTrue(app._burst_stopping)
                self.assertIn("连拍收尾中", app.hint_var.get())

                app._capture_event.clear()
                app._handle_photo_saved({"path": str(self.photos_dir / "final.png")})
                self.assertFalse(app._burst_active)
                self.assertFalse(app._burst_stopping)
                self.assertEqual(app._burst_count, 1)
                self.assertIsNone(app._burst_next_job)
                self.assertIn("连拍完成：共 1 张", app.hint_var.get())
                self.assertFalse(app._capture_pending)

    def test_burst_failure_stops_and_does_not_count_failed_photo(self) -> None:
        with self._create_app(idle=True) as app:
            self._prepare_idle_running_app(app)
            initial_photo_count = app._photo_count
            with (
                patch("studio.m1_app.BURST_HOLD_MS", 15),
                patch("studio.m1_app.BURST_INTERVAL_MS", 1000),
                patch("studio.m1_app.messagebox.showerror") as showerror,
            ):
                app._on_capture_button_press(None)
                self.assertTrue(
                    self._pump_until(
                        app,
                        lambda: app._burst_active and app._capture_pending,
                        timeout=1.0,
                    )
                )
                app._capture_event.clear()
                app._handle_photo_saved({"path": str(self.photos_dir / "ok.png")})
                self.assertEqual(app._burst_count, 1)
                self.assertIsNotNone(app._burst_next_job)

                app._cancel_job("_burst_next_job")
                app._run_scheduled_burst_capture()
                self.assertTrue(app._capture_pending)
                app._capture_event.clear()
                app._handle_photo_failed({"message": "磁盘空间不足"})
                showerror.assert_called_once()
                self.assertFalse(app._burst_active)
                self.assertIsNone(app._burst_next_job)
                self.assertEqual(app._burst_count, 1)
                self.assertEqual(app._photo_count, initial_photo_count + 1)
                self.assertEqual(str(app.capture_button.cget("state")), tk.NORMAL)
                self.assertIn("已保存 1 张", app.hint_var.get())
                self.assertIn("磁盘空间不足", app.hint_var.get())

    def test_space_short_press_and_long_press_burst_count(self) -> None:
        with self._create_app(idle=True) as app:
            self._prepare_idle_running_app(app)
            app._on_space_key(None)
            self.assertEqual(app._capture_hold_source, "space")
            self.assertFalse(app._capture_pending)
            self.assertEqual(app._on_space_release(None), "break")
            self.assertTrue(app._capture_pending)
            self.assertFalse(app._burst_active)

            app._capture_event.clear()
            app._handle_photo_saved({"path": str(self.photos_dir / "single.png")})
            self.assertFalse(app._burst_active)

            with (
                patch("studio.m1_app.BURST_HOLD_MS", 15),
                patch("studio.m1_app.BURST_INTERVAL_MS", 1000),
            ):
                app._on_space_key(None)
                self.assertTrue(
                    self._pump_until(
                        app,
                        lambda: app._burst_active and app._capture_pending,
                        timeout=1.0,
                    )
                )
                self.assertEqual(app._on_space_key(None), "break")
                self.assertEqual(app._burst_count, 0)
                app._capture_event.clear()
                app._handle_photo_saved({"path": str(self.photos_dir / "space_burst.png")})
                self.assertEqual(app._burst_count, 1)
                self.assertIsNotNone(app._burst_next_job)
                self.assertEqual(app._on_space_release(None), "break")
                self.assertFalse(app._burst_active)
                self.assertIsNone(app._burst_next_job)
                self.assertIn("连拍完成：共 1 张", app.hint_var.get())

    def test_scale_change_and_worker_error_clear_burst_state(self) -> None:
        with self._create_app(idle=True) as app:
            self._prepare_idle_running_app(app)
            with patch("studio.m1_app.BURST_HOLD_MS", 1000):
                app._on_capture_button_press(None)
                self.assertIsNotNone(app._burst_hold_job)
                app._set_ui_scale(1.1)
                self.assertIsNone(app._burst_hold_job)
                self.assertIsNone(app._capture_hold_source)
                self.assertFalse(app._burst_active)
                self.assertEqual(app._burst_count, 0)

            app._worker_state = "running"
            app._restore_ui_state()
            app._burst_active = True
            app._burst_count = 3
            app._capture_pending = True
            app._capture_event.set()
            app._handle_worker_error({"message": "摄像头断开", "running": True})
            self.assertFalse(app._burst_active)
            self.assertEqual(app._burst_count, 0)
            self.assertIsNone(app._burst_hold_job)
            self.assertIsNone(app._burst_next_job)
            self.assertEqual(str(app.capture_button.cget("state")), tk.DISABLED)

    def test_background_modes_cycle_with_shortcut_and_persist(self) -> None:
        with self._create_app(idle=True) as app:
            self.assertEqual(BACKGROUND_MODE_CYCLE, ("replace", "blur", "original"))
            self.assertEqual(set(app._background_mode_buttons), set(BACKGROUND_MODES))

            app._change_background_mode("original")
            self.assertEqual(app._settings_snapshot().background_mode, "original")
            self.assertIn("原始画面", app.mode_summary_var.get())
            self.assertEqual(self._persisted_settings()["background_mode"], "original")
            for background_id in BACKGROUND_IDS:
                card = app._background_cards[background_id]["card"]
                self.assertEqual(card.cget("bg"), CARD_DISABLED_BG)

            app._select_background(BACKGROUND_IDS[1])
            snapshot = app._settings_snapshot()
            self.assertEqual(snapshot.background_mode, "replace")
            self.assertEqual(snapshot.background_id, BACKGROUND_IDS[1])
            selected_card = app._background_cards[BACKGROUND_IDS[1]]["card"]
            self.assertEqual(selected_card.cget("highlightbackground"), PRIMARY_COLOR)
            self.assertEqual(selected_card.cget("bg"), CARD_BG)

            for expected in ("blur", "original", "replace"):
                self.assertEqual(app._on_background_key(None), "break")
                self.assertEqual(app._settings_snapshot().background_mode, expected)
                self.assertEqual(
                    self._persisted_settings()["background_mode"],
                    expected,
                )

            for background_id in BACKGROUND_IDS:
                card = app._background_cards[background_id]["card"]
                self.assertEqual(card.cget("bg"), CARD_BG)

    def test_ui_zoom_rebuilds_controls_without_restarting_worker(self) -> None:
        with self._create_app(idle=True) as app:
            generation = app._worker_generation
            app._worker_state = "running"
            app._restore_ui_state()
            old_capture_button = app.capture_button

            app._zoom_ui(1)

            self.assertEqual(app._worker_generation, generation)
            self.assertIsNot(app.capture_button, old_capture_button)
            self.assertTrue(app.capture_button.winfo_exists())
            self.assertEqual(str(app.capture_button.cget("state")), tk.NORMAL)
            self.assertEqual(app.zoom_percent_var.get(), "110%")
            self.assertEqual(self._persisted_settings()["ui_scale"], 1.1)
            for sequence in (
                "<Control-KeyPress-plus>",
                "<Control-KeyPress-equal>",
                "<Control-KeyPress-minus>",
                "<Control-KeyPress-0>",
            ):
                self.assertTrue(app.root.bind(sequence))

            app._request_capture()
            self.assertTrue(app._capture_pending)
            self.assertTrue(app._capture_event.is_set())
            self.assertEqual(str(app.capture_button.cget("state")), tk.DISABLED)
            app._capture_pending = False
            app._capture_event.clear()
            app._restore_ui_state()

            app._zoom_ui(1)
            self.assertEqual(app._settings_snapshot().ui_scale, 1.2)
            self.assertEqual(str(app.zoom_in_button.cget("state")), tk.DISABLED)
            self.assertEqual(str(app.zoom_out_button.cget("state")), tk.NORMAL)
            app._zoom_ui(1)
            self.assertEqual(app._settings_snapshot().ui_scale, 1.2)
            self.assertEqual(self._persisted_settings()["ui_scale"], 1.2)

            app._reset_zoom()
            self.assertEqual(app._settings_snapshot().ui_scale, 1.0)
            self.assertEqual(app.zoom_percent_var.get(), "100%")
            self.assertEqual(str(app.zoom_in_button.cget("state")), tk.NORMAL)
            self.assertEqual(str(app.zoom_out_button.cget("state")), tk.NORMAL)
            self.assertEqual(self._persisted_settings()["ui_scale"], 1.0)

            self.assertEqual(app._on_zoom_in_key(None), "break")
            self.assertEqual(app._settings_snapshot().ui_scale, 1.1)
            self.assertEqual(app._on_zoom_out_key(None), "break")
            self.assertEqual(app._settings_snapshot().ui_scale, 1.0)
            app._zoom_ui(1)
            self.assertEqual(app._on_zoom_reset_key(None), "break")
            self.assertEqual(app._settings_snapshot().ui_scale, 1.0)

            app._zoom_ui(-1)
            self.assertEqual(app._settings_snapshot().ui_scale, 0.9)
            self.assertEqual(str(app.zoom_out_button.cget("state")), tk.DISABLED)
            self.assertEqual(str(app.zoom_in_button.cget("state")), tk.NORMAL)
            app._zoom_ui(-1)
            self.assertEqual(app._settings_snapshot().ui_scale, 0.9)
            self.assertEqual(self._persisted_settings()["ui_scale"], 0.9)
            self.assertEqual(app._worker_generation, generation)

    def test_preview_adapts_to_available_space_and_keeps_ratio(self) -> None:
        with self._create_app(idle=True) as app:
            frame = np.zeros((540, 960, 3), dtype=np.uint8)
            frame[:, :, 1] = 90
            app._update_preview_display(frame)
            self.assertEqual(app._last_preview_image.size, app._preview_size)

            small = app._fit_preview_to_window(body_width=700, body_height=450)
            large = app._fit_preview_to_window(body_width=1500, body_height=800)
            assert small is not None and large is not None
            self.assertGreater(large[0], small[0])

            for body_width, body_height in (
                (700, 450),
                (982, 500),
                (1500, 800),
                (4000, 3000),
            ):
                with self.subTest(body_width=body_width, body_height=body_height):
                    size = app._fit_preview_to_window(
                        body_width=body_width,
                        body_height=body_height,
                    )
                    assert size is not None
                    available_width = max(
                        1,
                        body_width - app._s(RAIL_WIDTH) - app._s(RAIL_GAP),
                    )
                    vertical_extra = (
                        app._s(STATUS_STRIP_HEIGHT)
                        + app._s(5)
                        + app._s(ACTION_BAR_HEIGHT)
                        + app._s(6)
                        + app._s(HINT_BAR_HEIGHT)
                    )
                    available_height = max(1, body_height - vertical_extra)
                    self.assertLessEqual(size[0], available_width)
                    self.assertLessEqual(size[1], available_height)
                    self.assertLessEqual(size[0], 1280)
                    self.assertLessEqual(abs(size[0] * 9 - size[1] * 16), 16)
                    self.assertEqual(app._preview_size, size)
                    self.assertEqual(int(app._preview_shell.cget("width")), size[0])
                    self.assertEqual(int(app._preview_shell.cget("height")), size[1])
                    self.assertEqual(app._last_preview_image.size, size)

            self.assertEqual(
                app._fit_preview_to_window(body_width=4000, body_height=3000),
                (1280, 720),
            )

    def test_minimum_window_requested_layout_fits_every_ui_scale(self) -> None:
        with self._create_app(idle=True) as app:
            min_width, _min_height = WINDOW_MIN_SIZE
            for scale in UI_SCALES:
                with self.subTest(scale=scale):
                    app._set_ui_scale(scale)
                    app.root.update_idletasks()
                    header = app._header_inner
                    self.assertIsNotNone(header)
                    assert header is not None
                    self.assertEqual(int(app._header.cget("height")), app._s(HEADER_HEIGHT))
                    visible_header_widgets = [
                        child
                        for child in header.winfo_children()
                        if child.winfo_manager()
                    ]
                    required_width = sum(
                        child.winfo_reqwidth() for child in visible_header_widgets
                    )
                    available_header_width = min_width - 2 * app._s(WINDOW_MARGIN)
                    self.assertLessEqual(required_width, available_header_width)

                    body_width = min_width - 2 * app._s(WINDOW_MARGIN)
                    preview = app._fit_preview_to_window(
                        body_width=body_width,
                        body_height=500,
                    )
                    assert preview is not None
                    self.assertGreaterEqual(preview[0], 320)
                    self.assertGreaterEqual(preview[1], 180)
                    if scale == UI_SCALES[0]:
                        self.assertEqual(
                            str(app.zoom_out_button.cget("state")),
                            tk.DISABLED,
                        )
                    if scale == UI_SCALES[-1]:
                        self.assertEqual(
                            str(app.zoom_in_button.cget("state")),
                            tk.DISABLED,
                        )

    def test_workspace_is_centered_and_sidebar_matches_preview_column_height(self) -> None:
        with self._create_app(idle=True) as app:
            app.root.update_idletasks()
            size = app._fit_preview_to_window(body_width=1500, body_height=900)
            assert size is not None
            expected_header_width = size[0] + app._s(RAIL_GAP) + app._s(RAIL_WIDTH)
            max_rail_height = (
                size[1]
                + app._s(STATUS_STRIP_HEIGHT)
                + app._s(5)
                + app._s(ACTION_BAR_HEIGHT)
                + app._s(6)
                + app._s(HINT_BAR_HEIGHT)
            )
            expected_rail_height = max_rail_height
            self.assertEqual(int(app._header_inner.cget("width")), expected_header_width)
            self.assertEqual(int(app._settings_rail.cget("width")), app._s(RAIL_WIDTH))
            self.assertEqual(int(app._settings_rail.cget("height")), expected_rail_height)
            pack_info = app._workspace.pack_info()
            self.assertEqual(pack_info["anchor"], "center")
            self.assertTrue(bool(int(pack_info["expand"])))

    def test_fonts_are_larger_and_follow_ui_scale(self) -> None:
        with self._create_app(idle=True) as app:
            def font_pixels(widget: tk.Widget) -> int:
                match = re.search(r"-(\d+)", str(widget.cget("font")))
                self.assertIsNotNone(match)
                assert match is not None
                return int(match.group(1))

            records = []
            for scale in UI_SCALES:
                app._set_ui_scale(scale)
                app.root.update_idletasks()
                card_name = next(iter(app._background_cards.values()))["name"]
                records.append(
                    (
                        scale,
                        font_pixels(app.capture_button),
                        font_pixels(app.status_pill),
                        font_pixels(card_name),
                        int(app._settings_rail.cget("width")),
                        int(app._header.cget("height")),
                    )
                )
            for previous, current in zip(records, records[1:]):
                self.assertLess(previous[1], current[1])
                self.assertLess(previous[2], current[2])
                self.assertLess(previous[3], current[3])
                self.assertLess(previous[4], current[4])
                self.assertLess(previous[5], current[5])
            baseline = {round(row[0], 1): row[1:] for row in records}[1.0]
            self.assertGreaterEqual(baseline[0], 18)
            self.assertGreaterEqual(baseline[1], 15)
            self.assertGreaterEqual(baseline[2], 14)

    def test_background_pages_reach_all_options_without_changing_selection(self) -> None:
        with self._create_app(idle=True) as app:
            def visible_ids():
                return [
                    key for key, item in app._background_cards.items()
                    if item["card"].winfo_manager() == "grid"
                ]

            initial = app._settings_snapshot()
            seen = []
            for button in app._background_page_buttons:
                button.invoke()
                self.assertLessEqual(len(visible_ids()), 3)
                seen.extend(visible_ids())
            self.assertEqual(seen, list(BACKGROUND_IDS))
            self.assertEqual(app._settings_snapshot(), initial)
            for key in reversed(BACKGROUND_IDS):
                app._select_background(key)
                self.assertIn(key, visible_ids())
                self.assertEqual(app._settings_snapshot().background_id, key)
            app._select_background(BACKGROUND_IDS[-1])
            app._set_ui_scale(1.2)
            self.assertIn(BACKGROUND_IDS[-1], visible_ids())

    def test_sidebar_content_fits_width_and_default_height(self) -> None:
        with self._create_app(idle=True) as app:
            for scale in UI_SCALES:
                with self.subTest(scale=scale):
                    app._set_ui_scale(scale)
                    app.root.update_idletasks()
                    canvas_width = (
                        int(app._settings_rail.cget("width"))
                        - 2
                        - app._s(12)
                    )
                    self.assertLessEqual(app._rail_inner.winfo_reqwidth(), canvas_width)

            app._set_ui_scale(1.0)
            app.root.update_idletasks()
            root_width, root_height = (
                int(part) for part in WINDOW_GEOMETRY.split("x", 1)
            )
            body_width = root_width - 2 * app._s(WINDOW_MARGIN)
            body_height = root_height - (
                app._s(10)
                + app._s(HEADER_HEIGHT)
                + app._s(4)
                + app._s(14)
            )
            size = app._fit_preview_to_window(
                body_width=body_width,
                body_height=body_height,
            )
            assert size is not None
            canvas_height = (
                size[1]
                + app._s(STATUS_STRIP_HEIGHT)
                + app._s(5)
                + app._s(ACTION_BAR_HEIGHT)
                + app._s(6)
                + app._s(HINT_BAR_HEIGHT)
                - 2
            )
            self.assertLessEqual(app._rail_inner.winfo_reqheight(), canvas_height)

    def test_action_and_status_bars_fit_every_ui_scale(self) -> None:
        with self._create_app(idle=True) as app:
            for scale in UI_SCALES:
                with self.subTest(scale=scale):
                    app._set_ui_scale(scale)
                    app.root.update_idletasks()
                    button_row = app._action_button_row
                    hint_bar = app._hint_bar
                    status_strip = app._status_strip
                    self.assertEqual(
                        int(button_row.cget("height")),
                        app._s(ACTION_BAR_HEIGHT),
                    )
                    self.assertEqual(
                        int(hint_bar.cget("height")),
                        app._s(HINT_BAR_HEIGHT),
                    )
                    self.assertEqual(
                        int(status_strip.cget("height")),
                        app._s(STATUS_STRIP_HEIGHT),
                    )
                    button_need = max(
                        child.winfo_reqheight()
                        for child in button_row.winfo_children()
                        if child.winfo_manager()
                    )
                    self.assertLessEqual(
                        button_need,
                        app._s(ACTION_BAR_HEIGHT) + 1,
                    )
                    hint_need = app._hint_label.winfo_reqheight() + 2 * app._s(2)
                    self.assertLessEqual(
                        hint_need,
                        app._s(HINT_BAR_HEIGHT) + 1,
                    )
                    status_need = (
                        sum(
                            child.winfo_reqheight()
                            for child in status_strip.winfo_children()
                            if child.winfo_manager()
                        )
                        + app._s(1)
                    )
                    self.assertLessEqual(
                        status_need,
                        app._s(STATUS_STRIP_HEIGHT) + 1,
                    )

    def test_error_action_swaps_in_retry_without_overlapping_at_narrowest_layout(self) -> None:
        with self._create_app(idle=True) as app:
            app._set_ui_scale(1.2)
            app.root.update_idletasks()
            min_body_width = WINDOW_MIN_SIZE[0] - 2 * app._s(WINDOW_MARGIN)
            preview = app._fit_preview_to_window(
                body_width=min_body_width,
                body_height=500,
            )
            assert preview is not None
            action_gap = app._s(14)
            normal_width = (
                app.capture_button.winfo_reqwidth()
                + app.open_folder_button.winfo_reqwidth()
                + action_gap
            )
            self.assertLessEqual(normal_width, preview[0])

            app._handle_worker_error({"message": "test error"})
            app.root.update_idletasks()
            self.assertEqual(app.capture_button.winfo_manager(), "")
            self.assertEqual(app.retry_button.winfo_manager(), "pack")
            error_width = (
                app.retry_button.winfo_reqwidth()
                + app.open_folder_button.winfo_reqwidth()
                + action_gap
            )
            self.assertLessEqual(error_width, preview[0])

            app._worker_state = "starting"
            app._sync_primary_action()
            app.root.update_idletasks()
            self.assertEqual(app.capture_button.winfo_manager(), "pack")
            self.assertEqual(app.retry_button.winfo_manager(), "")

    def test_help_window_scales_fits_work_area_and_scrolls_when_needed(self) -> None:
        with self._create_app(idle=True) as app:
            app.root.deiconify()
            app.root.geometry("1280x700+0+0")
            app.root.update()

            def find_scrollbars(widget: tk.Widget) -> list[tk.Widget]:
                found: list[tk.Widget] = []
                for child in widget.winfo_children():
                    if child.winfo_class() == "Scrollbar":
                        found.append(child)
                    found.extend(find_scrollbars(child))
                return found

            work_area = (100, 50, 1800, 1100)
            for scale in UI_SCALES:
                with self.subTest(scale=scale, mode="tall-screen"):
                    app._set_ui_scale(scale)
                    app.root.update_idletasks()
                    with patch(
                        "studio.m1_app.get_screen_work_area",
                        return_value=work_area,
                    ):
                        app._show_help()
                        app.root.update_idletasks()
                        app.root.update()
                    window = app._help_window
                    assert window is not None
                    margin = app._s(HELP_SCREEN_MARGIN)
                    left, top, right, bottom = work_area
                    self.assertGreaterEqual(window.winfo_x(), left + margin)
                    self.assertGreaterEqual(window.winfo_y(), top + margin)
                    self.assertLessEqual(
                        window.winfo_x() + window.winfo_width(),
                        right - margin,
                    )
                    self.assertLessEqual(
                        window.winfo_y() + window.winfo_height() + HELP_WINDOW_CHROME,
                        bottom - margin,
                    )
                    self.assertEqual(
                        window.winfo_width(),
                        min(app._s(HELP_WIDTH), right - left - 2 * margin),
                    )
                    self.assertTrue(
                        all(
                            not scrollbar.winfo_manager()
                            for scrollbar in find_scrollbars(window)
                        )
                    )
                    app._close_help()

            with self.subTest(scale=1.2, mode="small-screen"):
                app._set_ui_scale(1.2)
                app.root.update_idletasks()
                small_area = (0, 0, 1366, 768)
                with patch(
                    "studio.m1_app.get_screen_work_area",
                    return_value=small_area,
                ):
                    app._show_help()
                    app.root.update_idletasks()
                    app.root.update()
                window = app._help_window
                assert window is not None
                margin = app._s(HELP_SCREEN_MARGIN)
                self.assertLessEqual(
                    window.winfo_height() + HELP_WINDOW_CHROME + 2 * margin,
                    768,
                )
                self.assertTrue(
                    any(
                        scrollbar.winfo_manager() == "pack"
                        for scrollbar in find_scrollbars(window)
                    )
                )
                app._close_help()

    @staticmethod
    def _pump_until(app: M1Application, predicate, timeout: float = 5.0) -> bool:
        deadline = time.perf_counter() + timeout
        while time.perf_counter() < deadline:
            try:
                app.root.update()
            except Exception:
                return bool(predicate())
            if predicate():
                return True
            time.sleep(0.01)
        return bool(predicate())


if __name__ == "__main__":
    unittest.main()
