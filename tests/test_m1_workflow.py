from __future__ import annotations

import json
import time
import tkinter as tk
import unittest
from contextlib import contextmanager
from unittest.mock import patch

import cv2
import numpy as np

from studio.catalog import ACCESSORY_IDS, BACKGROUND_IDS
from studio.m1_app import (
    BACKGROUND_MODE_CYCLE,
    CARD_BG,
    CARD_DISABLED_BG,
    FLASH_ALPHAS,
    FLASH_STEP_MS,
    PRIMARY_COLOR,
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

    @contextmanager
    def _create_app(self, *, idle: bool = False):
        with (
            patch("studio.m1_app.VisionProcessor", FakeVisionProcessor),
            patch("studio.m1_app.CameraReader", FakeCameraReader),
            patch("studio.m1_app.SETTINGS_PATH", self.settings_path),
            patch("studio.m1_app.PHOTOS_DIR", self.photos_dir),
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
                app._closing = True
                app._cancel_polling(keep_events=False)
                try:
                    app.root.destroy()
                except Exception:
                    pass

    def _persisted_settings(self) -> dict:
        return json.loads(self.settings_path.read_text(encoding="utf-8"))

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
            self.assertLessEqual(len(FLASH_ALPHAS) * FLASH_STEP_MS, 180)
            self.assertTrue(self._pump_until(app, lambda: not app._flash_active, timeout=1.0))
            self.assertIsNone(app._flash_job)
            self.assertIs(app._photo, app._last_preview_photo)
            assert app._last_photo_path is not None
            saved = cv2.imread(str(app._last_photo_path), cv2.IMREAD_COLOR)
            self.assertIsNotNone(saved)
            assert saved is not None
            self.assertEqual(saved.shape, (540, 960, 3))

            app._on_window_close()
            self.assertTrue(
                self._pump_until(app, lambda: not app._worker_active, timeout=3.0)
            )
            self.assertFalse(app._worker_active)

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
                        body_width - app._s(380) - app._s(24),
                    )
                    vertical_extra = (
                        app._s(48)
                        + app._s(5)
                        + app._s(64)
                        + app._s(6)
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
                    header = app.root.winfo_children()[0]
                    visible_header_widgets = [
                        child
                        for child in header.winfo_children()
                        if child.winfo_manager()
                    ]
                    required_width = sum(
                        child.winfo_reqwidth() for child in visible_header_widgets
                    )
                    available_header_width = min_width - 2 * app._s(24)
                    self.assertLessEqual(required_width, available_header_width)

                    body_width = min_width - 2 * app._s(24)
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
