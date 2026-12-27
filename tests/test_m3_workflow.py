from __future__ import annotations

import gc
import time
import unittest
from contextlib import contextmanager, nullcontext
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from PIL import Image

from studio.app_metadata import APP_STAGE, M3_WINDOW_TITLE
from studio.frames import render_framed_photo
from studio.m3_app import (
    M3Application,
    WINDOW_FRAME_ALLOWANCE_X,
    WINDOW_FRAME_ALLOWANCE_Y,
    WINDOW_HEIGHT,
    WINDOW_WIDTH,
    compute_m3_window_layout,
)
from tests.helpers import make_test_directory, remove_test_directory
from tests.test_m1_workflow import (
    FakeCameraReader,
    FakeVisionProcessor,
    RecordingFakeCameraReader,
)


class M3WorkflowTests(unittest.TestCase):
    def setUp(self) -> None:
        self.directory = make_test_directory()
        self.settings_path = self.directory / "settings.json"
        self.photos_dir = self.directory / "photos"
        self.report_path = self.directory / "m2_report.json"
        self.collages_dir = self.directory / "collages"

    def tearDown(self) -> None:
        remove_test_directory(self.directory)
        gc.collect()

    @contextmanager
    def _create_app(
        self,
        *,
        camera_class=FakeCameraReader,
        work_area: tuple[int, int, int, int] | None = None,
    ):
        layout_patch = (
            patch("studio.m3_app.m3_ui_work_area", return_value=work_area)
            if work_area is not None
            else nullcontext()
        )
        with (
            patch("studio.m1_app.VisionProcessor", FakeVisionProcessor),
            patch("studio.m1_app.CameraReader", camera_class),
            patch("studio.m1_app.SETTINGS_PATH", self.settings_path),
            patch("studio.m1_app.PHOTOS_DIR", self.photos_dir),
            patch("studio.m1_app.M2_REPORT_PATH", self.report_path),
            patch("studio.m3_app.COLLAGES_DIR", self.collages_dir),
            layout_patch,
        ):
            app = M3Application()
            app.root.withdraw()
            app.root.update_idletasks()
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

    @staticmethod
    def _pump_until(app: M3Application, predicate, timeout: float = 5.0) -> bool:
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

    def _pump_for(self, app: M3Application, seconds: float) -> None:
        deadline = time.perf_counter() + seconds
        while time.perf_counter() < deadline:
            try:
                app.root.update()
            except Exception:
                return
            time.sleep(0.01)

    @staticmethod
    def _navigate_to_capture(app: M3Application, style_id: str = "cherry") -> None:
        app._activate_hotspot("home_start")
        app._activate_hotspot("guide_ack")
        style_type = "duo" if style_id in {"tape", "cherry", "soda"} else "solo"
        app._activate_hotspot(f"type:{style_type}")
        app._activate_hotspot("select")
        app._activate_hotspot(f"style:{style_id}")
        app._activate_hotspot("enter")

    def test_m3_entry_metadata_and_launcher_are_separate_from_m2(self) -> None:
        import app_m3

        self.assertEqual(APP_STAGE, "M2")
        self.assertEqual(app_m3.WINDOW_TITLE, M3_WINDOW_TITLE)
        self.assertIn("M3", app_m3.WINDOW_TITLE)
        self.assertEqual(
            app_m3.MUTEX_NAME,
            "Local\\JingJianVirtualPhotoStudioM3",
        )
        self.assertEqual(app_m3.STARTUP_ERROR_FILENAME, "m3_startup_error.txt")
        launcher = (
            Path(__file__).resolve().parents[1] / "run_m3.bat"
        ).read_text(encoding="utf-8")
        self.assertIn("app_m3.py", launcher)
        self.assertIn("PYTHONUTF8=1", launcher)

    def test_window_layout_scales_with_desktop_work_area(self) -> None:
        work_areas = (
            (0, 0, 2560, 1528),
            (0, 0, 1920, 1040),
            (0, 0, 1366, 728),
            (0, 0, 3840, 2120),
        )
        layouts = {area: compute_m3_window_layout(area) for area in work_areas}
        for (left, top, right, bottom), (width, height, x, y, scale) in layouts.items():
            self.assertGreaterEqual(x, left)
            self.assertGreaterEqual(y, top)
            self.assertLessEqual(x + width + WINDOW_FRAME_ALLOWANCE_X, right)
            self.assertLessEqual(y + height + WINDOW_FRAME_ALLOWANCE_Y, bottom)
            self.assertAlmostEqual(width / height, WINDOW_WIDTH / WINDOW_HEIGHT, delta=0.002)
            self.assertGreater(scale, 0.0)

        big = layouts[(0, 0, 2560, 1528)]
        self.assertGreater(big[0], WINDOW_WIDTH * 1.5)
        self.assertGreater(big[1], WINDOW_HEIGHT * 1.5)
        self.assertLessEqual(layouts[(0, 0, 3840, 2120)][4], 2.0 + 1e-9)
        normal = layouts[(0, 0, 1920, 1040)]
        self.assertGreater(normal[0], WINDOW_WIDTH)
        self.assertGreater(normal[1], WINDOW_HEIGHT)
        small = layouts[(0, 0, 1366, 728)]
        self.assertLess(small[0], WINDOW_WIDTH)
        self.assertLess(small[1], WINDOW_HEIGHT)

    def test_large_desktop_window_renders_scaled_stage_and_maps_pointer_clicks(self) -> None:
        work_area = (0, 0, 2560, 1528)
        expected_width, expected_height, _, _, expected_scale = compute_m3_window_layout(
            work_area
        )
        with self._create_app(work_area=work_area) as app:
            self.assertEqual(
                (app._m3_window_width, app._m3_window_height),
                (expected_width, expected_height),
            )
            self.assertAlmostEqual(app._m3_window_scale, expected_scale, places=6)
            self.assertEqual(int(app._canvas.cget("width")), expected_width)
            self.assertEqual(int(app._canvas.cget("height")), expected_height)
            self.assertIsNotNone(app._m3_base_photo)
            assert app._m3_base_photo is not None
            self.assertEqual(
                (app._m3_base_photo.width(), app._m3_base_photo.height()),
                (expected_width, expected_height),
            )
            preview_left, preview_top, preview_right, preview_bottom = (
                app._m3_scaled_preview_box()
            )
            scaled_preview = app._m3_scale_preview_image(
                Image.new("RGB", (760, 532), (250, 220, 230))
            )
            self.assertEqual(
                scaled_preview.size,
                (preview_right - preview_left, preview_bottom - preview_top),
            )
            self.assertAlmostEqual(app._m3_scale_x, expected_width / WINDOW_WIDTH)
            self.assertAlmostEqual(app._m3_scale_y, expected_height / WINDOW_HEIGHT)

            home_start = next(item for item in app._hotspots if item.id == "home_start")
            cx = (home_start.box[0] + home_start.box[2]) // 2
            cy = (home_start.box[1] + home_start.box[3]) // 2
            wx, wy = app._m3_design_point(cx, cy)
            mapped_x, mapped_y = app._m3_window_point(wx, wy)
            self.assertLessEqual(abs(mapped_x - cx), 1)
            self.assertLessEqual(abs(mapped_y - cy), 1)
            click = SimpleNamespace(x=wx, y=wy)
            app._on_mouse_press(click)
            app._on_mouse_release(click)
            self.assertEqual(app._page, "guide")

    def test_home_does_not_start_camera_and_space_does_not_skip_pages(self) -> None:
        RecordingFakeCameraReader.init_records.clear()
        with self._create_app(camera_class=RecordingFakeCameraReader) as app:
            self.assertEqual(app.root.title(), M3_WINDOW_TITLE)
            self.assertEqual(app._page, "home")
            self.assertIsNone(app._start_worker_job)
            self._pump_for(app, 0.25)
            self.assertFalse(app._worker_active)
            self.assertEqual(app._worker_generation, 0)
            self.assertEqual(RecordingFakeCameraReader.init_records, [])
            self.assertIn("home_start", {item.id for item in app._hotspots})

            space = SimpleNamespace(keysym="space")
            app._on_key_press(space)
            self.assertEqual(app._page, "guide")
            app._on_key_release_space(space)
            self.assertEqual(app._page, "guide")

            app._on_key_press(space)
            self.assertEqual(app._page, "frame_type")
            app._on_key_release_space(space)
            self.assertEqual(app._page, "frame_type")

    def test_navigation_reaches_capture_and_only_then_starts_worker(self) -> None:
        RecordingFakeCameraReader.init_records.clear()
        with self._create_app(camera_class=RecordingFakeCameraReader) as app:
            app._activate_hotspot("home_start")
            self.assertEqual(app._page, "guide")
            app._activate_hotspot("guide_ack")
            self.assertEqual(app._page, "frame_type")

            app._activate_hotspot("type_next")
            self.assertGreater(app._type_scroll, 0)
            app._activate_hotspot("type:duo")
            self.assertEqual(app._selected_type_id, "duo")
            app._activate_hotspot("select")
            self.assertEqual(app._page, "frame_style")
            app._activate_hotspot("style:cherry")
            self.assertEqual(app._selected_style_id, "cherry")
            self.assertFalse(app._worker_active)

            app._activate_hotspot("enter")
            self.assertEqual(app._page, "capture")
            self.assertEqual(app._session_style_id, "cherry")
            self.assertEqual(len(app._capture_slots), 2)
            self.assertTrue(app._worker_active)
            self.assertTrue(
                self._pump_until(app, lambda: app._worker_state == "running")
            )
            self.assertTrue(RecordingFakeCameraReader.init_records)

    def test_leave_capture_releases_camera_and_fast_reentry_restarts_once(self) -> None:
        cameras = []

        class SessionCamera(FakeCameraReader):
            def __init__(self, *args, **kwargs) -> None:
                super().__init__(*args, **kwargs)
                cameras.append(self)

        with self._create_app(camera_class=SessionCamera) as app:
            self._navigate_to_capture(app)
            self.assertTrue(self._pump_until(app, lambda: app._worker_state == "running"))
            app._leave_capture_back()
            self.assertTrue(app._stop_event.is_set())
            # Return before Tk can process the old worker_stopped event.
            app._enter_capture()
            self.assertTrue(self._pump_until(
                app, lambda: len(cameras) == 2 and app._worker_state == "running"
            ))
            self.assertTrue(cameras[0].closed)
            self.assertFalse(cameras[1].closed)
            app._go_home()
            self.assertTrue(self._pump_until(app, lambda: not app._worker_active))
            self.assertTrue(cameras[1].closed)
            self.assertEqual(len(cameras), 2)
            self.assertIsNone(app._m3_live_array)
            self.assertIsNone(app._last_preview_frame)

    def test_capture_two_slots_saves_framed_photo_and_retake_resets_session(self) -> None:
        with self._create_app() as app:
            self._navigate_to_capture(app, "cherry")
            self.assertTrue(
                self._pump_until(app, lambda: app._worker_state == "running")
            )
            generation = app._worker_generation

            app._activate_capture_hotspot("mode:blur")
            self.assertEqual(app._settings_snapshot().background_mode, "blur")
            app._activate_capture_hotspot("deck_next")
            self.assertGreaterEqual(app._deck_scroll["background"], 1)
            app._activate_capture_hotspot("bg:pastel_bedroom")
            settings = app._settings_snapshot()
            self.assertEqual(settings.background_mode, "replace")
            self.assertEqual(settings.background_id, "pastel_bedroom")
            app._activate_capture_hotspot("mode:original")
            app._activate_capture_hotspot("deck_tab:effects")
            app._activate_capture_hotspot("acc:aviator")
            self.assertEqual(app._settings_snapshot().accessory_id, "aviator")
            self.assertTrue(app._settings_snapshot().glasses_enabled)
            app._activate_capture_hotspot("person:multi")
            self.assertEqual(app._settings_snapshot().glasses_mode, "multi")
            self.assertEqual(app._worker_generation, generation)

            app._on_capture_primary()
            self.assertTrue(
                self._pump_until(
                    app,
                    lambda: app._filled_count() == 1 and not app._capture_pending,
                )
            )
            first_path = app._capture_slots[0]
            self.assertIsNotNone(first_path)
            assert first_path is not None
            self.assertTrue(first_path.is_file())
            self.assertIs(app._last_framed_path, None)

            app._on_capture_primary()
            self.assertTrue(
                self._pump_until(
                    app,
                    lambda: app._filled_count() == 2
                    and app._last_framed_path is not None
                    and not app._capture_pending,
                )
            )
            saved_path = app._last_framed_path
            self.assertIsNotNone(saved_path)
            assert saved_path is not None
            self.assertTrue(saved_path.is_file())
            self.assertEqual(saved_path.parent, self.collages_dir)
            self.assertTrue(saved_path.name.startswith("framed_"))
            self.assertEqual(saved_path.suffix, ".png")
            expected_size = render_framed_photo(
                "cherry",
                [None, None],
                target_long_edge=1600,
            ).size
            with Image.open(saved_path) as saved:
                self.assertEqual(saved.format, "PNG")
                self.assertEqual(saved.mode, "RGB")
                self.assertEqual(saved.size, expected_size)
            self.assertIsNotNone(app._result_image)
            self.assertEqual(app._page, "capture")
            self.assertIn("capture_primary", {item.id for item in app._hotspots})

            app._on_capture_primary()
            self.assertEqual(app._page, "result")
            result_ids = {item.id for item in app._hotspots}
            self.assertTrue(
                {"result_collage", "result_folder", "result_retake", "result_home"}
                <= result_ids
            )

            app._activate_hotspot("result_retake")
            self.assertEqual(app._page, "capture")
            self.assertEqual(app._filled_count(), 0)
            self.assertTrue(all(path is None for path in app._capture_slots))
            self.assertIsNone(app._last_framed_path)
            self.assertIsNone(app._result_image)

            app._go_home()
            self.assertEqual(app._page, "home")
            self.assertIsNone(app._session_style_id)
            self.assertEqual(app._capture_slots, [])

    def test_single_slot_retake_replaces_only_selected_slot_and_regenerates_frame(self) -> None:
        with self._create_app() as app:
            self._navigate_to_capture(app, "cherry")
            self.assertTrue(
                self._pump_until(app, lambda: app._worker_state == "running")
            )
            self.assertEqual(app._filled_count(), 0)
            self.assertIsNone(app._selected_slot)
            self.assertIsNone(app._replacement_target)

            app._activate_capture_hotspot("slot:0")
            self.assertIsNone(app._selected_slot)

            app._on_capture_primary()
            self.assertTrue(
                self._pump_until(
                    app,
                    lambda: app._filled_count() == 1 and not app._capture_pending,
                )
            )
            self.assertIn("slot:0", {item.id for item in app._hotspots})
            self.assertNotIn("slot:1", {item.id for item in app._hotspots})
            app._activate_capture_hotspot("slot:1")
            self.assertIsNone(app._selected_slot)

            app._on_capture_primary()
            self.assertTrue(
                self._pump_until(
                    app,
                    lambda: app._filled_count() == 2
                    and app._last_framed_path is not None
                    and not app._capture_pending,
                )
            )
            original_paths = list(app._capture_slots)
            original_framed = app._last_framed_path
            original_result = app._result_image
            original_second_image = app._slot_images[1]
            original_second_array = app._slot_preview_arrays[1]
            self.assertTrue(all(path is not None for path in original_paths))
            self.assertIsNotNone(original_framed)
            self.assertIsNotNone(original_result)
            self.assertIsNotNone(original_second_image)
            self.assertIsNotNone(original_second_array)
            photo_count = app._photo_count

            app._activate_hotspot("slot:0")
            self.assertEqual(app._selected_slot, 0)
            self.assertIsNone(app._replacement_target)
            hotspots = {item.id: item for item in app._hotspots}
            self.assertIn("retake_selected", hotspots)
            self.assertIn("clear_selection", hotspots)
            self.assertTrue(hotspots["retake_selected"].enabled)
            self.assertTrue(hotspots["clear_selection"].enabled)
            self.assertNotIn("cancel_replacement", hotspots)
            self.assertTrue(hotspots["capture_primary"].enabled)

            app._activate_hotspot("slot:0")
            self.assertIsNone(app._selected_slot)
            ids = {item.id for item in app._hotspots}
            self.assertNotIn("retake_selected", ids)
            self.assertNotIn("clear_selection", ids)

            app._activate_hotspot("slot:0")
            app._activate_hotspot("slot:1")
            self.assertEqual(app._selected_slot, 1)
            app._activate_hotspot("clear_selection")
            self.assertIsNone(app._selected_slot)
            self.assertIsNone(app._replacement_target)

            app._on_capture_primary()
            self.assertEqual(app._page, "result")
            self.assertEqual(app._photo_count, photo_count)
            self.assertEqual(list(app._capture_slots), original_paths)
            ids = {item.id for item in app._hotspots}
            self.assertIn("result_retake_single", ids)
            self.assertIn("result_retake", ids)
            app._activate_hotspot("result_retake_single")
            self.assertEqual(app._page, "capture")
            self.assertEqual(app._filled_count(), 2)
            self.assertEqual(list(app._capture_slots), original_paths)
            self.assertIs(app._last_framed_path, original_framed)
            self.assertIs(app._result_image, original_result)
            self.assertIsNone(app._selected_slot)
            self.assertIsNone(app._replacement_target)

            app._activate_hotspot("slot:0")
            app._activate_hotspot("retake_selected")
            self.assertEqual(app._replacement_target, 0)
            hotspots = {item.id: item for item in app._hotspots}
            self.assertIn("cancel_replacement", hotspots)
            self.assertIn("clear_selection", hotspots)
            self.assertNotIn("retake_selected", hotspots)
            self.assertFalse(hotspots["slot:0"].enabled)
            self.assertFalse(hotspots["slot:1"].enabled)
            self.assertTrue(hotspots["capture_primary"].enabled)

            app._activate_hotspot("cancel_replacement")
            self.assertIsNone(app._replacement_target)
            self.assertEqual(app._selected_slot, 0)
            app._activate_hotspot("clear_selection")
            self.assertIsNone(app._selected_slot)

            app._activate_hotspot("slot:0")
            app._activate_hotspot("retake_selected")
            self.assertEqual(app._replacement_target, 0)

            app._activate_hotspot("capture_primary")
            self.assertTrue(
                self._pump_until(
                    app,
                    lambda: app._photo_count == photo_count + 1
                    and app._replacement_target is None
                    and app._last_framed_path is not None
                    and app._last_framed_path != original_framed
                    and not app._capture_pending,
                    timeout=10.0,
                )
            )
            replacement_path = app._capture_slots[0]
            self.assertIsNotNone(replacement_path)
            assert replacement_path is not None
            self.assertNotEqual(replacement_path, original_paths[0])
            self.assertTrue(replacement_path.is_file())
            self.assertEqual(app._capture_slots[1], original_paths[1])
            self.assertIs(app._slot_images[1], original_second_image)
            self.assertIs(app._slot_preview_arrays[1], original_second_array)
            self.assertIsNotNone(app._slot_images[0])
            self.assertEqual(app._filled_count(), 2)

            replacement_framed = app._last_framed_path
            self.assertIsNotNone(replacement_framed)
            assert replacement_framed is not None
            self.assertNotEqual(replacement_framed, original_framed)
            self.assertEqual(replacement_framed.parent, self.collages_dir)
            self.assertTrue(replacement_framed.name.startswith("framed_"))
            self.assertTrue(replacement_framed.is_file())
            self.assertIsNotNone(original_framed)
            assert original_framed is not None
            self.assertTrue(original_framed.is_file())
            self.assertIsNotNone(app._result_image)
            self.assertIsNot(app._result_image, original_result)
            self.assertIsNone(app._selected_slot)
            self.assertIsNone(app._replacement_target)
            self.assertEqual(app._page, "capture")
            self.assertEqual(app._photo_count, photo_count + 1)

            ids = {item.id for item in app._hotspots}
            self.assertIn("slot:0", ids)
            self.assertIn("slot:1", ids)
            self.assertIn("capture_primary", ids)
            self.assertNotIn("retake_selected", ids)
            self.assertNotIn("cancel_replacement", ids)

            app._on_capture_primary()
            self.assertEqual(app._page, "result")
            ids = {item.id for item in app._hotspots}
            self.assertIn("result_retake", ids)
            app._activate_hotspot("result_retake")
            self.assertEqual(app._page, "capture")
            self.assertEqual(app._filled_count(), 0)
            self.assertTrue(all(path is None for path in app._capture_slots))
            self.assertTrue(all(image is None for image in app._slot_images))
            self.assertTrue(all(array is None for array in app._slot_preview_arrays))
            self.assertIsNone(app._last_framed_path)
            self.assertIsNone(app._result_image)
            self.assertIsNone(app._selected_slot)
            self.assertIsNone(app._replacement_target)
            self.assertTrue(replacement_framed.is_file())

    def test_result_single_retake_keeps_slots_and_auto_selects_solo_photo(self) -> None:
        with self._create_app(work_area=(0, 0, 2560, 1528)) as app:
            app._ensure_session("sweet")
            photo_path = self.directory / "solo.png"
            Image.new("RGB", (120, 160), (230, 120, 140)).save(photo_path)
            self.assertTrue(app._assign_photo_to_slot_at(photo_path))
            app._page = "result"

            app._activate_hotspot("result_retake_single")

            self.assertEqual(app._page, "capture")
            self.assertEqual(app._filled_count(), 1)
            self.assertEqual(app._capture_slots, [photo_path])
            self.assertEqual(app._selected_slot, 0)
            self.assertIsNone(app._replacement_target)

    def test_cancelling_countdown_with_space_does_not_restart_on_key_release(self) -> None:
        with self._create_app() as app:
            self._navigate_to_capture(app, "pals")
            self.assertTrue(
                self._pump_until(app, lambda: app._worker_state == "running")
            )
            space = SimpleNamespace(keysym="space")
            app._select_countdown(3)
            app._on_key_press(space)
            self.assertEqual(app._capture_hold_source, "space")
            app._on_key_release_space(space)
            self.assertEqual(app._countdown_remaining, 3)
            self.assertFalse(app._capture_pending)

            app._on_key_press(space)
            self.assertIsNone(app._countdown_remaining)
            self.assertIsNone(app._capture_hold_source)
            app._on_key_release_space(space)
            self.assertIsNone(app._countdown_remaining)
            self.assertFalse(app._capture_pending)
            self.assertFalse(app._capture_event.is_set())


if __name__ == "__main__":
    unittest.main()
