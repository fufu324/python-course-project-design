from __future__ import annotations

import gc
import json
import math
import time
import unittest
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from unittest.mock import patch

import numpy as np
from PIL import Image

from studio.app_metadata import APP_STAGE, HEADER_SUBTITLE, WINDOW_TITLE
from studio.catalog import (
    ACCESSORIES,
    ACCESSORY_CATEGORIES,
    ACCESSORY_CATEGORY_LABELS,
    accessories_for_category,
    get_accessory,
)
from studio.gestures import (
    GESTURE_OPEN_PALM,
    GESTURE_VICTORY,
    GestureController,
    GestureFeedback,
    classify_hand_landmarks,
)
from studio.m1_app import M1Application, WINDOW_MARGIN, WINDOW_MIN_SIZE
from studio.m2_report import M2UsageTracker, write_m2_report
from studio.performance import PerformanceTracker
from studio.photos import PhotoStore
from studio.settings import (
    AppSettings,
    SettingsStore,
    active_accessory_ids,
    normalize_settings,
    selected_accessory_ids,
)
from studio.vision import VisionResult
from tests.helpers import make_test_directory, remove_test_directory
from tests.test_m1_workflow import (
    FakeCameraReader,
    FakeShutterSoundPlayer,
    FakeVisionProcessor,
)


def make_hand(
    *,
    index: bool = True,
    middle: bool = True,
    ring: bool = False,
    pinky: bool = False,
    thumb: bool = False,
) -> np.ndarray:
    """Build a normalized 21-point MediaPipe hand with controllable finger bends."""
    points = np.zeros((21, 3), dtype=np.float32)
    points[0, :2] = (0.5, 0.9)
    points[:, 2] = 0.0
    points[2, :2] = (0.43, 0.77)
    points[3, :2] = (0.38, 0.73)
    points[4, :2] = (
        (0.20, 0.69) if thumb else (0.45, 0.74)
    )
    bases = (
        (5, (0.40, 0.66), index),
        (9, (0.47, 0.64), middle),
        (13, (0.54, 0.66), ring),
        (17, (0.60, 0.70), pinky),
    )
    for base_index, base_xy, extended in bases:
        base = np.array(base_xy, dtype=np.float32)
        joint = base + np.array((0.0, 0.09), dtype=np.float32)
        tip = (
            joint + np.array((0.0, 0.09), dtype=np.float32)
            if extended
            else joint - np.array((0.0, 0.06), dtype=np.float32)
        )
        points[base_index, :2] = base
        points[base_index + 1, :2] = joint
        points[base_index + 3, :2] = tip
    return points


def rotate_hand(points: np.ndarray, degrees: float) -> np.ndarray:
    copies = points.copy()
    angle = math.radians(degrees)
    cosine, sine = math.cos(angle), math.sin(angle)
    centered = copies[:, :2] - 0.5
    copies[:, 0] = centered[:, 0] * cosine - centered[:, 1] * sine + 0.5
    copies[:, 1] = centered[:, 0] * sine + centered[:, 1] * cosine + 0.5
    return copies


class M2CatalogAndPhotoTests(unittest.TestCase):
    def test_accessories_are_grouped_into_three_complete_categories(self) -> None:
        self.assertEqual(ACCESSORY_CATEGORIES, ("glasses", "hat", "sticker"))
        self.assertEqual(
            ACCESSORY_CATEGORY_LABELS,
            {"glasses": "眼镜", "hat": "帽子", "sticker": "贴纸"},
        )
        counts = {
            category: len(accessories_for_category(category))
            for category in ACCESSORY_CATEGORIES
        }
        self.assertEqual(counts, {"glasses": 4, "hat": 2, "sticker": 2})
        self.assertEqual(
            {option.category for option in ACCESSORIES},
            set(ACCESSORY_CATEGORIES),
        )
        with self.assertRaises(KeyError):
            accessories_for_category("unknown")

    def test_stickers_leave_the_face_center_transparent(self) -> None:
        for option in accessories_for_category("sticker"):
            with self.subTest(option=option.id):
                with Image.open(option.path) as source:
                    image = np.array(source.convert("RGBA"))
                alpha = image[:, :, 3]
                height, width = alpha.shape
                center = alpha[
                    int(height * 0.35) : int(height * 0.65),
                    int(width * 0.35) : int(width * 0.65),
                ]
                self.assertEqual(int(center.max()), 0, option.path)

        for option in accessories_for_category("hat"):
            with self.subTest(option=option.id):
                self.assertLess(option.offset_y_eye_ratio, 0.0)

    def test_hats_are_anchored_at_the_hairline(self) -> None:
        expected_ranges = {
            "party_hat": (-2.78, -2.68),
            "beret": (-2.02, -1.94),
        }
        for option in accessories_for_category("hat"):
            with self.subTest(option=option.id):
                low, high = expected_ranges[option.id]
                self.assertGreaterEqual(option.offset_y_eye_ratio, low)
                self.assertLessEqual(option.offset_y_eye_ratio, high)

    def test_m2_identity_and_legacy_entries_forward_to_m2(self) -> None:
        import app_m1
        import app_m2

        self.assertEqual(APP_STAGE, "M2")
        self.assertIn("M2", WINDOW_TITLE)
        self.assertIn("M2", HEADER_SUBTITLE)
        self.assertEqual(app_m2.WINDOW_TITLE, WINDOW_TITLE)
        self.assertEqual(app_m2.MUTEX_NAME, "Local\\JingJianVirtualPhotoStudioM2")
        self.assertEqual(app_m2.STARTUP_ERROR_FILENAME, "m2_startup_error.txt")
        self.assertIs(app_m1.main, app_m2.main)
        self.assertEqual(app_m1.WINDOW_TITLE, WINDOW_TITLE)

        root = Path(__file__).resolve().parents[1]
        current_launcher = (root / "run_m2.bat").read_text(encoding="utf-8")
        legacy_launcher = (root / "run_m1.bat").read_text(encoding="utf-8")
        self.assertIn("app_m2.py", current_launcher)
        self.assertIn("run_m2.bat", legacy_launcher)
        self.assertNotIn("app_m1.py", legacy_launcher)

    def test_photo_store_lists_newest_photos_and_ignores_other_files(self) -> None:
        directory = make_test_directory()
        try:
            directory.mkdir(exist_ok=True)
            store = PhotoStore(directory)
            names = (
                "photo_20261216_100000_000000.png",
                "photo_20261216_100001_000000.png",
                "photo_20261216_100002_000000.png",
            )
            for name in names:
                (directory / name).write_bytes(b"photo")
            (directory / ".capture-temp.tmp").write_bytes(b"temp")
            (directory / "photo_note.txt").write_text("note", encoding="utf-8")
            (directory / "photo_20261216_100003_000000.jpg").write_bytes(b"jpg")
            (directory / "photo_directory.png").mkdir()

            self.assertEqual(store.list_photos(limit=2), [directory / names[2], directory / names[1]])
            self.assertEqual(store.list_photos(limit=None), [directory / name for name in reversed(names)])
            self.assertEqual(store.list_photos(limit=0), [])
            self.assertEqual(store.list_photos(limit=-2), [])
        finally:
            remove_test_directory(directory)

    def test_gesture_setting_round_trips_and_invalid_values_are_repaired(self) -> None:
        directory = make_test_directory()
        try:
            path = directory / "settings.json"
            store = SettingsStore(path)
            expected = AppSettings(
                accessory_id="party_hat",
                gesture_enabled=True,
            )
            self.assertEqual(store.save(expected), expected)
            loaded = store.load()
            self.assertEqual(loaded.settings, expected)
            self.assertTrue(loaded.settings.gesture_enabled)

            for invalid in ("yes", 1, None):
                with self.subTest(invalid=invalid):
                    settings, issues = normalize_settings({"gesture_enabled": invalid})
                    self.assertFalse(settings.gesture_enabled)
                    self.assertIn("手势控制", issues)
        finally:
            remove_test_directory(directory)


class GestureRecognitionTests(unittest.TestCase):
    def test_classifier_recognizes_open_palm_and_victory_but_ignores_other_poses(self) -> None:
        open_palm = make_hand(index=True, middle=True, ring=True, pinky=True)
        fist = make_hand(index=False, middle=False, ring=False, pinky=False)
        victory = make_hand(index=True, middle=True, ring=False, pinky=False)
        thumbs_up = make_hand(
            index=False, middle=False, ring=False, pinky=False, thumb=True
        )

        self.assertEqual(classify_hand_landmarks(open_palm), GESTURE_OPEN_PALM)
        self.assertEqual(classify_hand_landmarks(victory), GESTURE_VICTORY)
        self.assertIsNone(classify_hand_landmarks(fist))
        self.assertIsNone(classify_hand_landmarks(thumbs_up))
        self.assertEqual(
            classify_hand_landmarks(rotate_hand(open_palm, 37.0)),
            GESTURE_OPEN_PALM,
        )
        self.assertEqual(
            classify_hand_landmarks(rotate_hand(victory, -58.0)),
            GESTURE_VICTORY,
        )

    def test_classifier_rejects_empty_short_or_non_finite_landmarks(self) -> None:
        self.assertIsNone(classify_hand_landmarks([]))
        self.assertIsNone(classify_hand_landmarks(np.zeros((8, 3), dtype=np.float32)))
        invalid = make_hand(index=True, middle=True, ring=True, pinky=True)
        invalid[8, 0] = np.nan
        self.assertIsNone(classify_hand_landmarks(invalid))
        still = np.full((21, 3), 0.5, dtype=np.float32)
        self.assertIsNone(classify_hand_landmarks(still))

    def test_controller_requires_confirmation_release_and_cooldown(self) -> None:
        controller = GestureController(
            confirm_frames=3,
            release_frames=2,
            cooldown_seconds=1.0,
        )
        open_palm = (make_hand(index=True, middle=True, ring=True, pinky=True),)
        victory = (make_hand(index=True, middle=True, ring=False, pinky=False),)

        self.assertIsNone(controller.update(open_palm, 0.0))
        self.assertIsNone(controller.update(open_palm, 0.1))
        self.assertEqual(controller.update(open_palm, 0.2), GESTURE_OPEN_PALM)
        self.assertIsNone(controller.update(open_palm, 0.3))
        self.assertIsNone(controller.update(victory, 0.4))

        self.assertIsNone(controller.update(None, 0.5))
        self.assertIsNone(controller.update(None, 0.6))
        self.assertIsNone(controller.update(victory, 0.7))
        self.assertIsNone(controller.update(victory, 0.8))
        self.assertIsNone(controller.update(victory, 0.9))
        self.assertIsNone(controller.update(victory, 1.1))
        self.assertEqual(controller.update(victory, 1.2), GESTURE_VICTORY)
        self.assertIsNone(controller.update(victory, 1.3))

        controller.reset()
        self.assertIsNone(controller.update(None, 2.0))

    def test_gesture_release_requires_consecutive_missing_frames(self) -> None:
        victory = (make_hand(),)
        palm = (make_hand(ring=True, pinky=True),)
        for name, intermediate in (("same", victory), ("different", palm)):
            with self.subTest(intermediate=name):
                controller = GestureController()
                # The cooldown elapses, but an isolated missed frame must not
                # release the latch. Only the final pair of misses may do so.
                frames = (
                    [victory] * 4
                    + [None, intermediate, None]
                    + [victory] * 4
                    + [None, None]
                    + [victory] * 4
                )
                actions = [
                    (index, action)
                    for index, frame in enumerate(frames)
                    if (action := controller.update(frame, index * 0.3)) is not None
                ]
                self.assertEqual(actions, [(3, GESTURE_VICTORY), (16, GESTURE_VICTORY)])

    def test_controller_reports_progress_trigger_and_cooldown_feedback(self) -> None:
        controller = GestureController(
            confirm_frames=3,
            release_frames=2,
            cooldown_seconds=1.0,
        )
        open_palm = (make_hand(index=True, middle=True, ring=True, pinky=True),)

        self.assertEqual(
            controller.feedback,
            GestureFeedback(phase="idle", confirm_frames=3),
        )
        self.assertIsNone(controller.update(open_palm, 0.0))
        self.assertEqual(
            controller.feedback,
            GestureFeedback(
                phase="recognizing",
                gesture=GESTURE_OPEN_PALM,
                candidate_frames=1,
                confirm_frames=3,
            ),
        )
        self.assertIsNone(controller.update(open_palm, 0.1))
        self.assertEqual(controller.feedback.candidate_frames, 2)
        self.assertEqual(controller.feedback.phase, "recognizing")
        self.assertEqual(controller.update(open_palm, 0.2), GESTURE_OPEN_PALM)
        self.assertEqual(controller.feedback.phase, "triggered")
        self.assertEqual(controller.feedback.gesture, GESTURE_OPEN_PALM)
        self.assertIsNone(controller.update(open_palm, 0.3))
        self.assertEqual(controller.feedback.phase, "triggered")

        self.assertIsNone(controller.update(None, 0.4))
        self.assertIsNone(controller.update(None, 0.5))
        self.assertEqual(controller.feedback.phase, "idle")
        for timestamp in (0.6, 0.7, 0.8):
            self.assertIsNone(controller.update(open_palm, timestamp))
        self.assertEqual(controller.feedback.phase, "cooldown")
        self.assertEqual(controller.feedback.gesture, GESTURE_OPEN_PALM)
        self.assertEqual(controller.update(open_palm, 1.2), GESTURE_OPEN_PALM)
        self.assertEqual(controller.feedback.phase, "triggered")


class M2ReportTests(unittest.TestCase):
    def test_usage_tracker_snapshots_m2_activity(self) -> None:
        tracker = M2UsageTracker(initial_photo_count=2)
        settings = AppSettings(
            background_mode="blur",
            background_id="sunset_coast",
            accessory_id="floral",
            extra_accessory_ids=("beret", "round"),
            disabled_accessory_categories=("hat",),
            glasses_mode="multi",
            countdown_seconds=3,
            gesture_enabled=True,
        )
        tracker.record_settings(settings)
        photo = Path("photo_20261216_120000_000000.png")
        tracker.record_photo(photo, width=1280, height=720)
        tracker.record_capture_failure()
        tracker.record_countdown_started(3)
        tracker.record_gesture(GESTURE_OPEN_PALM)
        tracker.record_gesture(GESTURE_VICTORY)
        tracker.record_gesture(GESTURE_VICTORY)

        snapshot = tracker.snapshot()
        self.assertEqual(snapshot["schema_version"], 1)
        self.assertEqual(snapshot["photos_in_library"], 3)
        self.assertEqual(snapshot["photos_saved_session"], 1)
        self.assertEqual(
            snapshot["last_photo"],
            {"name": photo.name, "width": 1280, "height": 720},
        )
        self.assertEqual(snapshot["capture_failures"], 1)
        self.assertEqual(snapshot["countdown_starts"], 1)
        self.assertEqual(snapshot["countdown_seconds_used"]["3"], 1)
        self.assertEqual(snapshot["gesture"]["enabled"], True)
        self.assertEqual(snapshot["gesture"]["total_triggers"], 3)
        self.assertEqual(
            snapshot["gesture"]["triggers"],
            {GESTURE_OPEN_PALM: 1, GESTURE_VICTORY: 2},
        )
        self.assertEqual(snapshot["current_settings"]["gesture_enabled"], True)
        self.assertEqual(snapshot["current_settings"]["accessory_id"], "floral")
        self.assertEqual(
            snapshot["current_settings"]["accessory_ids"],
            ["floral", "beret", "round"],
        )
        self.assertEqual(
            snapshot["current_settings"]["active_accessory_ids"],
            ["floral", "round"],
        )
        self.assertEqual(
            snapshot["current_settings"]["disabled_accessory_categories"],
            ["hat"],
        )
        self.assertEqual(snapshot["backgrounds_used"], ["sunset_coast"])
        self.assertEqual(snapshot["background_modes_used"], ["blur"])
        self.assertEqual(
            snapshot["accessories_used"],
            ["beret", "floral", "round"],
        )

    def test_report_preserves_performance_fields_and_writes_atomically(self) -> None:
        directory = make_test_directory()
        try:
            path = directory / "m2_report.json"
            tracker = PerformanceTracker(target_fps=15.0)
            tracker.record_frame(
                1.0,
                0.02,
                face_present=True,
                subject_present=True,
                background_mode="replace",
                glasses_enabled=True,
            )
            started = datetime(2026, 12, 16, 10, 0, 0)
            report = tracker.build_report(
                status="completed",
                started_at=started,
                ended_at=started,
                model_init_seconds=0.5,
                camera_info={"width": 1280, "height": 720},
            )
            usage = M2UsageTracker(initial_photo_count=1)
            usage.record_settings(AppSettings(accessory_id="beret", gesture_enabled=True))
            usage.record_countdown_started(5)

            write_m2_report(path, report, usage)
            payload = json.loads(path.read_text(encoding="utf-8"))
            self.assertEqual(list(directory.iterdir()), [path])
            for key, value in report.items():
                self.assertEqual(payload[key], value)
            self.assertEqual(payload["m2"]["countdown_seconds_used"]["5"], 1)
            self.assertEqual(payload["m2"]["accessories_used"], ["beret"])
            self.assertEqual(payload["m2"]["photos_in_library"], 1)
        finally:
            remove_test_directory(directory)


class GestureVisionProcessor(FakeVisionProcessor):
    def process(self, frame_bgr: np.ndarray) -> VisionResult:
        height, width = frame_bgr.shape[:2]
        return VisionResult(
            landmarks=None,
            selfie_mask=np.zeros((height, width), dtype=np.float32),
            hand_landmarks=(
                make_hand(index=True, middle=True, ring=False, pinky=False),
            ),
            faces=(),
        )


class M2ApplicationTests(unittest.TestCase):
    def setUp(self) -> None:
        self.directory = make_test_directory()
        self.settings_path = self.directory / "settings.json"
        self.photos_dir = self.directory / "photos"
        self.report_path = self.directory / "m2_report.json"

    def tearDown(self) -> None:
        remove_test_directory(self.directory)
        gc.collect()

    @contextmanager
    def _create_app(
        self,
        *,
        idle: bool = False,
        camera_class=FakeCameraReader,
        vision_class=FakeVisionProcessor,
    ):
        with (
            patch("studio.m1_app.VisionProcessor", vision_class),
            patch("studio.m1_app.CameraReader", camera_class),
            patch("studio.m1_app.SETTINGS_PATH", self.settings_path),
            patch("studio.m1_app.PHOTOS_DIR", self.photos_dir),
            patch("studio.m1_app.M2_REPORT_PATH", self.report_path),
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

    def _create_sample_photos(self, count: int = 3) -> list[Path]:
        store = PhotoStore(self.photos_dir)
        paths: list[Path] = []
        for index in range(count):
            frame = np.full((720, 1280, 3), 40 + index * 20, dtype=np.uint8)
            paths.append(
                store.save(
                    frame,
                    captured_at=datetime(2026, 12, 16, 10, index, 0, 0),
                )
            )
        return paths

    def test_ar_category_tabs_select_matching_assets(self) -> None:
        with self._create_app(idle=True) as app:
            self.assertEqual(app.root.title(), WINDOW_TITLE)
            self.assertEqual(set(app._accessory_category_buttons), set(ACCESSORY_CATEGORIES))
            self.assertEqual(app._accessory_category, "glasses")
            self.assertEqual(
                app._accessory_category_frames["glasses"].winfo_manager(),
                "pack",
            )

            app._select_accessory("party_hat")
            self.assertEqual(app._settings_snapshot().accessory_id, "party_hat")
            self.assertTrue(app._settings_snapshot().glasses_enabled)
            self.assertEqual(app._accessory_category, "hat")
            self.assertEqual(app._accessory_category_frames["hat"].winfo_manager(), "pack")
            self.assertEqual(app._accessory_category_frames["glasses"].winfo_manager(), "")
            self.assertEqual(
                app._accessory_category_buttons["hat"].cget("bg"),
                "#256F66",
            )

            app._set_accessory_category("sticker")
            self.assertEqual(app._accessory_category, "sticker")
            self.assertEqual(
                app._accessory_category_frames["sticker"].winfo_manager(),
                "pack",
            )
            current = app._settings_snapshot()
            self.assertEqual(current.accessory_id, "sparkle")
            self.assertEqual(current.extra_accessory_ids, ("party_hat", "round"))
            self.assertTrue(current.glasses_enabled)

            persisted = json.loads(self.settings_path.read_text(encoding="utf-8"))
            self.assertEqual(persisted["accessory_id"], "sparkle")

    def test_recent_photos_show_thumbnails_and_large_preview_closes(self) -> None:
        created = self._create_sample_photos(4)
        with self._create_app(idle=True) as app:
            self.assertEqual(len(app._recent_photo_paths), 3)
            self.assertEqual(app._recent_photo_paths, list(reversed(created[1:])))
            self.assertEqual(len(app._recent_photo_buttons), 3)

            newest = app._recent_photo_paths[0]
            with patch(
                "studio.m1_app.get_screen_work_area",
                return_value=(0, 0, 1366, 728),
            ):
                app._show_photo_preview(newest)
                app.root.update_idletasks()
            window = app._photo_preview_window
            self.assertIsNotNone(window)
            assert window is not None
            self.assertTrue(window.winfo_exists())
            self.assertIsNotNone(app._photo_preview_photo)
            self.assertEqual(app._photo_preview_path, newest)
            self.assertIn(newest.name, window.title())
            texts = [
                str(child.cget("text"))
                for child in window.winfo_children()
                for child in child.winfo_children()
                if "text" in child.keys()
            ]
            self.assertTrue(any("1280 × 720 px" in text for text in texts), texts)

            self.assertEqual(app._on_escape_key(None), "break")
            self.assertIsNone(app._photo_preview_window)
            self.assertIsNone(app._photo_preview_photo)
            self.assertIsNone(app._photo_preview_path)

    def test_corrupt_recent_photo_reports_error_without_opening_window(self) -> None:
        self.photos_dir.mkdir(parents=True, exist_ok=True)
        bad_path = self.photos_dir / "photo_20261216_120000_000000.png"
        bad_path.write_bytes(b"not a png")
        with self._create_app(idle=True) as app:
            with patch("studio.m1_app.messagebox.showerror") as showerror:
                app._show_photo_preview(bad_path)
            self.assertIsNone(app._photo_preview_window)
            showerror.assert_called_once()

    def test_saved_photo_refreshes_recent_strip_and_scale_closes_preview(self) -> None:
        with self._create_app(idle=True) as app:
            app._worker_state = "running"
            app._shutter_sound = FakeShutterSoundPlayer()
            app._trigger_capture_flash = lambda: None  # type: ignore[method-assign]
            frame = np.full((720, 1280, 3), 80, dtype=np.uint8)
            saved_path = app._photo_store.save(frame)
            app._handle_photo_saved(
                {
                    "path": str(saved_path),
                    "width": 1280,
                    "height": 720,
                }
            )
            self.assertEqual(app._recent_photo_paths, [saved_path])
            self.assertEqual(app._recent_photo_buttons[0].winfo_manager(), "pack")
            self.assertEqual(
                app._m2_tracker.snapshot()["photos_saved_session"],
                1,
            )

            with patch("studio.m1_app.get_screen_work_area", return_value=(0, 0, 1366, 768)):
                app._show_photo_preview(saved_path)
                app.root.update_idletasks()
            self.assertIsNotNone(app._photo_preview_window)
            app._set_ui_scale(1.1)
            self.assertIsNone(app._photo_preview_window)
            self.assertIsNone(app._photo_preview_photo)
            self.assertIsNone(app._photo_preview_path)
            self.assertEqual(len(app._recent_photo_paths), 1)
            self.assertIn("背景：", app.mode_summary_var.get())

    def test_recent_strip_fits_the_smallest_scaled_preview(self) -> None:
        self._create_sample_photos(3)
        with self._create_app(idle=True) as app:
            min_body_width = WINDOW_MIN_SIZE[0] - 2 * app._s(WINDOW_MARGIN)
            for scale in (0.9, 1.0, 1.1, 1.2):
                with self.subTest(scale=scale):
                    app._set_ui_scale(scale)
                    app.root.update_idletasks()
                    preview = app._fit_preview_to_window(
                        body_width=min_body_width,
                        body_height=500,
                    )
                    assert preview is not None
                    app.root.update_idletasks()
                    assert app._recent_strip is not None
                    self.assertLessEqual(
                        app._recent_strip.winfo_reqwidth(),
                        preview[0] - 2 * app._s(10),
                    )

    def test_gesture_toggle_persists_and_actions_update_effects(self) -> None:
        with self._create_app(idle=True) as app:
            app._worker_state = "running"
            app._restore_ui_state()
            self.assertFalse(app._settings_snapshot().gesture_enabled)

            app._toggle_gesture()
            self.assertTrue(app._settings_snapshot().gesture_enabled)
            self.assertTrue(app.gesture_enabled_var.get())
            persisted = json.loads(self.settings_path.read_text(encoding="utf-8"))
            self.assertTrue(persisted["gesture_enabled"])

            initial_mode = app._settings_snapshot().background_mode
            app._handle_gesture(GESTURE_OPEN_PALM)
            self.assertNotEqual(app._settings_snapshot().background_mode, initial_mode)
            self.assertEqual(app._m2_tracker.snapshot()["gesture"]["total_triggers"], 1)

            initial_accessory = app._settings_snapshot().accessory_id
            app._handle_gesture(GESTURE_VICTORY)
            self.assertNotEqual(app._settings_snapshot().accessory_id, initial_accessory)
            self.assertTrue(app._settings_snapshot().glasses_enabled)
            self.assertEqual(app._m2_tracker.snapshot()["gesture"]["total_triggers"], 2)

            app._toggle_gesture()
            current = app._settings_snapshot()
            app._handle_gesture(GESTURE_OPEN_PALM)
            self.assertEqual(app._settings_snapshot().background_mode, current.background_mode)
            self.assertEqual(app._m2_tracker.snapshot()["gesture"]["total_triggers"], 2)

    def test_gesture_feedback_shows_progress_and_holds_trigger_message(self) -> None:
        with self._create_app(idle=True) as app:
            app._worker_state = "running"
            app._restore_ui_state()
            app._toggle_gesture()

            app._handle_gesture_feedback(
                {
                    "phase": "recognizing",
                    "gesture": GESTURE_OPEN_PALM,
                    "candidate_frames": 2,
                    "confirm_frames": 4,
                }
            )
            app.root.update_idletasks()
            feedback_label = app._gesture_feedback_label
            self.assertIsNotNone(feedback_label)
            assert feedback_label is not None
            self.assertEqual(feedback_label.winfo_manager(), "place")
            self.assertEqual(
                feedback_label.cget("text"),
                "手势识别中：张开手掌 · 2/4",
            )

            app._handle_gesture_feedback(
                {
                    "phase": "triggered",
                    "gesture": GESTURE_VICTORY,
                    "candidate_frames": 4,
                    "confirm_frames": 4,
                }
            )
            self.assertEqual(feedback_label.cget("text"), "已识别：比 V")
            self.assertIsNotNone(app._gesture_feedback_hide_job)
            app._handle_gesture_feedback({"phase": "idle"})
            self.assertEqual(feedback_label.winfo_manager(), "place")
            app._clear_gesture_feedback()
            self.assertEqual(feedback_label.winfo_manager(), "")

            app._toggle_gesture()
            app._handle_gesture_feedback(
                {
                    "phase": "recognizing",
                    "gesture": GESTURE_OPEN_PALM,
                    "candidate_frames": 1,
                    "confirm_frames": 4,
                }
            )
            self.assertEqual(feedback_label.winfo_manager(), "")

    def test_countdown_locks_composition_and_blocks_gesture_actions(self) -> None:
        with self._create_app(idle=True) as app:
            app._worker_state = "running"
            app._restore_ui_state()
            app._toggle_gesture()
            locked = app._settings_snapshot()
            self.assertTrue(app._start_countdown(3))
            self.assertTrue(app._composition_change_locked())

            app._change_background_mode(
                "original" if locked.background_mode != "original" else "blur"
            )
            app._select_accessory(
                "party_hat" if locked.accessory_id != "party_hat" else "beret"
            )
            app._change_person_mode(
                "multi" if locked.glasses_mode == "single" else "single"
            )
            app._toggle_glasses()
            app._handle_gesture(GESTURE_OPEN_PALM)
            app._handle_gesture(GESTURE_VICTORY)
            self.assertEqual(app._settings_snapshot(), locked)
            self.assertEqual(app.glasses_enabled_var.get(), locked.glasses_enabled)
            self.assertEqual(app._m2_tracker.snapshot()["gesture"]["total_triggers"], 0)
            self.assertEqual(
                app._gesture_feedback_label.cget("text"),
                "拍摄中 · 特效已锁定",
            )

            self.assertTrue(app._cancel_countdown())
            app._handle_gesture(GESTURE_OPEN_PALM)
            self.assertNotEqual(
                app._settings_snapshot().background_mode,
                locked.background_mode,
            )
            self.assertEqual(app._m2_tracker.snapshot()["gesture"]["total_triggers"], 1)

    def test_hold_burst_and_pending_capture_keep_composition_locked(self) -> None:
        with self._create_app(idle=True) as app:
            app._worker_state = "running"
            app._restore_ui_state()
            self.assertTrue(app._begin_capture_hold("button"))
            locked = app._settings_snapshot()
            target_accessory = (
                "party_hat" if locked.accessory_id != "party_hat" else "beret"
            )
            app._select_accessory(target_accessory)
            self.assertEqual(app._settings_snapshot(), locked)

            app._burst_active = True
            app._capture_pending = True
            app._toggle_accessory_category("sticker")
            app._toggle_glasses()
            self.assertEqual(app._settings_snapshot(), locked)

            app._reset_burst_state()
            app._capture_pending = False
            app._select_accessory(target_accessory)
            self.assertEqual(app._settings_snapshot().accessory_id, target_accessory)

    def test_capture_failure_updates_m2_counter_without_feedback(self) -> None:
        with self._create_app(idle=True) as app:
            app._worker_state = "running"
            app._restore_ui_state()
            sound = FakeShutterSoundPlayer()
            app._shutter_sound = sound
            app._trigger_capture_flash = lambda: None  # type: ignore[method-assign]
            with patch("studio.m1_app.messagebox.showerror"):
                app._handle_photo_failed({"message": "磁盘已满"})
            self.assertEqual(app._m2_tracker.snapshot()["capture_failures"], 1)
            self.assertEqual(sound.play_calls, 0)

    def test_worker_runs_gesture_and_writes_report_on_close(self) -> None:
        with self._create_app(vision_class=GestureVisionProcessor) as app:
            self.assertTrue(self._pump_until(app, lambda: app._worker_state == "running"))
            # Tk.update() can also process the 1.8 s hide timer on a busy
            # machine. Observe the actual label when the UI handles the event.
            displayed: list[tuple[str, str]] = []
            handle_feedback = app._handle_gesture_feedback

            def observe_feedback(event: dict) -> None:
                handle_feedback(event)
                label = app._gesture_feedback_label
                if event.get("phase") == "triggered" and label is not None:
                    displayed.append((str(label.cget("text")), label.winfo_manager()))

            with patch.object(app, "_handle_gesture_feedback", observe_feedback):
                app._toggle_gesture()
                self.assertTrue(
                    self._pump_until(
                        app,
                        lambda: app._m2_tracker.snapshot()["gesture"]["total_triggers"] >= 1,
                    )
                )
            self.assertIn(("已识别：比 V", "place"), displayed)
            app._select_countdown(3)
            app._on_capture_click()
            self.assertEqual(app._m2_tracker.snapshot()["countdown_starts"], 1)
            app._cancel_countdown()
            app._select_countdown(0)
            app._request_capture()
            self.assertTrue(
                self._pump_until(
                    app,
                    lambda: app._last_photo_path is not None
                    and not app._capture_pending,
                )
            )
            app._cancel_job("_flash_job")
            app._flash_active = False
            app._on_window_close()
            self.assertTrue(
                self._pump_until(
                    app,
                    lambda: not app._worker_active,
                    timeout=3.0,
                )
            )
            self.assertTrue(self.report_path.is_file())
            payload = json.loads(self.report_path.read_text(encoding="utf-8"))
            self.assertEqual(payload["status"], "completed")
            self.assertIn("frame_count", payload)
            self.assertIn("processing_ms", payload)
            self.assertEqual(payload["m2"]["schema_version"], 1)
            self.assertEqual(payload["m2"]["photos_saved_session"], 1)
            self.assertEqual(payload["m2"]["last_photo"]["width"], 960)
            self.assertEqual(payload["m2"]["last_photo"]["height"], 540)
            self.assertEqual(payload["m2"]["countdown_seconds_used"]["3"], 1)
            self.assertGreaterEqual(
                payload["m2"]["gesture"]["triggers"][GESTURE_VICTORY],
                1,
            )

    def test_report_write_failure_does_not_block_worker_shutdown(self) -> None:
        with self._create_app() as app:
            self.assertTrue(self._pump_until(app, lambda: app._worker_state == "running"))
            with patch(
                "studio.m1_app.write_m2_report",
                side_effect=OSError("disk unavailable"),
            ):
                app._on_window_close()
                self.assertTrue(
                    self._pump_until(
                        app,
                        lambda: not app._worker_active,
                        timeout=3.0,
                    )
                )
            self.assertFalse(app._worker_active)


    def test_combined_accessories_replace_within_category_and_click_to_toggle(self) -> None:
        with self._create_app(idle=True) as app:
            app._select_accessory("beret")
            self.assertEqual(app._settings_snapshot().accessory_id, "beret")
            self.assertEqual(app._settings_snapshot().extra_accessory_ids, ("round",))

            app._select_accessory("floral")
            self.assertEqual(app._settings_snapshot().accessory_id, "floral")
            self.assertEqual(
                app._settings_snapshot().extra_accessory_ids,
                ("beret", "round"),
            )

            app._select_accessory("party_hat")
            combined = app._settings_snapshot()
            self.assertEqual(combined.accessory_id, "party_hat")
            self.assertEqual(combined.extra_accessory_ids, ("floral", "round"))
            names = {option.id: option.name for option in ACCESSORIES}
            summary = app.mode_summary_var.get()
            self.assertIn(names["party_hat"], summary)
            self.assertIn(names["floral"], summary)
            self.assertIn(" + ", summary)
            self.assertEqual(
                app._accessory_cards["party_hat"]["card"].cget("highlightbackground"),
                "#256F66",
            )
            self.assertEqual(
                app._accessory_cards["floral"]["card"].cget("highlightbackground"),
                "#256F66",
            )
            self.assertNotEqual(
                app._accessory_cards["beret"]["card"].cget("highlightbackground"),
                "#256F66",
            )

            persisted = json.loads(self.settings_path.read_text(encoding="utf-8"))
            self.assertEqual(persisted["accessory_id"], "party_hat")
            self.assertEqual(persisted["extra_accessory_ids"], ["floral", "round"])

            app._select_accessory("round")
            toggled = app._settings_snapshot()
            self.assertEqual(toggled.accessory_id, "round")
            self.assertEqual(toggled.extra_accessory_ids, ("party_hat", "floral"))
            self.assertEqual(toggled.disabled_accessory_categories, ("glasses",))
            self.assertTrue(toggled.glasses_enabled)
            self.assertEqual(
                active_accessory_ids(toggled),
                ("party_hat", "floral"),
            )
            self.assertEqual(app._accessory_category_toggles["glasses"].cget("text"), "关")
            self.assertNotIn(names["round"], app.mode_summary_var.get())

            app._select_accessory("round")
            restored = app._settings_snapshot()
            self.assertEqual(restored.accessory_id, "round")
            self.assertEqual(restored.disabled_accessory_categories, ())
            self.assertTrue(restored.glasses_enabled)
            self.assertEqual(
                active_accessory_ids(restored),
                ("round", "party_hat", "floral"),
            )
            self.assertEqual(app._accessory_category_toggles["glasses"].cget("text"), "开")
            self.assertIn(names["round"], app.mode_summary_var.get())

    def test_gesture_cycle_stays_in_primary_category_for_every_effect(self) -> None:
        representatives = {
            category: accessories_for_category(category)[0].id
            for category in ACCESSORY_CATEGORIES
        }
        with self._create_app(idle=True) as app:
            for option in ACCESSORIES:
                with self.subTest(primary=option.id):
                    other_ids = tuple(
                        representatives[category]
                        for category in ACCESSORY_CATEGORIES
                        if category != option.category
                    )
                    app._apply_settings(
                        AppSettings(
                            accessory_id=option.id,
                            extra_accessory_ids=other_ids,
                            gesture_enabled=True,
                        )
                    )
                    same_category = accessories_for_category(option.category)
                    current_index = next(
                        index
                        for index, candidate in enumerate(same_category)
                        if candidate.id == option.id
                    )
                    expected = same_category[
                        (current_index + 1) % len(same_category)
                    ]

                    app._handle_gesture(GESTURE_VICTORY)
                    current = app._settings_snapshot()
                    self.assertEqual(current.accessory_id, expected.id)
                    self.assertEqual(current.extra_accessory_ids, other_ids)
                    self.assertEqual(current.disabled_accessory_categories, ())
                    self.assertTrue(current.glasses_enabled)
                    self.assertEqual(app._accessory_category, option.category)
                    self.assertEqual(
                        active_accessory_ids(current),
                        (expected.id, *other_ids),
                    )

            app._apply_settings(AppSettings(gesture_enabled=True))
            app._select_accessory("party_hat")
            self.assertEqual(app._settings_snapshot().accessory_id, "party_hat")
            app._handle_gesture(GESTURE_VICTORY)
            current = app._settings_snapshot()
            self.assertEqual(current.accessory_id, "beret")
            self.assertEqual(current.extra_accessory_ids, ("round",))

            app._apply_settings(
                AppSettings(
                    accessory_id="sparkle",
                    extra_accessory_ids=("party_hat", "round"),
                    disabled_accessory_categories=("hat", "sticker"),
                    gesture_enabled=True,
                )
            )

            self.assertEqual(
                app._cycle_accessory(), get_accessory("floral").name
            )
            current = app._settings_snapshot()
            self.assertEqual(current.accessory_id, "floral")
            self.assertEqual(current.extra_accessory_ids, ("party_hat", "round"))
            self.assertEqual(current.disabled_accessory_categories, ("hat",))
            self.assertTrue(current.glasses_enabled)
            self.assertEqual(active_accessory_ids(current), ("floral", "round"))


    def test_category_tab_promotes_selected_effect_for_victory_cycle(self) -> None:
        with self._create_app(idle=True) as app:
            app._apply_settings(
                AppSettings(
                    accessory_id="party_hat",
                    extra_accessory_ids=("aviator", "floral"),
                    gesture_enabled=True,
                )
            )

            app._set_accessory_category("glasses")
            promoted = app._settings_snapshot()
            self.assertEqual(promoted.accessory_id, "aviator")
            self.assertEqual(promoted.extra_accessory_ids, ("party_hat", "floral"))
            self.assertEqual(promoted.disabled_accessory_categories, ())
            self.assertEqual(app._accessory_category, "glasses")

            app._handle_gesture(GESTURE_VICTORY)
            cycled = app._settings_snapshot()
            self.assertEqual(cycled.accessory_id, "round")
            self.assertEqual(cycled.extra_accessory_ids, ("party_hat", "floral"))
            self.assertEqual(app._accessory_category, "glasses")
            self.assertEqual(
                active_accessory_ids(cycled),
                ("round", "party_hat", "floral"),
            )


    def test_each_ar_category_can_be_switched_off_independently(self) -> None:
        with self._create_app(idle=True) as app:
            names = {option.id: option.name for option in ACCESSORIES}
            self.assertEqual(
                set(app._accessory_category_toggles),
                set(ACCESSORY_CATEGORIES),
            )

            app._select_accessory("party_hat")
            app._select_accessory("sparkle")
            self.assertEqual(app._accessory_category_toggles["hat"].cget("text"), "开")
            self.assertEqual(
                app._accessory_category_toggles["sticker"].cget("text"),
                "开",
            )

            app._toggle_accessory_category("hat")
            current = app._settings_snapshot()
            self.assertTrue(current.glasses_enabled)
            self.assertEqual(current.disabled_accessory_categories, ("hat",))
            self.assertEqual(
                selected_accessory_ids(current),
                ("sparkle", "party_hat", "round"),
            )
            self.assertEqual(active_accessory_ids(current), ("sparkle", "round"))
            self.assertEqual(app._accessory_category_toggles["hat"].cget("text"), "关")
            self.assertIn(names["sparkle"], app.mode_summary_var.get())
            self.assertNotIn(names["party_hat"], app.mode_summary_var.get())

            app._toggle_accessory_category("hat")
            self.assertEqual(app._settings_snapshot().disabled_accessory_categories, ())
            self.assertEqual(app._accessory_category_toggles["hat"].cget("text"), "开")
            self.assertIn(names["party_hat"], app.mode_summary_var.get())

            app._toggle_accessory_category("sticker")
            current = app._settings_snapshot()
            self.assertEqual(current.disabled_accessory_categories, ("sticker",))
            self.assertEqual(active_accessory_ids(current), ("party_hat", "round"))
            self.assertNotIn(names["sparkle"], app.mode_summary_var.get())

            app._select_accessory("sparkle")
            current = app._settings_snapshot()
            self.assertEqual(current.disabled_accessory_categories, ())
            self.assertEqual(
                active_accessory_ids(current),
                ("sparkle", "party_hat", "round"),
            )

            persisted = json.loads(self.settings_path.read_text(encoding="utf-8"))
            self.assertEqual(persisted["disabled_accessory_categories"], [])

    def test_disabling_the_only_visible_part_keeps_master_toggle_and_selection(self) -> None:
        with self._create_app(idle=True) as app:
            app._toggle_accessory_category("glasses")
            current = app._settings_snapshot()

            self.assertTrue(current.glasses_enabled)
            self.assertEqual(current.accessory_id, "round")
            self.assertEqual(current.disabled_accessory_categories, ("glasses",))
            self.assertEqual(active_accessory_ids(current), ())
            self.assertEqual(app._accessory_category_toggles["glasses"].cget("text"), "关")
            self.assertIn("无", app.mode_summary_var.get())

            app._toggle_accessory_category("glasses")
            current = app._settings_snapshot()
            self.assertEqual(current.disabled_accessory_categories, ())
            self.assertEqual(active_accessory_ids(current), ("round",))


if __name__ == "__main__":
    unittest.main()
