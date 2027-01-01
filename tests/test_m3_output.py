"""Exercise saved M3 photos and frames without Tk, a camera or personal images."""
from __future__ import annotations

import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np
from PIL import Image

from studio.frames import (
    FramedPhotoSaveError,
    FramedPhotoStore,
    frame_content_box,
    load_frame_art,
)
from studio.m3_app import M3Application
from studio.photos import PhotoStore
from tests.helpers import make_test_directory, remove_test_directory

RGB = tuple[int, int, int]
COLORS = [(20 + i * 23, 205 - i * 17, 40 + i * 11) for i in range(8)]
REPLACEMENT = (240, 22, 180)


class _CaptureSession(M3Application):
    """Only the session state needed between photo_saved and Continue."""

    def __init__(self, directory: Path, style: str) -> None:
        self._photo_store = PhotoStore(directory / "photos")
        self._framed_store = FramedPhotoStore(directory / "collages")
        self._page = "capture"
        self._worker_state = "running"
        self._m3_ready = self._closing = self._capture_pending = False
        self._burst_active = self._burst_stopping = False
        self._countdown_remaining = self._countdown_job = None
        self._capture_hold_source = self._canvas = None
        self._show_action_error = Mock()
        self._set_hint = Mock()
        self._set_status = Mock()
        self._session_style_id = None
        self._ensure_session(style)

    def shoot(self, rgb: RGB) -> Path:
        # The camera produces BGR, while the final PNG is read as RGB.
        frame = np.full((90, 160, 3), rgb[::-1], dtype=np.uint8)
        path = self._photo_store.save(frame)
        self._handle_photo_saved({"path": path, "width": 160, "height": 90})
        return path


class M3OutputTests(unittest.TestCase):
    def setUp(self) -> None:
        self.directory = make_test_directory()
        self.addCleanup(remove_test_directory, self.directory)
        # Skip M1's UI feedback, sound and counters. Keep M3's event handler,
        # slot assignment, real PNG encoding, frame rendering and saving.
        self.enterContext(patch("studio.m1_app.M1Application._handle_photo_saved"))

    def assert_frame(self, app: _CaptureSession, colors: list[RGB]) -> Path:
        path = app._last_framed_path
        self.assertIsNotNone(path)
        assert path is not None
        self.assertEqual(path.parent, app._framed_store.directory)
        self.assertTrue(path.match("framed_*.png"))
        style = app._session_style_id
        assert style is not None
        left, top, right, bottom = frame_content_box(style)
        openings = load_frame_art(style).openings
        self.assertEqual(len(openings), len(colors))
        with Image.open(path) as image:
            self.assertEqual((image.format, image.mode), ("PNG", "RGB"))
            self.assertEqual(max(image.size), 1600)
            # Sample each opening after padding removal and final resizing.
            for index, (slot, color) in enumerate(zip(openings, colors)):
                x = round((slot.x + slot.width / 2 - left) * image.width / (right - left))
                y = round((slot.y + slot.height / 2 - top) * image.height / (bottom - top))
                self.assertEqual(image.getpixel((x, y)), color, f"{style} slot {index}")
        return path

    def test_all_slot_counts_save_in_order_only_when_full(self) -> None:
        cases = (("pals", 1), ("cherry", 2), ("sky", 3), ("film", 4), ("happy", 8))
        for style, count in cases:
            with self.subTest(style=style):
                app = _CaptureSession(self.directory / style, style)
                for index, color in enumerate(COLORS[:count]):
                    path = app.shoot(color)
                    self.assertEqual(app._capture_slots[index], path)
                    if index + 1 < count:
                        self.assertIsNone(app._last_framed_path)
                        self.assertFalse(list(app._framed_store.directory.glob("*.png")))
                saved = self.assert_frame(app, COLORS[:count])
                app._on_capture_primary()
                self.assertEqual(app._page, "result")
                self.assertEqual(list(app._framed_store.directory.iterdir()), [saved])

    def test_eight_slot_retake_changes_only_target_and_keeps_old_files(self) -> None:
        app = _CaptureSession(self.directory, "happy")
        paths = [app.shoot(color) for color in COLORS]
        original = self.assert_frame(app, COLORS)
        before = {path: path.read_bytes() for path in [original, *paths]}
        previews = app._slot_preview_arrays.copy()
        target = 5
        app._toggle_slot_selection(target)
        app._arm_selected_replacement()
        new_photo = app.shoot(REPLACEMENT)
        self.assertNotIn(new_photo, paths)
        paths[target] = new_photo
        self.assertEqual(app._capture_slots, paths)
        expected = COLORS.copy()
        expected[target] = REPLACEMENT
        self.assertNotEqual(self.assert_frame(app, expected), original)
        for path, data in before.items():
            self.assertEqual(path.read_bytes(), data, path.name)
        for index, preview in enumerate(previews):
            if index != target:
                self.assertIs(app._slot_preview_arrays[index], preview)

    def test_partial_retake_survives_unreadable_photo_then_fills_next_slot(self) -> None:
        app = _CaptureSession(self.directory, "sky")
        first, second = app.shoot(COLORS[0]), app.shoot(COLORS[1])
        app._toggle_slot_selection(1)
        app._arm_selected_replacement()
        bad_photo = self.directory / "broken.png"
        bad_photo.write_bytes(b"not a png")
        app._handle_photo_saved({"path": bad_photo})
        self.assertEqual(app._capture_slots, [first, second, None])
        self.assertEqual(app._replacement_target, 1)
        replacement = app.shoot(REPLACEMENT)
        self.assertEqual(app._capture_slots, [first, replacement, None])
        self.assertIsNone(app._last_framed_path)
        self.assertIsNone(app._replacement_target)
        app.shoot(COLORS[2])
        self.assert_frame(app, [COLORS[0], REPLACEMENT, COLORS[2]])

    def test_continue_retries_failed_save_and_never_shows_empty_result(self) -> None:
        app = _CaptureSession(self.directory, "cherry")
        error = FramedPhotoSaveError("disk full")
        with patch.object(app._framed_store, "save", side_effect=error) as save:
            paths = [app.shoot(color) for color in COLORS[:2]]
            self.assertEqual(app._page, "capture")
            app._on_capture_primary()
            self.assertEqual(save.call_count, 2)
            self.assertEqual(app._show_action_error.call_count, 2)
            self.assertEqual(app._page, "capture")
            self.assertIsNone(app._last_framed_path)
            self.assertIsNone(app._result_image)
            self.assertEqual(app._capture_slots, paths)
        app._on_capture_primary()
        self.assertEqual(app._page, "result")
        self.assertEqual(app._photo_store.existing_count(), 2)
        self.assert_frame(app, COLORS[:2])


if __name__ == "__main__":
    unittest.main()
