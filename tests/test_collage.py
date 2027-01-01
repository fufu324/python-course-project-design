from __future__ import annotations

import gc
import math
import unittest
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import cv2
import numpy as np
import tkinter as tk
from PIL import Image

from studio.collage import (
    COLLAGE_OUTPUT_SCALE,
    COLLAGE_TEMPLATES,
    EMPTY_SLOT_COLOR,
    MAX_COLLAGE_SLOTS,
    MAX_ZOOM,
    MIN_ZOOM,
    CollageSaveError,
    CollageStore,
    CollageView,
    clamp_opening_view,
    clamp_view,
    collage_slot_at_point,
    get_collage_template,
    opening_pan_limits,
    pan_limits,
    render_collage,
    render_collage_slots,
)
from studio.m1_app import M1Application, PRIMARY_COLOR, LINE_COLOR
from studio.photos import PhotoStore
from tests.helpers import make_test_directory, remove_test_directory
from tests.test_m1_workflow import FakeCameraReader, FakeVisionProcessor


def _find_button(widget: tk.Widget, text: str) -> tk.Button | None:
    if widget.winfo_class() == "Button":
        try:
            if str(widget.cget("text")) == text:
                return widget  # type: ignore[return-value]
        except tk.TclError:
            pass
    for child in widget.winfo_children():
        found = _find_button(child, text)
        if found is not None:
            return found
    return None


def _solid_photo(size: tuple[int, int], color: tuple[int, int, int]) -> Image.Image:
    return Image.new("RGB", size, color)


def _striped_photo() -> Image.Image:
    width, height = 1600, 900
    array = np.zeros((height, width, 3), dtype=np.uint8)
    array[:, : width // 3] = (220, 40, 40)
    array[:, width // 3 : (2 * width) // 3] = (40, 180, 80)
    array[:, (2 * width) // 3 :] = (40, 80, 220)
    return Image.fromarray(array, mode="RGB")


def _slot_center_event(app: M1Application, slot: int, *, delta: int = 120) -> SimpleNamespace:
    template = get_collage_template(app._collage_template_id)
    opening = template.openings[slot]
    area_width, area_height = app._collage_preview_area_size
    display_width, display_height = app._collage_display_size
    scale_x = display_width / template.size[0]
    scale_y = display_height / template.size[1]
    left = area_width // 2 - display_width // 2
    top = area_height // 2 - display_height // 2
    x = left + (opening.x + opening.width / 2.0) * scale_x
    y = top + (opening.y + opening.height / 2.0) * scale_y
    return SimpleNamespace(x=int(round(x)), y=int(round(y)), delta=delta)


class CollageTemplateTests(unittest.TestCase):
    def test_templates_are_split_into_three_assets_with_matching_openings(self) -> None:
        expected = {
            "quad_2x2": ((562, 838), 4),
            "strip_4": ((281, 838), 4),
            "duo_landscape": ((463, 297), 2),
        }
        self.assertEqual(
            tuple(template.id for template in COLLAGE_TEMPLATES),
            tuple(expected),
        )
        for template in COLLAGE_TEMPLATES:
            with self.subTest(template=template.id):
                self.assertTrue(template.path.is_file(), template.path)
                with Image.open(template.path) as source:
                    self.assertEqual(source.mode, "RGBA")
                    rgba = np.array(source)
                self.assertEqual((rgba.shape[1], rgba.shape[0]), template.size)
                size, opening_count = expected[template.id]
                self.assertEqual(template.size, size)
                self.assertEqual(len(template.openings), opening_count)

                alpha = rgba[:, :, 3]
                count, _labels, stats, _ = cv2.connectedComponentsWithStats(
                    (alpha == 0).astype(np.uint8),
                    connectivity=4,
                )
                boxes = []
                for label in range(1, count):
                    area = int(stats[label, cv2.CC_STAT_AREA])
                    if area < 5000:
                        continue
                    boxes.append(
                        (
                            int(stats[label, cv2.CC_STAT_LEFT]),
                            int(stats[label, cv2.CC_STAT_TOP]),
                            int(stats[label, cv2.CC_STAT_WIDTH]),
                            int(stats[label, cv2.CC_STAT_HEIGHT]),
                        )
                    )
                boxes.sort(key=lambda box: (box[1], box[0]))
                expected_boxes = sorted(
                    (
                        (opening.x, opening.y, opening.width, opening.height)
                        for opening in template.openings
                    ),
                    key=lambda box: (box[1], box[0]),
                )
                self.assertEqual(boxes, expected_boxes)
                self.assertEqual(int(alpha[0, 0]), 255)

    def test_clamp_view_keeps_the_photo_covering_every_opening(self) -> None:
        template = get_collage_template("quad_2x2")
        photo_size = (1280, 720)
        limits_at_one = pan_limits(photo_size, template, 1.0)
        self.assertGreater(limits_at_one[0], 0.0)
        self.assertAlmostEqual(limits_at_one[1], 0.0, places=6)

        clamped = clamp_view(CollageView(zoom=1.0, pan_x=9999, pan_y=-9999), photo_size, template)
        self.assertAlmostEqual(clamped.pan_x, limits_at_one[0], places=6)
        self.assertAlmostEqual(clamped.pan_y, 0.0, places=6)

        fallback = clamp_view(
            CollageView(zoom=math.nan, pan_x=math.inf, pan_y=math.nan),
            photo_size,
            template,
        )
        self.assertEqual(fallback, CollageView(zoom=MIN_ZOOM, pan_x=0.0, pan_y=0.0))
        self.assertEqual(
            clamp_view(CollageView(zoom=0.2), photo_size, template).zoom,
            MIN_ZOOM,
        )
        self.assertEqual(
            clamp_view(CollageView(zoom=99.0), photo_size, template).zoom,
            MAX_ZOOM,
        )

        limits_at_two = pan_limits(photo_size, template, 2.0)
        self.assertGreater(limits_at_two[0], limits_at_one[0])
        self.assertGreater(limits_at_two[1], 0.0)
        for zoom in (1.0, 1.5, 2.0, MAX_ZOOM):
            view = clamp_view(CollageView(zoom=zoom, pan_x=9999, pan_y=9999), photo_size, template)
            for opening in template.openings:
                scale = max(
                    opening.width / photo_size[0],
                    opening.height / photo_size[1],
                ) * view.zoom
                self.assertGreaterEqual(photo_size[0] * scale + 1e-6, opening.width)
                self.assertGreaterEqual(photo_size[1] * scale + 1e-6, opening.height)
                limit_x, limit_y = pan_limits(photo_size, template, view.zoom)
                self.assertLessEqual(abs(view.pan_x), limit_x + 1e-6)
                self.assertLessEqual(abs(view.pan_y), limit_y + 1e-6)


class CollageRenderTests(unittest.TestCase):
    def test_render_fills_every_opening_and_preserves_the_frame(self) -> None:
        photo_color = (255, 140, 0)
        photo = _solid_photo((1280, 720), photo_color)
        original_photo_bytes = photo.tobytes()
        for template in COLLAGE_TEMPLATES:
            with self.subTest(template=template.id):
                with Image.open(template.path) as source:
                    template_rgba = np.array(source.convert("RGBA"))
                rendered = render_collage(photo, template, CollageView())
                self.assertEqual(rendered.mode, "RGB")
                self.assertEqual(rendered.size, template.size)
                result = np.array(rendered)
                for opening in template.openings:
                    center = result[
                        opening.y + opening.height // 2,
                        opening.x + opening.width // 2,
                    ]
                    self.assertEqual(tuple(int(v) for v in center), photo_color)
                opaque = template_rgba[:, :, 3] == 255
                self.assertTrue(
                    np.array_equal(result[opaque], template_rgba[:, :, :3][opaque])
                )
        self.assertEqual(photo.tobytes(), original_photo_bytes)

    def test_supersampled_render_keeps_framing_and_rejects_invalid_scale(self) -> None:
        template = get_collage_template("duo_landscape")
        photo = _striped_photo()
        baseline = render_collage(photo, template, CollageView())
        scaled = render_collage(
            photo,
            template,
            CollageView(),
            output_scale=COLLAGE_OUTPUT_SCALE,
        )
        self.assertEqual(
            scaled.size,
            (
                template.size[0] * COLLAGE_OUTPUT_SCALE,
                template.size[1] * COLLAGE_OUTPUT_SCALE,
            ),
        )
        opening = template.openings[0]
        baseline_pixel = baseline.getpixel(
            (
                opening.x + opening.width // 2,
                opening.y + opening.height // 2,
            )
        )
        scaled_pixel = scaled.getpixel(
            (
                (opening.x + opening.width // 2) * COLLAGE_OUTPUT_SCALE,
                (opening.y + opening.height // 2) * COLLAGE_OUTPUT_SCALE,
            )
        )
        self.assertEqual(scaled_pixel, baseline_pixel)
        for invalid_scale in (0, -1, True, 1.5):
            with self.subTest(output_scale=invalid_scale):
                with self.assertRaises(ValueError):
                    render_collage(
                        photo,
                        template,
                        CollageView(),
                        output_scale=invalid_scale,  # type: ignore[arg-type]
                    )

    def test_rounded_window_corners_stay_covered_by_the_template_frame(self) -> None:
        template = get_collage_template("strip_4")
        photo = _solid_photo((1280, 720), (255, 140, 0))
        top_opening = template.openings[0]
        with Image.open(template.path) as source:
            template_rgba = np.array(source.convert("RGBA"))
        self.assertEqual(int(template_rgba[top_opening.y, top_opening.x, 3]), 255)
        result = np.array(render_collage(photo, template, CollageView()))
        self.assertEqual(
            tuple(int(v) for v in result[top_opening.y, top_opening.x]),
            tuple(int(v) for v in template_rgba[top_opening.y, top_opening.x, :3]),
        )

    def test_zoom_and_drag_change_the_visible_photo_region(self) -> None:
        template = get_collage_template("duo_landscape")
        photo = _striped_photo()
        opening = template.openings[0]
        center = (opening.y + opening.height // 2, opening.x + opening.width // 2)

        centered = np.array(render_collage(photo, template, CollageView()))
        red, green, blue = (int(v) for v in centered[center])
        self.assertTrue(green > red and green > blue, (red, green, blue))

        zoomed = np.array(
            render_collage(photo, template, CollageView(zoom=2.0))
        )
        self.assertFalse(np.array_equal(zoomed, centered))

        limit_x, _ = pan_limits(photo.size, template, 1.0)
        left_pan = np.array(
            render_collage(
                photo,
                template,
                clamp_view(CollageView(pan_x=limit_x), photo.size, template),
            )
        )
        red, green, blue = (int(v) for v in left_pan[center])
        self.assertTrue(red > green and red > blue, (red, green, blue))

        right_pan = np.array(
            render_collage(
                photo,
                template,
                clamp_view(CollageView(pan_x=-limit_x), photo.size, template),
            )
        )
        red, green, blue = (int(v) for v in right_pan[center])
        self.assertTrue(blue > red and blue > green, (red, green, blue))

    def test_render_rejects_invalid_inputs(self) -> None:
        template = get_collage_template("quad_2x2")
        self.assertEqual(
            render_collage(
                Image.new("RGB", (1, 1)),
                template,
                CollageView(zoom=0.0),
            ).size,
            template.size,
        )
        with self.assertRaises(ValueError):
            render_collage(None, template, CollageView())  # type: ignore[arg-type]
        with self.assertRaises(KeyError):
            get_collage_template("missing")


class CollageSlotRenderTests(unittest.TestCase):
    def test_render_slots_uses_each_photo_and_shows_empty_placeholder(self) -> None:
        template = get_collage_template("quad_2x2")
        colors = ((220, 40, 40), (40, 180, 80), (40, 80, 220), (240, 190, 30))
        photos = [_solid_photo((1280, 720), color) for color in colors]
        views = [CollageView() for _ in template.openings]

        rendered = render_collage_slots(photos, template, views)
        self.assertEqual(rendered.size, template.size)
        result = np.array(rendered)
        for opening, color in zip(template.openings, colors):
            center = result[
                opening.y + opening.height // 2,
                opening.x + opening.width // 2,
            ]
            self.assertEqual(tuple(int(v) for v in center), color)

        partial = render_collage_slots(
            [photos[0], None, photos[2], None],
            template,
            views,
        )
        partial_result = np.array(partial)
        for index in (1, 3):
            opening = template.openings[index]
            center = partial_result[
                opening.y + opening.height // 2,
                opening.x + opening.width // 2,
            ]
            self.assertEqual(tuple(int(v) for v in center), EMPTY_SLOT_COLOR)

        with self.assertRaises(ValueError):
            render_collage_slots(photos[:2], template, views)
        with self.assertRaises(ValueError):
            render_collage_slots(photos, template, views[:2])

    def test_slot_views_clamp_and_do_not_share_framing(self) -> None:
        template = get_collage_template("duo_landscape")
        photo = _striped_photo()
        photos = [photo, photo]
        centered_view = CollageView()
        centered = np.array(
            render_collage_slots(photos, template, [centered_view, centered_view])
        )
        zoomed_view = CollageView(zoom=2.0)
        zoomed = np.array(
            render_collage_slots(photos, template, [zoomed_view, centered_view])
        )
        first, second = template.openings
        first_slice = (slice(first.y + 20, first.y + first.height - 20), slice(first.x + 20, first.x + first.width - 20))
        second_slice = (slice(second.y + 20, second.y + second.height - 20), slice(second.x + 20, second.x + second.width - 20))
        self.assertFalse(np.array_equal(centered[first_slice], zoomed[first_slice]))
        self.assertTrue(np.array_equal(centered[second_slice], zoomed[second_slice]))

        limit_x, limit_y = opening_pan_limits(first, photo.size, 2.0)
        self.assertGreater(limit_x, 0.0)
        self.assertGreater(limit_y, 0.0)
        clamped = clamp_opening_view(
            CollageView(zoom=99.0, pan_x=99999.0, pan_y=-99999.0),
            photo.size,
            first,
        )
        self.assertEqual(clamped.zoom, MAX_ZOOM)
        max_x, max_y = opening_pan_limits(first, photo.size, MAX_ZOOM)
        self.assertAlmostEqual(clamped.pan_x, max_x, places=6)
        self.assertAlmostEqual(clamped.pan_y, -max_y, places=6)

        for opening in template.openings:
            self.assertEqual(
                collage_slot_at_point(
                    template,
                    opening.x + opening.width / 2.0,
                    opening.y + opening.height / 2.0,
                ),
                template.openings.index(opening),
            )
        self.assertIsNone(collage_slot_at_point(template, 0, 0))

    def test_legacy_single_photo_renderer_still_fills_all_slots(self) -> None:
        template = get_collage_template("strip_4")
        photo = _solid_photo((640, 480), (10, 70, 140))
        legacy = render_collage(photo, template, CollageView(zoom=1.5))
        slots = render_collage_slots(
            [photo] * len(template.openings),
            template,
            [CollageView(zoom=1.5)] * len(template.openings),
        )
        self.assertTrue(np.array_equal(np.array(legacy), np.array(slots)))


class CollageStoreTests(unittest.TestCase):
    def test_encoder_failure_removes_incomplete_file(self) -> None:
        directory = make_test_directory()
        try:
            with patch.object(Image.Image, "save", side_effect=OSError("磁盘已满")):
                with self.assertRaises(CollageSaveError):
                    CollageStore(directory).save(Image.new("RGB", (32, 32)))
            self.assertEqual(list(directory.iterdir()), [])
        finally:
            remove_test_directory(directory)

    def test_store_saves_unique_pngs_and_lists_only_collages(self) -> None:
        directory = make_test_directory()
        try:
            store = CollageStore(directory)
            image = Image.new("RGB", (463, 297), (10, 20, 30))
            timestamp = datetime(2026, 12, 17, 9, 30, 0, 123456)
            first = store.save(image, created_at=timestamp)
            second = store.save(image, created_at=timestamp)
            (directory / "collage_note.txt").write_text("note", encoding="utf-8")
            (directory / "photo_20261217_093000_000000.png").write_bytes(b"photo")

            self.assertEqual(first.name, "collage_20261217_093000_123456.png")
            self.assertEqual(second.name, "collage_20261217_093000_123456_2.png")
            self.assertEqual(first.parent, directory)
            self.assertEqual(store.list_collages(limit=1), [second])
            self.assertEqual(store.list_collages(limit=None), [second, first])
            self.assertEqual(store.list_collages(limit=0), [])
            self.assertFalse(list(directory.glob(".collage-*.tmp")))
            with Image.open(first) as saved:
                self.assertEqual(saved.size, (463, 297))
                self.assertEqual(saved.convert("RGB").getpixel((0, 0)), (10, 20, 30))
            with self.assertRaises(CollageSaveError):
                store.save(None)  # type: ignore[arg-type]

            blocked = directory / "not-a-directory"
            blocked.write_text("file", encoding="utf-8")
            with self.assertRaises(CollageSaveError):
                CollageStore(blocked).save(image)
        finally:
            remove_test_directory(directory)


class CollageEditorTests(unittest.TestCase):
    def setUp(self) -> None:
        self.directory = make_test_directory()
        self.settings_path = self.directory / "settings.json"
        self.photos_dir = self.directory / "photos"
        self.collages_dir = self.directory / "collages"
        self.report_path = self.directory / "m2_report.json"

    def tearDown(self) -> None:
        remove_test_directory(self.directory)
        gc.collect()

    @contextmanager
    def _create_app(self):
        with (
            patch("studio.m1_app.VisionProcessor", FakeVisionProcessor),
            patch("studio.m1_app.CameraReader", FakeCameraReader),
            patch("studio.m1_app.SETTINGS_PATH", self.settings_path),
            patch("studio.m1_app.PHOTOS_DIR", self.photos_dir),
            patch("studio.m1_app.COLLAGES_DIR", self.collages_dir),
            patch("studio.m1_app.M2_REPORT_PATH", self.report_path),
        ):
            app = M1Application()
            app.root.withdraw()
            for attribute in (
                "_start_worker_job",
                "_poll_events_job",
                "_poll_preview_job",
            ):
                app._cancel_job(attribute)
            try:
                yield app
            finally:
                app._closing = True
                app._cancel_polling(keep_events=False)
                try:
                    app.root.destroy()
                except Exception:
                    pass

    def _create_sample_photo(
        self,
        color: tuple[int, int, int] = (60, 60, 60),
        *,
        minute: int = 0,
    ) -> Path:
        store = PhotoStore(self.photos_dir)
        frame = np.full((720, 1280, 3), color[::-1], dtype=np.uint8)
        return store.save(
            frame,
            captured_at=datetime(2026, 12, 17, 10, minute, 0, 0),
        )

    def test_photo_preview_opens_editor_with_first_slot_and_escape_closes_it(self) -> None:
        photo = self._create_sample_photo()
        with self._create_app() as app:
            with patch(
                "studio.m1_app.get_screen_work_area",
                return_value=(0, 0, 1440, 900),
            ):
                app._show_photo_preview(photo)
                app.root.update_idletasks()
                preview_window = app._photo_preview_window
                self.assertIsNotNone(preview_window)
                assert preview_window is not None
                collage_button = _find_button(preview_window, "制作拼贴")
                self.assertIsNotNone(collage_button)
                assert collage_button is not None
                collage_button.invoke()
                app.root.update_idletasks()

            self.assertIsNone(app._photo_preview_window)
            window = app._collage_window
            self.assertIsNotNone(window)
            assert window is not None
            self.assertTrue(window.winfo_exists())
            self.assertEqual(app._collage_source_path, photo)
            self.assertEqual(app._collage_slot_paths[0], photo)
            self.assertTrue(all(path is None for path in app._collage_slot_paths[1:]))
            self.assertIn(photo, app._collage_photo_choices)
            self.assertEqual(app._collage_template_id, "quad_2x2")
            self.assertIsNotNone(app._collage_preview_photo)
            self.assertEqual(
                set(app._collage_template_cards),
                {template.id for template in COLLAGE_TEMPLATES},
            )
            self.assertEqual(
                app._collage_template_cards["quad_2x2"]["card"].cget(
                    "highlightbackground"
                ),
                PRIMARY_COLOR,
            )
            self.assertEqual(
                app._collage_template_cards["strip_4"]["card"].cget(
                    "highlightbackground"
                ),
                LINE_COLOR,
            )
            self.assertIn("趣味拼贴", window.title())
            self.assertIn(photo.name, window.title())
            self.assertTrue(app._shortcut_blocked())

            self.assertEqual(app._on_escape_key(None), "break")
            self.assertIsNone(app._collage_window)
            self.assertIsNone(app._collage_source_image)
            self.assertTrue(all(path is None for path in app._collage_slot_paths))
            self.assertEqual(app._collage_image_cache, {})
            self.assertFalse(app._shortcut_blocked())

    def test_main_entry_autofills_recent_photos_and_choice_replaces_only_current_slot(self) -> None:
        photos = [
            self._create_sample_photo((220, 40, 40), minute=0),
            self._create_sample_photo((40, 180, 80), minute=1),
            self._create_sample_photo((40, 80, 220), minute=2),
            self._create_sample_photo((240, 190, 30), minute=3),
        ]
        with self._create_app() as app:
            with patch(
                "studio.m1_app.get_screen_work_area",
                return_value=(0, 0, 1440, 900),
            ):
                self.assertEqual(app.collage_entry_button.cget("text"), "趣味拼贴")
                app.collage_entry_button.invoke()
                app.root.update_idletasks()

            window = app._collage_window
            self.assertIsNotNone(window)
            assert window is not None
            self.assertEqual(app._collage_slot_paths, list(reversed(photos)))
            self.assertEqual(len(app._collage_slot_paths), MAX_COLLAGE_SLOTS)
            self.assertIn("多照片拼贴", window.title())
            self.assertIsNotNone(app._collage_preview_photo)
            self.assertEqual(len(app._collage_photo_choices), 4)

            slot_two_event = _slot_center_event(app, 2)
            app._on_collage_drag_start(slot_two_event)
            app._on_collage_drag_end(slot_two_event)
            self.assertEqual(app._collage_selected_slot, 2)
            self.assertIn("第 3 格", app._collage_slot_var.get())
            before = list(app._collage_slot_paths)
            replacement = photos[0]
            app._collage_photo_choice_entries[replacement]["button"].invoke()
            self.assertEqual(app._collage_slot_paths[2], replacement)
            self.assertEqual(app._collage_slot_paths[0], before[0])
            self.assertEqual(app._collage_slot_paths[1], before[1])
            self.assertEqual(app._collage_slot_paths[3], before[3])
            self.assertEqual(app._collage_source_path, photos[3])

    def test_local_photo_choice_and_corrupt_file_keep_previous_slot_photo(self) -> None:
        photo = self._create_sample_photo()
        local_photo = self.directory / "local_choice.png"
        Image.new("RGB", (900, 600), (12, 34, 56)).save(local_photo)
        with self._create_app() as app:
            with patch(
                "studio.m1_app.get_screen_work_area",
                return_value=(0, 0, 1440, 900),
            ):
                app._open_collage_window(photo)
                app.root.update_idletasks()
            app._select_collage_slot(1)
            with patch(
                "studio.m1_app.filedialog.askopenfilename",
                return_value=str(local_photo),
            ) as askopen:
                app._choose_collage_local_photo()
            askopen.assert_called_once()
            self.assertEqual(app._collage_slot_paths[1], local_photo)
            self.assertEqual(app._collage_slot_images[1].size, (900, 600))
            self.assertEqual(app._collage_slot_paths[0], photo)

            bad_path = self.directory / "broken.png"
            bad_path.write_bytes(b"not an image")
            with patch(
                "studio.m1_app.filedialog.askopenfilename",
                return_value=str(bad_path),
            ), patch("studio.m1_app.messagebox.showerror") as showerror:
                app._choose_collage_local_photo()
            showerror.assert_called_once()
            self.assertEqual(app._collage_slot_paths[1], local_photo)
            self.assertEqual(app._collage_slot_images[1].size, (900, 600))
            self.assertIn("照片无法读取", app._collage_status_var.get())

            with patch(
                "studio.m1_app.filedialog.askopenfilename",
                return_value="",
            ):
                app._choose_collage_local_photo()
            self.assertEqual(app._collage_slot_paths[1], local_photo)

    def test_each_slot_zooms_drags_resets_and_remembers_template_views(self) -> None:
        for minute, color in enumerate(
            ((220, 40, 40), (40, 180, 80), (40, 80, 220), (240, 190, 30))
        ):
            self._create_sample_photo(color, minute=minute)
        with self._create_app() as app:
            with patch(
                "studio.m1_app.get_screen_work_area",
                return_value=(0, 0, 1440, 900),
            ):
                app._open_collage_window()
                app.root.update_idletasks()
            self.assertIsNotNone(app._collage_window)
            self.assertEqual(app._collage_zoom_percent_var.get(), "100%")
            self.assertEqual(
                str(app._collage_zoom_out_button.cget("state")),
                str(tk.DISABLED),
            )

            app._set_collage_zoom(2.0)
            template = get_collage_template("quad_2x2")
            slot_zero_photo = app._collage_slot_images[0]
            limits = opening_pan_limits(
                template.openings[0],
                slot_zero_photo.size,
                2.0,
            )
            display_scale = app._collage_display_scale
            start_event = _slot_center_event(app, 0)
            self.assertEqual(app._on_collage_drag_start(start_event), "break")
            self.assertEqual(
                app._on_collage_drag_motion(
                    SimpleNamespace(x=start_event.x + 30, y=start_event.y + 20)
                ),
                "break",
            )
            dragged = app._collage_views["quad_2x2"][0]
            self.assertAlmostEqual(
                dragged.pan_x,
                min(30.0 / display_scale, limits[0]),
                places=5,
            )
            self.assertAlmostEqual(
                dragged.pan_y,
                min(20.0 / display_scale, limits[1]),
                places=5,
            )
            app._on_collage_drag_end(None)
            self.assertIsNone(app._collage_drag_start)

            wheel_event = _slot_center_event(app, 2, delta=120)
            app._on_collage_mouse_wheel(wheel_event)
            self.assertEqual(app._collage_selected_slot, 2)
            self.assertAlmostEqual(app._collage_views["quad_2x2"][2].zoom, 1.1, places=6)
            self.assertAlmostEqual(app._collage_views["quad_2x2"][0].zoom, 2.0, places=6)
            self.assertEqual(app._collage_views["quad_2x2"][1], CollageView())
            app._reset_collage_view()
            self.assertEqual(app._collage_views["quad_2x2"][2], CollageView())
            self.assertAlmostEqual(app._collage_views["quad_2x2"][0].zoom, 2.0, places=6)

            app._select_collage_slot(1)
            app._set_collage_zoom(1.5)
            app._set_collage_pan(99999, -99999)
            slot_one_limits = opening_pan_limits(
                template.openings[1],
                app._collage_slot_images[1].size,
                1.5,
            )
            slot_one_view = app._collage_views["quad_2x2"][1]
            self.assertAlmostEqual(slot_one_view.pan_x, slot_one_limits[0], places=5)
            self.assertAlmostEqual(slot_one_view.pan_y, -slot_one_limits[1], places=5)
            self.assertAlmostEqual(app._collage_views["quad_2x2"][0].zoom, 2.0, places=6)

            saved_quad_views = list(app._collage_views["quad_2x2"])
            quad_display_size = app._collage_display_size
            app._select_collage_template("strip_4")
            self.assertEqual(app._collage_template_id, "strip_4")
            self.assertNotEqual(app._collage_display_size, quad_display_size)
            self.assertEqual(
                app._collage_template_cards["strip_4"]["card"].cget(
                "highlightbackground"),
                PRIMARY_COLOR,
            )
            self.assertEqual(app._current_collage_view(), CollageView())
            app._set_collage_zoom(3.0)
            app._set_collage_pan(12.0, -4.0)
            saved_strip_views = list(app._collage_views["strip_4"])
            app._select_collage_template("quad_2x2")
            self.assertEqual(app._collage_views["quad_2x2"], saved_quad_views)
            app._select_collage_template("strip_4")
            self.assertEqual(app._collage_views["strip_4"], saved_strip_views)
            app._select_collage_template("unknown")
            self.assertEqual(app._collage_template_id, "strip_4")

            app._select_collage_slot(0)
            app._set_collage_zoom(99.0)
            self.assertEqual(app._current_collage_view().zoom, MAX_ZOOM)
            self.assertEqual(app._collage_zoom_percent_var.get(), "400%")
            self.assertEqual(
                str(app._collage_zoom_in_button.cget("state")),
                str(tk.DISABLED),
            )
            app._set_collage_zoom(MIN_ZOOM)
            self.assertEqual(app._collage_zoom_percent_var.get(), "100%")

            app._set_ui_scale(1.1)
            self.assertIsNone(app._collage_window)

    def test_missing_slots_block_save_then_each_slot_is_saved_from_its_own_photo(self) -> None:
        colors = ((220, 40, 40), (40, 180, 80), (40, 80, 220), (240, 190, 30))
        photos = [
            self._create_sample_photo(color, minute=minute)
            for minute, color in enumerate(colors)
        ]
        with self._create_app() as app:
            with patch(
                "studio.m1_app.get_screen_work_area",
                return_value=(0, 0, 1440, 900),
            ):
                app._open_collage_window(photos[0])
                app.root.update_idletasks()
            with patch("studio.m1_app.messagebox.showerror") as showerror:
                self.assertIsNone(app._save_collage())
            showerror.assert_called_once()
            self.assertIn("无法保存", app._collage_status_var.get())
            self.assertIn("第 2、3、4 格", app._collage_status_var.get())
            self.assertFalse(self.collages_dir.exists())

            for slot in (1, 2, 3):
                app._select_collage_slot(slot)
                app._collage_photo_choice_entries[photos[slot]]["button"].invoke()
            self.assertEqual(app._collage_slot_paths, photos)
            saved = app._save_collage()
            self.assertIsNotNone(saved)
            assert saved is not None
            self.assertEqual(saved.parent, self.collages_dir)
            self.assertTrue(saved.is_file())
            self.assertEqual(app._last_collage_path, saved)
            self.assertIn(saved.name, app._collage_status_var.get())
            output_width = 562 * COLLAGE_OUTPUT_SCALE
            output_height = 838 * COLLAGE_OUTPUT_SCALE
            self.assertIn(
                f"{output_width}×{output_height}",
                app._collage_status_var.get(),
            )
            with Image.open(saved) as result:
                self.assertEqual(result.size, (output_width, output_height))
                rgb = np.array(result.convert("RGB"))
            template = get_collage_template("quad_2x2")
            for opening, color in zip(template.openings, colors):
                center = rgb[
                    (opening.y + opening.height // 2) * COLLAGE_OUTPUT_SCALE,
                    (opening.x + opening.width // 2) * COLLAGE_OUTPUT_SCALE,
                ]
                self.assertEqual(tuple(int(v) for v in center), color)
            with Image.open(template.path) as source:
                scaled_frame = source.convert("RGB").resize(
                    (output_width, output_height),
                    Image.Resampling.LANCZOS,
                )
                frame_pixel = tuple(
                    int(v) for v in scaled_frame.getpixel((0, 0))
                )
            self.assertEqual(tuple(int(v) for v in rgb[0, 0]), frame_pixel)

            with patch(
                "studio.m1_app.messagebox.showerror"
            ) as showerror, patch.object(
                app._collage_store,
                "save",
                side_effect=CollageSaveError("磁盘已满"),
            ):
                self.assertIsNone(app._save_collage())
            showerror.assert_called_once()
            self.assertIsNotNone(app._collage_window)
            self.assertIn("保存失败", app._collage_status_var.get())

            with patch("studio.m1_app.os.startfile") as startfile:
                app._open_collages_folder()
            startfile.assert_called_once_with(str(self.collages_dir))

            bad_path = self.directory / "broken.png"
            bad_path.write_bytes(b"not an image")
            app._close_collage_window()
            with patch("studio.m1_app.messagebox.showerror") as showerror:
                app._open_collage_window(bad_path)
            showerror.assert_called_once()
            self.assertIsNone(app._collage_window)


if __name__ == "__main__":
    unittest.main()
