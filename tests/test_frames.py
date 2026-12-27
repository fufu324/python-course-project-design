from __future__ import annotations

import unittest
from datetime import datetime
from pathlib import Path
from unittest.mock import patch

import numpy as np
from PIL import Image

from studio.frames import (
    EMPTY_OPENING_COLOR,
    FRAME_STYLES,
    FRAME_TYPES,
    FramedPhotoSaveError,
    FramedPhotoStore,
    flatten_framed_photo,
    frame_content_box,
    get_frame_type,
    load_frame_art,
    render_framed_photo,
    styles_for_type,
    trimmed_frame_art,
)
from tests.helpers import make_test_directory, remove_test_directory


class FrameCatalogAndAssetTests(unittest.TestCase):
    def test_catalog_has_22_assets_across_five_types(self) -> None:
        self.assertEqual(len(FRAME_TYPES), 5)
        self.assertEqual(len(FRAME_STYLES), 22)
        self.assertEqual(len({style.id for style in FRAME_STYLES}), 22)
        expected = {
            "solo": (7, 1),
            "duo": (3, 2),
            "trio": (6, 3),
            "quad": (3, 4),
            "multi": (3, 8),
        }
        for frame_type in FRAME_TYPES:
            with self.subTest(type_id=frame_type.id):
                count, slots = expected[frame_type.id]
                self.assertEqual(len(styles_for_type(frame_type.id)), count)
                self.assertEqual(frame_type.slot_count, slots)

    def test_every_frame_asset_is_valid_and_has_expected_openings(self) -> None:
        for style in FRAME_STYLES:
            with self.subTest(style_id=style.id):
                self.assertTrue(style.path.is_file(), style.path)
                art = load_frame_art(style.id)
                expected = get_frame_type(style.type_id).slot_count
                self.assertEqual(len(art.openings), expected)
                self.assertEqual(art.hole_mask.size, art.image.size)
                self.assertEqual(art.image.mode, "RGBA")
                self.assertEqual(
                    np.asarray(art.hole_mask).max(),
                    255,
                )
                for opening in art.openings:
                    self.assertGreater(opening.width, 0)
                    self.assertGreater(opening.height, 0)
                    self.assertGreaterEqual(opening.x, 0)
                    self.assertGreaterEqual(opening.y, 0)
                    self.assertLessEqual(opening.x + opening.width, art.image.width)
                    self.assertLessEqual(opening.y + opening.height, art.image.height)

    def test_content_box_trims_outer_padding_and_matches_trimmed_art(self) -> None:
        for style in FRAME_STYLES:
            with self.subTest(style_id=style.id):
                art = load_frame_art(style.id)
                box = frame_content_box(style.id)
                trimmed = trimmed_frame_art(style.id)
                self.assertEqual(
                    trimmed.size,
                    (box[2] - box[0], box[3] - box[1]),
                )
                self.assertLessEqual(trimmed.width, art.image.width)
                self.assertLessEqual(trimmed.height, art.image.height)


class FrameRenderingTests(unittest.TestCase):
    @staticmethod
    def _sample_photo(color: tuple[int, int, int]) -> Image.Image:
        array = np.empty((120, 180, 3), dtype=np.uint8)
        array[:, :, 0] = color[0]
        array[:, :, 1] = color[1]
        array[:, :, 2] = color[2]
        return Image.fromarray(array, "RGB")

    def test_render_size_matches_trimmed_art_and_openings_are_filled(self) -> None:
        for index, style in enumerate(FRAME_STYLES):
            with self.subTest(style_id=style.id):
                art = load_frame_art(style.id)
                box = frame_content_box(style.id)
                rendered = render_framed_photo(
                    style.id,
                    [None] * get_frame_type(style.type_id).slot_count,
                    target_long_edge=None,
                )
                self.assertEqual(rendered.mode, "RGBA")
                self.assertEqual(rendered.size, trimmed_frame_art(style.id).size)
                pixels = np.asarray(rendered)
                for opening in art.openings:
                    center_x = opening.x - box[0] + opening.width // 2
                    center_y = opening.y - box[1] + opening.height // 2
                    self.assertEqual(
                        tuple(int(value) for value in pixels[center_y, center_x]),
                        EMPTY_OPENING_COLOR,
                    )

                photo = self._sample_photo((40 + index * 7, 110, 180))
                filled = render_framed_photo(
                    style.id,
                    [photo] * get_frame_type(style.type_id).slot_count,
                    target_long_edge=400,
                )
                self.assertEqual(max(filled.size), 400)
                content_width, content_height = rendered.size
                self.assertLessEqual(
                    abs(
                        filled.width * content_height
                        - filled.height * content_width
                    ),
                    max(content_width, content_height),
                )

    def test_render_uses_photos_inside_openings_and_frame_on_top(self) -> None:
        rendered = render_framed_photo(
            "pals",
            [self._sample_photo((20, 190, 80))],
            target_long_edge=None,
        )
        pixels = np.asarray(rendered)
        box = frame_content_box("pals")
        opening = load_frame_art("pals").openings[0]
        center = pixels[
            opening.y - box[1] + opening.height // 2,
            opening.x - box[0] + opening.width // 2,
        ]
        np.testing.assert_array_equal(center[:3], np.array([20, 190, 80]))
        self.assertEqual(int(center[3]), 255)
        self.assertLess(int(pixels[:, :, 3].min()), 255)

    def test_render_rejects_wrong_photo_count_and_invalid_target(self) -> None:
        with self.assertRaises(ValueError):
            render_framed_photo("pals", [])
        with self.assertRaises(ValueError):
            render_framed_photo("cherry", [self._sample_photo((1, 2, 3))])
        for invalid in (0, -1, True, 1.5):
            with self.subTest(target=invalid):
                with self.assertRaises(ValueError):
                    render_framed_photo(
                        "pals",
                        [None],
                        target_long_edge=invalid,  # type: ignore[arg-type]
                    )

    def test_flatten_applies_opaque_scrapbook_matte(self) -> None:
        transparent = Image.new("RGBA", (8, 8), (0, 0, 0, 0))
        flattened = flatten_framed_photo(transparent)
        self.assertEqual(flattened.mode, "RGB")
        self.assertEqual(flattened.getpixel((0, 0)), (255, 247, 243))


class FramedPhotoStoreTests(unittest.TestCase):
    def setUp(self) -> None:
        self.directory = make_test_directory() / "framed"

    def tearDown(self) -> None:
        remove_test_directory(self.directory.parent)

    def test_save_uses_unique_names_and_writes_png(self) -> None:
        image = Image.new("RGB", (48, 32), (190, 90, 110))
        created = datetime(2026, 12, 16, 12, 0, 0)
        store = FramedPhotoStore(self.directory)
        first = store.save(image, created_at=created)
        second = store.save(image, created_at=created)
        self.assertEqual(first.name, "framed_20261216_120000_000000.png")
        self.assertEqual(second.name, "framed_20261216_120000_000000_2.png")
        self.assertNotEqual(first, second)
        for path in (first, second):
            with Image.open(path) as saved:
                self.assertEqual(saved.format, "PNG")
                self.assertEqual(saved.mode, "RGB")
                self.assertEqual(saved.size, image.size)

    def test_atomic_replace_failure_cleans_temporary_file(self) -> None:
        store = FramedPhotoStore(self.directory)
        image = Image.new("RGB", (24, 24), (10, 20, 30))
        with patch("studio.frames.os.replace", side_effect=OSError("disk full")):
            with self.assertRaises(FramedPhotoSaveError):
                store.save(image, created_at=datetime(2026, 1, 2, 3, 4, 5))
        directory = store.ensure_directory()
        self.assertEqual(list(directory.iterdir()), [])

    def test_save_rejects_empty_image(self) -> None:
        store = FramedPhotoStore(self.directory)
        with self.assertRaises(FramedPhotoSaveError):
            store.save(Image.new("RGB", (0, 0)))


if __name__ == "__main__":
    unittest.main()
