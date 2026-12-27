from __future__ import annotations

import unittest
from datetime import datetime

import cv2
import numpy as np

from studio.image_io import read_image
from studio.catalog import ACCESSORIES, BACKGROUNDS, get_accessory, get_background
from studio.photos import PhotoSaveError, PhotoStore
from studio.preview_buffer import PreviewMailbox
from tests.helpers import make_test_directory, remove_test_directory


class CatalogAndPhotoTests(unittest.TestCase):
    def test_catalog_ids_are_unique_and_lookup_works(self) -> None:
        background_ids = [option.id for option in BACKGROUNDS]
        accessory_ids = [option.id for option in ACCESSORIES]
        self.assertEqual(len(background_ids), len(set(background_ids)))
        self.assertEqual(len(accessory_ids), len(set(accessory_ids)))
        self.assertGreaterEqual(len(background_ids), 3)
        self.assertGreaterEqual(len(accessory_ids), 3)
        self.assertEqual(get_background(background_ids[-1]), BACKGROUNDS[-1])
        self.assertEqual(get_accessory(accessory_ids[-1]), ACCESSORIES[-1])
        with self.assertRaises(KeyError):
            get_background("unknown")
        with self.assertRaises(KeyError):
            get_accessory("unknown")

    def test_all_catalog_assets_exist_and_have_expected_channels(self) -> None:
        for option in BACKGROUNDS:
            image = read_image(option.path, cv2.IMREAD_COLOR)
            self.assertIsNotNone(image, option.path)
            assert image is not None
            self.assertEqual(image.shape, (720, 1280, 3), option.path)
        for option in ACCESSORIES:
            image = read_image(option.path, cv2.IMREAD_UNCHANGED)
            self.assertIsNotNone(image, option.path)
            assert image is not None
            self.assertEqual(image.shape[2], 4, option.path)
            self.assertGreaterEqual(image.shape[1], 800, option.path)
            self.assertGreaterEqual(image.shape[0], 480, option.path)
            if option.category == "glasses":
                self.assertEqual(image.shape, (480, 1024, 4), option.path)
            self.assertGreater(int(image[:, :, 3].max()), 200, option.path)
            self.assertEqual(int(image[:, :, 3].min()), 0, option.path)

    def test_accessory_geometry_is_balanced_and_calibrated_for_try_on(self) -> None:
        for option in ACCESSORIES:
            with self.subTest(option=option.id):
                image = read_image(option.path, cv2.IMREAD_UNCHANGED)
                self.assertIsNotNone(image, option.path)
                assert image is not None
                alpha = image[:, :, 3]
                ys, xs = np.where(alpha > 32)
                x_min, x_max = int(xs.min()), int(xs.max())
                y_min, y_max = int(ys.min()), int(ys.max())

                self.assertGreaterEqual(x_min, 8, option.path)
                self.assertGreaterEqual(alpha.shape[1] - 1 - x_max, 8, option.path)
                self.assertGreaterEqual(y_min, 8, option.path)
                self.assertGreaterEqual(alpha.shape[0] - 1 - y_max, 8, option.path)
                if option.category != "glasses":
                    if option.category == "hat":
                        self.assertLess(option.offset_y_eye_ratio, 0.0)
                        visible_height_in_eye_distances = (
                            (y_max - y_min + 1)
                            / alpha.shape[1]
                            * option.width_to_eye_distance
                        )
                        visible_width_in_eye_distances = (
                            (x_max - x_min + 1)
                            / alpha.shape[1]
                            * option.width_to_eye_distance
                        )
                        bottom_above_eyes = (
                            -option.offset_y_eye_ratio
                            - visible_height_in_eye_distances * 0.5
                        )
                        self.assertGreaterEqual(bottom_above_eyes, 0.90)
                        self.assertLessEqual(bottom_above_eyes, 1.15)
                        self.assertGreaterEqual(visible_width_in_eye_distances, 3.20)
                        self.assertLessEqual(visible_width_in_eye_distances, 4.00)
                    continue

                # Keep glasses temples clear of the edge and preserve a centred silhouette.
                self.assertGreaterEqual(y_min, 24, option.path)
                self.assertGreaterEqual(alpha.shape[0] - 1 - y_max, 24, option.path)
                self.assertLessEqual(abs((x_min + x_max) - (alpha.shape[1] - 1)), 2)

                # Mature try-on overlays cover roughly 2.5x IPD from temple tip to tip.
                visible_width_in_eye_distances = (
                    (x_max - x_min + 1) / alpha.shape[1] * option.width_to_eye_distance
                )
                self.assertGreaterEqual(visible_width_in_eye_distances, 2.35)
                self.assertLessEqual(visible_width_in_eye_distances, 2.70)
                self.assertGreaterEqual(option.offset_y_eye_ratio, 0.008)
                self.assertLessEqual(option.offset_y_eye_ratio, 0.040)

    def test_cat_effect_bundles_a_separate_original_sticker_layer(self) -> None:
        option = get_accessory("cat_eye")
        decoration_path = option.decoration_path
        self.assertIsNotNone(decoration_path)
        assert decoration_path is not None
        self.assertTrue(decoration_path.exists())
        options = option.overlay_options()
        self.assertEqual(options["decoration_path"], decoration_path)
        self.assertEqual(options["decoration_width_to_eye_distance"], 4.2)

        image = read_image(decoration_path, cv2.IMREAD_UNCHANGED)
        self.assertIsNotNone(image, decoration_path)
        assert image is not None
        self.assertEqual(image.shape, (1440, 1400, 4))
        alpha = image[:, :, 3]
        height, width = alpha.shape
        regions = {
            "ears": alpha[: height // 3, :],
            "left_contour": alpha[height // 5 : 3 * height // 5, : width // 3],
            "right_contour": alpha[height // 5 : 3 * height // 5, 2 * width // 3 :],
            "nose": alpha[height // 2 : 3 * height // 4, width // 3 : 2 * width // 3],
            "chin": alpha[3 * height // 4 :, :],
        }
        for region_name, region in regions.items():
            with self.subTest(region=region_name):
                self.assertGreater(int((region > 32).sum()), 1000)

        visible_y, visible_x = np.where(alpha > 32)
        eye_distances_per_pixel = (
            option.decoration_width_to_eye_distance / width
        )
        left_edge = (float(visible_x.min()) - width * 0.5) * eye_distances_per_pixel
        right_edge = (float(visible_x.max()) - width * 0.5) * eye_distances_per_pixel
        top_edge = (float(visible_y.min()) - height * 0.5) * eye_distances_per_pixel
        bottom_edge = (float(visible_y.max()) - height * 0.5) * eye_distances_per_pixel
        # Keep the cat face outside a typical face width and chin.
        self.assertLessEqual(left_edge, -1.8)
        self.assertGreaterEqual(right_edge, 1.8)
        self.assertLessEqual(top_edge, -1.6)
        self.assertGreaterEqual(bottom_edge, 1.9)

        blue, green, red = (image[:, :, index].astype(np.int16) for index in range(3))
        cream_core = (alpha > 180) & (red > 210) & (green > 200) & (blue > 170)
        cocoa_outline = (alpha > 140) & (red < 120) & (green < 100) & (blue < 90)
        self.assertGreater(int(cream_core.sum()), 20000)
        self.assertGreater(int(cocoa_outline.sum()), 15000)

        nose_region = (slice(840, 970), slice(620, 780))
        pink_nose = (
            (alpha[nose_region] > 180)
            & (red[nose_region] > green[nose_region] + 35)
            & (red[nose_region] > blue[nose_region] + 35)
        )
        self.assertGreater(int(pink_nose.sum()), 3000)
        blush_region = (slice(850, 930), slice(340, 490))
        self.assertGreater(int(alpha[blush_region].max()), 60)
        self.assertGreater(
            float((red[blush_region] - blue[blush_region]).mean()), 40.0
        )

        for accessory in ACCESSORIES:
            if accessory.id != "cat_eye":
                self.assertIsNone(accessory.decoration_path)

    def test_photo_store_saves_png_atomically_and_avoids_collisions(self) -> None:
        directory = make_test_directory()
        try:
            store = PhotoStore(directory / "photos")
            frame = np.zeros((24, 32, 3), dtype=np.uint8)
            frame[:, :, 0] = 30
            frame[:, :, 1] = 90
            frame[:, :, 2] = 180
            timestamp = datetime(2026, 12, 15, 20, 30, 40, 123456)

            first = store.save(frame, captured_at=timestamp)
            second = store.save(frame, captured_at=timestamp)

            self.assertNotEqual(first, second)
            self.assertTrue(first.name.startswith("photo_20261215_203040_123456"))
            self.assertEqual(store.existing_count(), 2)
            decoded = read_image(second, cv2.IMREAD_COLOR)
            self.assertIsNotNone(decoded)
            assert decoded is not None
            np.testing.assert_array_equal(decoded, frame)
            self.assertEqual(
                sorted(item.name for item in store.directory.iterdir()),
                sorted((first.name, second.name)),
            )
        finally:
            remove_test_directory(directory)

    def test_photo_store_rejects_invalid_frame(self) -> None:
        directory = make_test_directory()
        try:
            store = PhotoStore(directory)
            with self.assertRaises(PhotoSaveError):
                store.save(np.zeros((10, 10), dtype=np.uint8))
            with self.assertRaises(PhotoSaveError):
                store.save(np.zeros((10, 10, 3), dtype=np.float32))
        finally:
            remove_test_directory(directory)

    def test_preview_mailbox_keeps_only_newest_frame_and_counts_skips(self) -> None:
        mailbox = PreviewMailbox()
        first = np.zeros((2, 2, 3), dtype=np.uint8)
        second = np.ones((2, 2, 3), dtype=np.uint8)
        third = np.full((2, 2, 3), 2, dtype=np.uint8)
        mailbox.publish(first, {"value": 1})
        mailbox.publish(second, {"value": 2})
        taken = mailbox.take()
        self.assertIsNotNone(taken)
        assert taken is not None
        np.testing.assert_array_equal(taken[0], second)
        self.assertEqual(taken[1]["value"], 2)
        self.assertEqual(mailbox.skipped_updates, 1)
        self.assertIsNone(mailbox.take())
        mailbox.publish(third, {"value": 3})
        self.assertEqual(mailbox.take()[1]["value"], 3)
        self.assertEqual(mailbox.skipped_updates, 1)


if __name__ == "__main__":
    unittest.main()
