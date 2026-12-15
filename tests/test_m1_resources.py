from __future__ import annotations

import unittest
from datetime import datetime

import cv2
import numpy as np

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
            image = cv2.imread(str(option.path), cv2.IMREAD_COLOR)
            self.assertIsNotNone(image, option.path)
            assert image is not None
            self.assertEqual(image.shape, (720, 1280, 3), option.path)
        for option in ACCESSORIES:
            image = cv2.imread(str(option.path), cv2.IMREAD_UNCHANGED)
            self.assertIsNotNone(image, option.path)
            assert image is not None
            self.assertEqual(image.shape, (320, 1024, 4), option.path)
            self.assertGreater(int(image[:, :, 3].max()), 200, option.path)
            self.assertEqual(int(image[:, :, 3].min()), 0, option.path)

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
            decoded = cv2.imread(str(second), cv2.IMREAD_COLOR)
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
