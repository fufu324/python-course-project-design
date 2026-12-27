"""An interrupted write must leave only the previous, intact output."""
from __future__ import annotations

import errno
import tempfile
import unittest
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from unittest.mock import patch

import numpy as np
from PIL import Image

from studio.collage import CollageSaveError, CollageStore
from studio.frames import FramedPhotoSaveError, FramedPhotoStore
from studio.performance import write_json_atomic
from studio.photos import PhotoSaveError, PhotoStore
from studio.settings import AppSettings, SettingsStore
from tests.helpers import make_test_directory, remove_test_directory


class AtomicSaveTests(unittest.TestCase):
    def setUp(self) -> None:
        self.directory = make_test_directory()
        self.addCleanup(remove_test_directory, self.directory)
        self.timestamp = datetime(2026, 1, 1)

    @contextmanager
    def interrupted_save(self, previous: Path, error: type[Exception]) -> Iterator[None]:
        original = previous.read_bytes()
        real_tempfile = tempfile.NamedTemporaryFile

        def failing_tempfile(**kwargs):
            handle = real_tempfile(**kwargs)
            write = handle.write

            def partial_write(data: str | bytes) -> int:
                # JSON may start with just "{". Wait for a splittable chunk.
                if len(data) < 2:
                    return write(data)
                write(data[: len(data) // 2])
                handle.flush()
                raise OSError(errno.ENOSPC, "simulated disk full")

            handle.write = partial_write
            return handle

        with patch.object(tempfile, "NamedTemporaryFile", failing_tempfile):
            with self.assertRaisesRegex(error, "simulated disk full"):
                yield
        self.assertEqual(previous.read_bytes(), original)
        self.assertEqual([p.name for p in self.directory.iterdir()], [previous.name])

    def test_photo_partial_write(self) -> None:
        store = PhotoStore(self.directory)
        frame = np.zeros((8, 8, 3), dtype=np.uint8)
        previous = store.save(frame, captured_at=self.timestamp)
        with self.interrupted_save(previous, PhotoSaveError):
            store.save(255 - frame, captured_at=self.timestamp)

    def test_framed_photo_partial_write(self) -> None:
        store = FramedPhotoStore(self.directory)
        previous = store.save(Image.new("RGB", (8, 8), "red"), created_at=self.timestamp)
        with self.interrupted_save(previous, FramedPhotoSaveError):
            store.save(Image.new("RGB", (8, 8), "blue"), created_at=self.timestamp)

    def test_collage_partial_write(self) -> None:
        store = CollageStore(self.directory)
        previous = store.save(Image.new("RGB", (8, 8), "red"), created_at=self.timestamp)
        with self.interrupted_save(previous, CollageSaveError):
            store.save(Image.new("RGB", (8, 8), "blue"), created_at=self.timestamp)

    def test_settings_partial_write(self) -> None:
        path = self.directory / "settings.json"
        store = SettingsStore(path)
        store.save(AppSettings(countdown_seconds=3))
        with self.interrupted_save(path, OSError):
            store.save(AppSettings(countdown_seconds=5))

    def test_report_partial_write(self) -> None:
        path = self.directory / "m2_report.json"
        write_json_atomic(path, {"frame_count": 1})
        with self.interrupted_save(path, OSError):
            write_json_atomic(path, {"frame_count": 2})
