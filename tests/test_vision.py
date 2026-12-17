from __future__ import annotations

import time
import unittest
from types import SimpleNamespace

import numpy as np

from studio.vision import AsyncHandTracker, select_primary_face
from studio.vision import deduplicate_face_indices


class FakeHandLandmarker:
    def __init__(self) -> None:
        self.timestamps: list[int] = []
        self.closed = False

    def detect_for_video(self, _image, timestamp_ms: int):
        self.timestamps.append(timestamp_ms)
        return SimpleNamespace(
            hand_landmarks=[[SimpleNamespace(x=0.5, y=0.25, z=-0.1)]]
        )

    def close(self) -> None:
        self.closed = True


class AsyncHandTrackerTests(unittest.TestCase):
    def test_worker_publishes_landmarks_concurrently_and_stops(self) -> None:
        fake = FakeHandLandmarker()
        tracker = AsyncHandTracker(fake, input_width=480)
        tracker.start()
        try:
            frame = np.zeros((270, 480, 3), dtype=np.uint8)
            tracker.submit(frame)
            deadline = time.perf_counter() + 2.0
            while not tracker.latest() and time.perf_counter() < deadline:
                time.sleep(0.01)

            landmarks = tracker.latest()
            self.assertEqual(len(landmarks), 1)
            self.assertEqual(landmarks[0].shape, (1, 3))
            self.assertAlmostEqual(float(landmarks[0][0, 0]), 0.5, places=5)
            self.assertTrue(fake.timestamps and fake.timestamps[0] > 0)
        finally:
            tracker.stop(timeout=1.0)

        self.assertTrue(fake.closed)


def make_face_mesh(center_x: float, width: float, center_y: float = 0.5) -> np.ndarray:
    points = np.zeros((478, 3), dtype=np.float32)
    points[:, 0] = np.linspace(center_x - width * 0.5, center_x + width * 0.5, 478)
    points[:, 1] = np.linspace(center_y - width * 0.6, center_y + width * 0.6, 478)
    return points


def make_face_transform(depth_cm: float) -> np.ndarray:
    matrix = np.eye(4, dtype=np.float32)
    matrix[2, 3] = -float(depth_cm)
    return matrix


class PrimaryFaceSelectionTests(unittest.TestCase):
    def test_nearest_face_wins_even_when_farther_face_is_centered(self) -> None:
        faces = [make_face_mesh(0.24, 0.22), make_face_mesh(0.50, 0.16)]
        transforms = [make_face_transform(42.0), make_face_transform(85.0)]
        selected = select_primary_face(faces, transforms, 960, 540)
        self.assertEqual(selected, 0)

    def test_centered_face_breaks_near_depth_tie(self) -> None:
        faces = [make_face_mesh(0.18, 0.22), make_face_mesh(0.58, 0.22)]
        transforms = [make_face_transform(50.0), make_face_transform(55.0)]
        selected = select_primary_face(faces, transforms, 960, 540)
        self.assertEqual(selected, 1)

    def test_apparent_face_size_is_depth_fallback_without_transforms(self) -> None:
        faces = [make_face_mesh(0.22, 0.18), make_face_mesh(0.78, 0.34)]
        selected = select_primary_face(faces, None, 960, 540)
        self.assertEqual(selected, 1)

    def test_invalid_face_entries_are_ignored(self) -> None:
        invalid = np.full((478, 3), np.nan, dtype=np.float32)
        faces = [invalid, make_face_mesh(0.50, 0.24)]
        transforms = [make_face_transform(30.0), make_face_transform(70.0)]
        selected = select_primary_face(faces, transforms, 960, 540)
        self.assertEqual(selected, 1)


class FaceDeduplicationTests(unittest.TestCase):
    def test_overlapping_detections_of_one_face_keep_only_the_larger_mesh(self) -> None:
        smaller = make_face_mesh(0.50, 0.20)
        larger = make_face_mesh(0.505, 0.24)

        self.assertEqual(
            deduplicate_face_indices([smaller, larger], 960, 540),
            [1],
        )

    def test_distinct_people_side_by_side_are_both_kept(self) -> None:
        left = make_face_mesh(0.25, 0.20)
        right = make_face_mesh(0.75, 0.20)

        self.assertEqual(
            deduplicate_face_indices([left, right], 960, 540),
            [0, 1],
        )

    def test_same_scale_boxes_with_low_overlap_are_not_dropped(self) -> None:
        first = make_face_mesh(0.40, 0.20)
        second = make_face_mesh(0.55, 0.20)

        self.assertEqual(
            deduplicate_face_indices([first, second], 960, 540),
            [0, 1],
        )


if __name__ == "__main__":
    unittest.main()
