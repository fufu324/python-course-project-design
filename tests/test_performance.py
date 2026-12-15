from __future__ import annotations

import json
import unittest
from datetime import datetime, timedelta, timezone

from studio.performance import PerformanceTracker, write_json_atomic
from tests.helpers import make_test_directory, remove_test_directory


class PerformanceTrackerTests(unittest.TestCase):
    def test_report_calculates_fps_coverage_and_loss_events(self) -> None:
        tracker = PerformanceTracker(target_fps=15.0, sample_window_seconds=2.0)
        timestamps = [0.0, 0.10, 0.20, 0.40]
        faces = [True, True, False, True]
        subjects = [True, False, True, True]
        for timestamp, face, subject in zip(timestamps, faces, subjects):
            tracker.record_frame(
                timestamp,
                0.03,
                face_present=face,
                subject_present=subject,
                background_mode="replace",
                glasses_enabled=True,
            )

        started = datetime(2026, 1, 1, tzinfo=timezone(timedelta(hours=8)))
        report = tracker.build_report(
            status="completed",
            started_at=started,
            ended_at=started + timedelta(seconds=4),
            model_init_seconds=1.25,
            camera_info={"width": 1280, "height": 720},
        )

        self.assertEqual(report["frame_count"], 4)
        self.assertAlmostEqual(report["average_fps"], 7.5, places=2)
        self.assertEqual(report["slow_frames"], 1)
        self.assertAlmostEqual(report["face_detection_ratio"], 0.75, places=4)
        self.assertAlmostEqual(report["subject_detection_ratio"], 0.75, places=4)
        self.assertEqual(report["face_loss_events"], 1)
        self.assertEqual(report["subject_loss_events"], 1)
        self.assertEqual(report["glasses_enabled_frames"], 4)
        self.assertAlmostEqual(report["processing_ms"]["average"], 30.0, places=2)
        self.assertEqual(report["status"], "completed")

    def test_empty_tracker_still_builds_valid_error_report(self) -> None:
        tracker = PerformanceTracker()
        started = datetime(2026, 1, 1, tzinfo=timezone.utc)
        report = tracker.build_report(
            status="error",
            started_at=started,
            ended_at=started + timedelta(seconds=1),
            error="camera unavailable",
        )
        self.assertEqual(report["status"], "error")
        self.assertEqual(report["frame_count"], 0)
        self.assertEqual(report["average_fps"], 0.0)
        self.assertEqual(report["error"], "camera unavailable")

    def test_write_json_atomic_leaves_only_target_file(self) -> None:
        temp_dir = make_test_directory()
        try:
            output = temp_dir / "report.json"
            write_json_atomic(output, {"status": "ok", "message": "中文"})
            self.assertEqual(json.loads(output.read_text(encoding="utf-8"))["message"], "中文")
            self.assertEqual([path.name for path in temp_dir.iterdir()], ["report.json"])
        finally:
            remove_test_directory(temp_dir)


if __name__ == "__main__":
    unittest.main()
