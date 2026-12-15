from __future__ import annotations

import unittest

from studio.m0_app import advance_progress


class ProgressTests(unittest.TestCase):
    def test_progress_eases_toward_target_without_overshooting(self) -> None:
        value = advance_progress(3.0, 12.0)
        self.assertGreater(value, 3.0)
        self.assertLessEqual(value, 12.0)

        for _ in range(100):
            value = advance_progress(value, 12.0)
        self.assertEqual(value, 12.0)

    def test_large_jump_reaches_target_monotonically(self) -> None:
        value = 0.0
        previous = value
        for _ in range(200):
            value = advance_progress(value, 100.0)
            self.assertGreaterEqual(value, previous)
            self.assertLessEqual(value, 100.0)
            previous = value
        self.assertEqual(value, 100.0)

    def test_finished_progress_never_moves_backward(self) -> None:
        self.assertEqual(advance_progress(100.0, 50.0), 100.0)
        self.assertEqual(advance_progress(0.0, 0.0), 0.0)


if __name__ == "__main__":
    unittest.main()
