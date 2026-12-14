import math
import unittest

from airboard.wheel import RadialWheel


class RadialWheelTests(unittest.TestCase):
    def setUp(self):
        self.wheel = RadialWheel(6)
        self.wheel.open((1.0, 1.0), 0.1, 10.0)

    def test_default_layout_directions(self):
        root3 = math.sqrt(3) / 2
        cases = (
            ((0, -1), 0),          # top: ink
            ((root3, -0.5), 1),    # upper right: teal
            ((root3, 0.5), 2),     # lower right: orange
            ((0, 1), 3),           # bottom: custom colour
            ((-root3, 0.5), 4),    # lower left: indigo
            ((-root3, -0.5), 5),   # upper left: eraser
        )
        for direction, expected in cases:
            with self.subTest(direction=direction):
                self.assertEqual(self.wheel.sector_for_vector(*direction), expected)

    def test_dead_zone_and_highlight_before_confirmation(self):
        self.assertFalse(self.wheel.update((1.005, 1.0), 10.1).changed)
        self.assertIsNone(self.wheel.target_index)
        result = self.wheel.update((1.08, 0.95), 10.2)
        self.assertTrue(result.changed)
        self.assertEqual(result.target_index, 1)
        self.assertFalse(result.confirmed)

    def test_outer_boundary_confirms_once_and_reports_target(self):
        self.wheel.update((1.08, 0.95), 10.2)
        result = self.wheel.update((1.15, 0.91), 10.3)
        self.assertTrue(result.confirmed)
        self.assertEqual(result.confirmed_index, 1)

    def test_return_to_center_clears_highlight(self):
        self.wheel.update((1.08, 0.95), 10.2)
        result = self.wheel.update((1.005, 1.0), 10.3)
        self.assertTrue(result.changed)
        self.assertIsNone(result.target_index)
        self.assertFalse(result.confirmed)

    def test_timeout(self):
        self.assertFalse(self.wheel.is_timed_out(19.99))
        self.assertTrue(self.wheel.is_timed_out(20.0))
        self.assertFalse(self.wheel.update((1.2, 0.8), 20.0).confirmed)

    def test_close_clears_state(self):
        self.wheel.update((1.08, 1.0), 10.2)
        self.wheel.close()
        self.assertFalse(self.wheel.active)
        self.assertIsNone(self.wheel.target_index)
        self.assertIsNone(self.wheel.anchor)


if __name__ == "__main__":
    unittest.main()
