import unittest

from airboard.smoothing import OneEuroFilter2D


class OneEuroFilterTests(unittest.TestCase):
    def test_stationary_jitter_is_strongly_attenuated(self):
        pointer_filter = OneEuroFilter2D()
        raw_x = [500.0 + (4.0 if index % 2 else -4.0) for index in range(60)]
        filtered_x = [
            pointer_filter.filter((x, 500.0), index / 30.0)[0]
            for index, x in enumerate(raw_x)
        ]
        steady = filtered_x[10:]
        self.assertLess(max(steady) - min(steady), 2.0)
        self.assertLess(max(steady) - min(steady), max(raw_x) - min(raw_x))

    def test_fast_ramp_stays_close_to_the_pointer(self):
        pointer_filter = OneEuroFilter2D()
        filtered = (0.0, 0.0)
        for index in range(30):
            filtered = pointer_filter.filter((100.0 + 10.0 * index, 200.0), index / 30.0)
        self.assertGreater(filtered[0], 370.0)
        self.assertLess(filtered[0], 390.0)


if __name__ == "__main__":
    unittest.main()
