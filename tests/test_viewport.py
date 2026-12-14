import unittest

from airboard.viewport import Viewport


class ViewportTests(unittest.TestCase):
    def test_fixed_logical_canvas_scales_on_resize(self):
        small = Viewport(800, 500, padding=0)
        large = Viewport(1200, 750, padding=0)
        self.assertEqual(small.logical_to_screen((0, 0)), (0.0, 0.0))
        self.assertEqual(small.logical_to_screen((1600, 1000)), (800.0, 500.0))
        self.assertAlmostEqual(large.scale / small.scale, 1.5)

    def test_round_trip_and_centering(self):
        viewport = Viewport(1000, 1000, padding=20)
        ox, oy = viewport.origin
        self.assertAlmostEqual(ox, (1000 - 1600 * viewport.scale) / 2)
        self.assertAlmostEqual(oy, (1000 - 1000 * viewport.scale) / 2)
        original = (432.5, 812.25)
        restored = viewport.screen_to_logical(viewport.logical_to_screen(original))
        self.assertAlmostEqual(restored[0], original[0], places=7)
        self.assertAlmostEqual(restored[1], original[1], places=7)

    def test_reset_view(self):
        viewport = Viewport(800, 500)
        viewport.zoom = 2.0
        viewport.pan_x = 20
        viewport.pan_y = -10
        viewport.reset_view()
        self.assertEqual((viewport.zoom, viewport.pan_x, viewport.pan_y), (1.0, 0.0, 0.0))


if __name__ == "__main__":
    unittest.main()
