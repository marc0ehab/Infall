"""Mapping the cursor from the window to the image, with no window or GPU."""
from __future__ import annotations

import unittest

from infall.render.blackhole import cursor_to_image, letterbox

IMAGE = (1920, 1080)


class TheCursor(unittest.TestCase):
    def test_a_minimised_window_maps_nothing(self):
        # Windows reports 0 x 0 for a minimised window; this used to divide by zero (06-12-2026).
        self.assertIsNone(cursor_to_image(10.0, 10.0, (0, 0), (0, 0), IMAGE))
        self.assertIsNone(cursor_to_image(10.0, 10.0, (1920, 1080), (0, 0), IMAGE))
        self.assertIsNone(cursor_to_image(10.0, 10.0, (0, 0), (1920, 1080), IMAGE))
        self.assertEqual(letterbox(0, 0, *IMAGE), (0, 0, 0, 0))

    def test_a_window_the_image_size_maps_straight_through(self):
        for cx, cy in [(0.0, 0.0), (960.0, 540.0), (1919.0, 1079.0)]:
            px, py = cursor_to_image(cx, cy, IMAGE, IMAGE, IMAGE)
            self.assertAlmostEqual(px, cx)
            self.assertAlmostEqual(py, cy)

    def test_bars_at_the_sides_are_left_out(self):
        # A 2000 x 1000 window: the image is 1000 px tall, 1777 px wide, with 111 px bars at the sides.
        x, y, w, h = letterbox(2000, 1000, *IMAGE)
        self.assertEqual((x, y, w, h), (111, 0, 1777, 1000))
        px, py = cursor_to_image(111.0, 0.0, (2000, 1000), (2000, 1000), IMAGE)
        self.assertAlmostEqual(px, 0.0)
        self.assertAlmostEqual(py, 0.0)
        px, py = cursor_to_image(1000.0, 500.0, (2000, 1000), (2000, 1000), IMAGE)
        self.assertAlmostEqual(px, (1000.0 - 111.0) * 1920 / 1777)
        self.assertAlmostEqual(py, 540.0)
        px, _ = cursor_to_image(50.0, 500.0, (2000, 1000), (2000, 1000), IMAGE)
        self.assertLess(px, 0.0, "a cursor on the bar is off the image")

    def test_hidpi_windows_count_in_their_own_units(self):
        # Window units half the framebuffer's pixels: the same spot maps the same way.
        sharp = cursor_to_image(1000.0, 500.0, (2000, 1000), (2000, 1000), IMAGE)
        hidpi = cursor_to_image(500.0, 250.0, (1000, 500), (2000, 1000), IMAGE)
        self.assertAlmostEqual(sharp[0], hidpi[0])
        self.assertAlmostEqual(sharp[1], hidpi[1])


if __name__ == "__main__":
    unittest.main()
