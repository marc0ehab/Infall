"""Checks the black-hole maths against textbook values.

Run from the project folder:
    .venv\\Scripts\\python.exe -m unittest discover -s tests -v
"""
import math
import pathlib
import sys
import unittest

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from infall.render import lens as physics  # noqa: E402


def shoot(b: float) -> physics.Ray:
    """A ray coming in parallel to the x axis with impact parameter b, from the edge of the bound sphere."""
    R = physics.BOUND_RADIUS
    return physics.trace_ray([-math.sqrt(R * R - b * b), b, 0.0], [1.0, 0.0, 0.0])


class LightBending(unittest.TestCase):
    def test_capture_threshold_is_3_sqrt3_over_2(self):
        # Light aimed closer than b = 3*sqrt(3)/2 r_s (about 2.598) falls in; farther out it escapes.
        lo, hi = 2.0, 3.5
        self.assertNotEqual(shoot(lo).status, "escaped")
        self.assertEqual(shoot(hi).status, "escaped")
        for _ in range(30):
            mid = 0.5 * (lo + hi)
            if shoot(mid).status == "escaped":
                hi = mid
            else:
                lo = mid
        expected = 1.5 * math.sqrt(3.0)
        print(f"\n  capture threshold b = {hi:.4f} r_s (theory {expected:.4f})")
        self.assertAlmostEqual(hi, expected, delta=0.01 * expected)

    def test_far_rays_bend_by_about_2_over_b(self):
        # Einstein's weak-field result: deflection = 2 r_s / b. Ours runs a little low because
        # bending outside the 200 r_s sphere is ignored, and a little high from the next-order
        # term (15*pi/16)/b^2, so allow 12%.
        for b in (15.0, 25.0, 35.0):
            ray = shoot(b)
            self.assertEqual(ray.status, "escaped")
            out = ray.vel / np.linalg.norm(ray.vel)
            angle = math.acos(min(max(float(out[0]), -1.0), 1.0))
            ratio = angle / (2.0 / b)
            print(f"\n  b = {b:4.0f}: bent {math.degrees(angle):.3f} deg, {ratio:.3f} x (2/b)")
            self.assertAlmostEqual(ratio, 1.0, delta=0.12)


class DiskAndColour(unittest.TestCase):
    def test_disk_temperature_peaks_at_1_at_49_36_of_inner_radius(self):
        r = np.linspace(physics.DISK_INNER * 1.0001, physics.DISK_OUTER, 200_001)
        t = physics.disk_temperature(r)
        self.assertAlmostEqual(float(t.max()), 1.0, delta=1e-4)
        self.assertAlmostEqual(float(r[t.argmax()]), physics.DISK_INNER * 49.0 / 36.0, delta=0.01)

    def test_6500_kelvin_is_near_white(self):
        self.assertGreater(min(physics.blackbody_rgb(6500.0)), 0.95)

    def test_cool_is_red_and_hot_is_blue(self):
        r, g, b = physics.blackbody_rgb(2000.0)
        self.assertTrue(r > g > b)
        r, g, b = physics.blackbody_rgb(15000.0)
        self.assertTrue(b > g > r)


if __name__ == "__main__":
    unittest.main()
