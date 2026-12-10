"""Checks the baked sky's cube-map layout (render/sky.py) without a GPU: the face table must
agree with the OpenGL specification's lookup rule, so every texel the bake writes is the one the
black-hole shader reads back for that direction. (tools\\sky_sheet.py checks the same on the GPU.)

Run from the project folder:
    .venv\\Scripts\\python.exe -m unittest discover -s tests -p test_sky.py -v
"""
from __future__ import annotations

import math
import pathlib
import sys
import unittest

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from infall.render import sky  # noqa: E402

# The specification's table (OpenGL 4.6, "Cube map texture selection"): for each face, the
# major axis ma and the coordinates sc, tc of a direction r; then s = (sc/|ma| + 1)/2, t likewise.
SPEC = (
    lambda r: (r[0], -r[2], -r[1]),     # +X
    lambda r: (r[0], r[2], -r[1]),      # -X
    lambda r: (r[1], r[0], r[2]),       # +Y
    lambda r: (r[1], r[0], -r[2]),      # -Y
    lambda r: (r[2], r[0], -r[1]),      # +Z
    lambda r: (r[2], -r[0], -r[1]),     # -Z
)


class FacesTest(unittest.TestCase):
    def test_axes_are_unit_and_square(self):
        for major, s_axis, t_axis in sky.FACES:
            m, s, t = (np.array(v) for v in (major, s_axis, t_axis))
            for v in (m, s, t):
                self.assertAlmostEqual(float(np.linalg.norm(v)), 1.0)
            self.assertAlmostEqual(float(m @ s), 0.0)
            self.assertAlmostEqual(float(m @ t), 0.0)
            self.assertAlmostEqual(float(s @ t), 0.0)

    def test_lookup_matches_the_specification(self):
        rng = np.random.default_rng(3)
        for r in rng.normal(size=(500, 3)):
            r /= np.linalg.norm(r)
            axis = int(np.argmax(np.abs(r)))
            face = 2 * axis + (0 if r[axis] > 0 else 1)
            ma, sc, tc = SPEC[face](r)
            got = sky.face_and_texel(r)
            self.assertEqual(got[0], face)
            self.assertAlmostEqual(got[1], 0.5 * (sc / abs(ma) + 1.0))
            self.assertAlmostEqual(got[2], 0.5 * (tc / abs(ma) + 1.0))

    def test_every_texel_direction_comes_back_to_its_texel(self):
        rng = np.random.default_rng(4)
        for face, (major, s_axis, t_axis) in enumerate(sky.FACES):
            for s, t in rng.uniform(0.01, 0.99, (100, 2)):
                d = np.array(major) + (2.0 * s - 1.0) * np.array(s_axis) + (2.0 * t - 1.0) * np.array(t_axis)
                f, s2, t2 = sky.face_and_texel(d / np.linalg.norm(d))
                with self.subTest(face=face, s=s, t=t):
                    self.assertEqual(f, face)
                    self.assertAlmostEqual(s2, s)
                    self.assertAlmostEqual(t2, t)

    def test_texel_angle(self):
        self.assertAlmostEqual(sky.texel_angle(1024), 2.0 * math.atan(1.0 / 1024.0))
        self.assertLess(sky.texel_angle(sky.SIZE), math.radians(0.12))


if __name__ == "__main__":
    unittest.main()
