"""Checks the ship styles: draw() gives well-formed sprite rows, scale, opacity and thrust do
what they say, every style stays within its size limit, and ships.py and ships.glsl agree on
the part ids. No GPU: the shader is only read as text.

Run from the project folder:
    .venv\\Scripts\\python.exe -m unittest discover -s tests -p test_ships.py -v
"""
from __future__ import annotations

import math
import pathlib
import re
import sys
import unittest

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from infall.render import ships  # noqa: E402

GLSL = ROOT / "infall" / "render" / "shaders" / "ships.glsl"
ANGLES = (0.0, 0.7, math.pi / 2.0, -2.3, math.pi)
MAX_ROWS = 8
MAX_REACH = 1.7         # u from the centre, on the hull rows
MAX_BLURB = 48
ENGINE = 0              # the plain circle: engine glows only


def _engines(rows: np.ndarray) -> np.ndarray:
    return rows[rows[:, 5] == ENGINE]


def _hull(rows: np.ndarray) -> np.ndarray:
    return rows[rows[:, 5] != ENGINE]


class DrawTest(unittest.TestCase):
    def test_rows_are_float32_n_by_12_and_few(self):
        for style in ships.STYLES:
            for angle in ANGLES:
                for thrust in (0.0, 1.0, 2.5):
                    rows = ships.draw(style, 3.0, -4.0, angle, thrust=thrust)
                    with self.subTest(style=style.key, angle=angle, thrust=thrust):
                        self.assertEqual(rows.dtype, np.float32)
                        self.assertEqual(rows.ndim, 2)
                        self.assertEqual(rows.shape[1], 15)
                        self.assertGreaterEqual(rows.shape[0], 1)
                        self.assertLessEqual(rows.shape[0], MAX_ROWS)
                        self.assertTrue(np.all(np.isfinite(rows)))

    def test_shape_ids_are_engine_circles_or_ship_parts(self):
        for style in ships.STYLES:
            shapes = ships.draw(style, 0.0, 0.0, 0.3)[:, 5]
            for shape in shapes:
                with self.subTest(style=style.key, shape=shape):
                    self.assertEqual(shape, round(shape))
                    self.assertTrue(shape == ENGINE or ships.SHIP_PART <= shape <= ships.SHIP_PART + 31)
            with self.subTest(style=style.key):
                self.assertEqual(len(_engines(ships.draw(style, 0.0, 0.0, 0.3))), len(style.engines))
                self.assertGreaterEqual(len(style.engines), 1)

    def test_scale_multiplies_positions_sizes_and_halos(self):
        x, z = 5.0, -2.0
        for style in ships.STYLES:
            for angle in ANGLES:
                one = ships.draw(style, x, z, angle, thrust=1.0)
                four = ships.draw(style, x, z, angle, scale=4.0, thrust=1.0)
                with self.subTest(style=style.key, angle=angle):
                    np.testing.assert_allclose(four[:, 0] - x, (one[:, 0] - x) * 4.0, atol=1e-4)
                    np.testing.assert_allclose(four[:, 1] - z, (one[:, 1] - z) * 4.0, atol=1e-4)
                    np.testing.assert_allclose(four[:, 2:4], one[:, 2:4] * 4.0, rtol=1e-5)
                    np.testing.assert_allclose(four[:, 11], one[:, 11] * 4.0, rtol=1e-5)
                    np.testing.assert_array_equal(four[:, 4:11], one[:, 4:11])

    def test_opacity_multiplies_opacities(self):
        for style in ships.STYLES:
            full = ships.draw(style, 0.0, 0.0, 1.0)
            faint = ships.draw(style, 0.0, 0.0, 1.0, opacity=0.35)
            with self.subTest(style=style.key):
                np.testing.assert_allclose(faint[:, 9], full[:, 9] * 0.35, rtol=1e-6)
                self.assertTrue(np.any(full[:, 9] > 0.0))       # something covers what is beneath
                np.testing.assert_array_equal(np.delete(faint, 9, axis=1), np.delete(full, 9, axis=1))

    def test_thrust_brightens_the_engines(self):
        for style in ships.STYLES:
            levels = [_engines(ships.draw(style, 0.0, 0.0, 0.0, thrust=t))[:, 6:9].sum() for t in (0.0, 1.0, 2.5)]
            with self.subTest(style=style.key):
                self.assertGreater(levels[0], 0.0)              # a faint glow even at idle
                self.assertGreater(levels[1], levels[0])
                self.assertGreater(levels[2], levels[1])
                # thrust changes the engines only
                np.testing.assert_array_equal(_hull(ships.draw(style, 0.0, 0.0, 0.0, thrust=2.5)),
                                              _hull(ships.draw(style, 0.0, 0.0, 0.0)))

    def test_every_style_stays_within_its_reach(self):
        for style in ships.STYLES:
            for angle in ANGLES:
                hull = _hull(ships.draw(style, 0.0, 0.0, angle))
                reach = np.hypot(hull[:, 0], hull[:, 1]) + np.maximum(hull[:, 2], hull[:, 3])
                with self.subTest(style=style.key, angle=angle):
                    self.assertLessEqual(float(reach.max()), MAX_REACH + 1e-5)

    def test_heading_turns_the_ship(self):
        # Facing +x, the first hull part's forward is +x; turned a quarter, it faces +z.
        for style in ships.STYLES:
            east = _hull(ships.draw(style, 0.0, 0.0, 0.0))
            south = _hull(ships.draw(style, 0.0, 0.0, math.pi / 2.0))
            with self.subTest(style=style.key):
                np.testing.assert_allclose(south[:, 4] - east[:, 4], math.pi / 2.0, atol=1e-6)
                np.testing.assert_allclose(south[:, 0], -east[:, 1], atol=1e-5)
                np.testing.assert_allclose(south[:, 1], east[:, 0], atol=1e-5)

    def test_mirrored_parts_draw_both_sides(self):
        for style in ships.STYLES:
            mirrored = sum(p.mirror for p in style.parts)
            with self.subTest(style=style.key):
                self.assertEqual(len(_hull(ships.draw(style, 0.0, 0.0, 0.0))), len(style.parts) + mirrored)


class StyleTableTest(unittest.TestCase):
    def test_order_keys_and_default(self):
        self.assertEqual([s.key for s in ships.STYLES], ["kestrel", "manta", "lance", "halo", "corsair"])
        self.assertEqual(ships.STYLES, (ships.KESTREL, ships.MANTA, ships.LANCE, ships.HALO, ships.CORSAIR))
        self.assertEqual(len({s.key for s in ships.STYLES}), len(ships.STYLES))
        self.assertIs(ships.DEFAULT, ships.KESTREL)

    def test_by_key_finds_each_and_falls_back(self):
        for style in ships.STYLES:
            self.assertIs(ships.by_key(style.key), style)
        for key in ("", "KESTREL", "nope", "manta "):
            self.assertIs(ships.by_key(key), ships.DEFAULT)

    def test_names_blurbs_and_colours(self):
        for style in ships.STYLES:
            with self.subTest(style=style.key):
                self.assertTrue(style.name)
                self.assertTrue(0 < len(style.blurb) <= MAX_BLURB)
                for rgb in (style.trail, style.marker, *(p.rgb for p in style.parts)):
                    self.assertEqual(len(rgb), 3)
                    self.assertTrue(all(c >= 0.0 for c in rgb))


class ShaderAgreesTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        text = GLSL.read_text(encoding="utf-8")
        cls.ship_part = re.search(r"const\s+int\s+SHIP_PART\s*=\s*(\d+)\s*;", text)
        cls.parts = {name: int(v) for name, v in re.findall(r"const\s+int\s+PART_(\w+)\s*=\s*(\d+)\s*;", text)}

    def test_ship_part_matches(self):
        self.assertIsNotNone(self.ship_part)
        self.assertEqual(int(self.ship_part.group(1)), ships.SHIP_PART)

    def test_every_part_name_has_the_same_id_in_glsl(self):
        for name in ships.PART_NAMES:
            with self.subTest(part=name):
                self.assertIn(name, self.parts)
                self.assertEqual(self.parts[name], getattr(ships, name))
                self.assertTrue(0 <= self.parts[name] <= 31)

    def test_every_part_used_is_defined_in_glsl(self):
        known = set(self.parts.values())
        for style in ships.STYLES:
            for part in style.parts:
                with self.subTest(style=style.key, shape=part.shape):
                    self.assertIn(part.shape, known)


if __name__ == "__main__":
    unittest.main()
