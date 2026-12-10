"""Checks the stroke font: every character has clean glyph data, and text lays out as described.

The geometry checks here are written separately from the clean-up in the font module, so
they test its output rather than repeating its logic.

Run from the project folder:
    .venv\\Scripts\\python.exe -m unittest tests.test_font -v
"""
from __future__ import annotations

import math
import pathlib
import string
import sys
import unittest

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from infall.render import font  # noqa: E402

REQUIRED = (string.ascii_uppercase + string.digits + " " + ".,:;!?-+=/\\()[]<>'\"%#*_&@$^~|{}`" + "×")
TOL = 1e-9
JOIN_TOL = 1e-3  # how close counts as "touching" when checking joins


def _length(s):
    return math.hypot(s[2] - s[0], s[3] - s[1])


def _dist_to_segment(px, py, s):
    """Distance from a point to a segment, and how far along it the nearest point is (0..1)."""
    dx, dy = s[2] - s[0], s[3] - s[1]
    t = ((px - s[0]) * dx + (py - s[1]) * dy) / (dx * dx + dy * dy)
    t = min(1.0, max(0.0, t))
    return math.hypot(px - (s[0] + t * dx), py - (s[1] + t * dy)), t


def _collinear_overlap(a, b):
    """Length along which two segments lie on top of each other (0 if they don't)."""
    la = _length(a)
    ux, uy = (a[2] - a[0]) / la, (a[3] - a[1]) / la
    for px, py in ((b[0], b[1]), (b[2], b[3])):
        if abs(ux * (py - a[1]) - uy * (px - a[0])) > 1e-6:
            return 0.0
    proj = [ux * (px - a[0]) + uy * (py - a[1]) for px, py in ((b[0], b[1]), (b[2], b[3]))]
    lo, hi = max(0.0, min(proj)), min(la, max(proj))
    return max(0.0, hi - lo)


def _crosses_inside(a, b):
    """True if a and b cross at a point strictly inside both."""
    r = (a[2] - a[0], a[3] - a[1])
    s = (b[2] - b[0], b[3] - b[1])
    den = r[0] * s[1] - r[1] * s[0]
    if abs(den) < 1e-12:
        return False
    qp = (b[0] - a[0], b[1] - a[1])
    t = (qp[0] * s[1] - qp[1] * s[0]) / den
    u = (qp[0] * r[1] - qp[1] * r[0]) / den
    return 1e-6 < t < 1 - 1e-6 and 1e-6 < u < 1 - 1e-6


class GlyphData(unittest.TestCase):
    def test_every_required_character_has_a_glyph_and_a_width(self):
        for ch in REQUIRED:
            with self.subTest(ch=ch):
                self.assertIn(ch, font.GLYPHS)
                self.assertIn(ch, font.WIDTHS)
                if ch != " ":
                    self.assertGreater(len(font.GLYPHS[ch]), 0)

    def test_space_is_empty_and_advances_space_width(self):
        self.assertEqual(font.GLYPHS[" "], ())
        self.assertEqual(font.WIDTHS[" "], font.SPACE_WIDTH)

    def test_lowercase_draws_as_capitals(self):
        for ch in string.ascii_lowercase:
            with self.subTest(ch=ch):
                self.assertEqual(font.glyph(ch), font.glyph(ch.upper()))

    def test_unknown_character_draws_question_mark(self):
        for ch in ("é", "ß", "中", "\t", ""):
            with self.subTest(ch=ch):
                self.assertEqual(font.glyph(ch), font.GLYPHS["?"])

    def test_points_lie_in_the_box_and_touch_both_sides(self):
        for ch in REQUIRED:
            segs = font.GLYPHS[ch]
            if not segs:
                continue
            w = font.WIDTHS[ch]
            xs = [v for s in segs for v in (s[0], s[2])]
            ys = [v for s in segs for v in (s[1], s[3])]
            with self.subTest(ch=ch):
                self.assertGreaterEqual(min(xs), 0.0)
                self.assertLessEqual(max(xs), w)
                self.assertEqual(min(xs), 0.0)
                self.assertEqual(max(xs), w)
                self.assertGreaterEqual(min(ys), -0.1)
                self.assertLessEqual(max(ys), 1.25)

    def test_no_zero_length_or_duplicate_segments(self):
        for ch in REQUIRED:
            segs = font.GLYPHS[ch]
            keys = set()
            for s in segs:
                with self.subTest(ch=ch, seg=s):
                    self.assertGreater(_length(s), 1e-6)
                    key = tuple(sorted(((s[0], s[1]), (s[2], s[3]))))
                    self.assertNotIn(key, keys)
                    keys.add(key)

    def test_no_collinear_overlaps(self):
        for ch in REQUIRED:
            segs = font.GLYPHS[ch]
            for i, a in enumerate(segs):
                for b in segs[i + 1:]:
                    with self.subTest(ch=ch, a=a, b=b):
                        self.assertLess(_collinear_overlap(a, b), 1e-3)

    def test_joins_are_clean(self):
        """No segment ends in the middle of another, and none cross without a shared end point."""
        for ch in REQUIRED:
            segs = font.GLYPHS[ch]
            for i, a in enumerate(segs):
                for j, b in enumerate(segs):
                    if i == j:
                        continue
                    for px, py in ((b[0], b[1]), (b[2], b[3])):
                        dist, t = _dist_to_segment(px, py, a)
                        with self.subTest(ch=ch, a=a, b=b):
                            on_middle = dist < JOIN_TOL and JOIN_TOL / _length(a) < t < 1 - JOIN_TOL / _length(a)
                            self.assertFalse(on_middle, "end point of one segment lies inside another")
                    if i < j:
                        with self.subTest(ch=ch, a=a, b=b):
                            self.assertFalse(_crosses_inside(a, b), "segments cross without a shared end point")

    def test_digits_share_one_width(self):
        widths = {font.WIDTHS[d] for d in string.digits}
        self.assertEqual(widths, {font.DIGIT_WIDTH})

    def test_glyphs_are_simple(self):
        for ch in REQUIRED:
            with self.subTest(ch=ch):
                self.assertLessEqual(len(font.GLYPHS[ch]), 20)

    def test_similar_characters_differ(self):
        for a, b in (("0", "O"), ("1", "I"), ("I", "|"), ("5", "S"), ("2", "Z"), ("8", "B")):
            with self.subTest(pair=a + b):
                self.assertNotEqual(font.GLYPHS[a], font.GLYPHS[b])

    def test_all_round_corners_are_one_size(self):
        """No 45-degree cut is bigger than CHAMFER (a crossing stroke may split one into pieces)."""
        for ch in string.ascii_uppercase + string.digits:
            for s in font.GLYPHS[ch]:
                dx, dy = abs(s[2] - s[0]), abs(s[3] - s[1])
                if dx > 1e-9 and dy > 1e-9 and abs(dx - dy) < 1e-9:
                    with self.subTest(ch=ch, seg=s):
                        self.assertLessEqual(dx, font.CHAMFER + 1e-9)
        diagonals = {(round(abs(s[2] - s[0]), 6), round(abs(s[3] - s[1]), 6)) for s in font.GLYPHS["O"]
                     if s[0] != s[2] and s[1] != s[3]}
        self.assertEqual(diagonals, {(font.CHAMFER, font.CHAMFER)})


class Layout(unittest.TestCase):
    SIZE = 20.0

    def left(self, text="AB", **kw):
        return font.layout(text, 100.0, 50.0, self.SIZE, **kw)

    def test_dtype_and_shape(self):
        out = self.left("HELLO")
        self.assertEqual(out.dtype, np.float32)
        self.assertEqual(out.ndim, 2)
        self.assertEqual(out.shape[1], 4)
        expected = sum(len(font.glyph(ch)) for ch in "HELLO")
        self.assertEqual(out.shape[0], expected)

    def test_empty_and_blank_text(self):
        for text in ("", " ", "   ", "\n", " \n  "):
            with self.subTest(text=text):
                out = font.layout(text, 5.0, 5.0, 10.0)
                self.assertEqual(out.shape, (0, 4))
                self.assertEqual(out.dtype, np.float32)
        self.assertEqual(font.measure("", 10.0), 0.0)

    def test_left_alignment_starts_at_x_and_top_at_y(self):
        out = self.left("H")
        self.assertAlmostEqual(float(out[:, [0, 2]].min()), 100.0, places=4)
        self.assertAlmostEqual(float(out[:, [1, 3]].min()), 50.0, places=4)
        self.assertAlmostEqual(float(out[:, [1, 3]].max()), 50.0 + self.SIZE, places=4)

    def test_center_and_right_alignment(self):
        text = "WAVE"
        width = font.measure(text, self.SIZE)
        left = font.layout(text, 100.0, 0.0, self.SIZE, "left")
        center = font.layout(text, 100.0, 0.0, self.SIZE, "center")
        right = font.layout(text, 100.0, 0.0, self.SIZE, "right")
        self.assertAlmostEqual(float(center[:, [0, 2]].min()), 100.0 - width / 2, places=3)
        self.assertAlmostEqual(float(center[:, [0, 2]].max()), 100.0 + width / 2, places=3)
        self.assertAlmostEqual(float(right[:, [0, 2]].max()), 100.0, places=3)
        np.testing.assert_allclose(center, left - np.array([width / 2, 0, width / 2, 0]), atol=1e-3)
        np.testing.assert_allclose(right, left - np.array([width, 0, width, 0]), atol=1e-3)

    def test_bad_align_is_an_error(self):
        with self.assertRaises(ValueError):
            font.layout("A", 0, 0, 10, align="middle")

    def test_two_lines(self):
        one = font.layout("AB", 10.0, 20.0, self.SIZE)
        two = font.layout("AB\nAB", 10.0, 20.0, self.SIZE, line_height=2.0)
        self.assertEqual(two.shape[0], 2 * one.shape[0])
        np.testing.assert_allclose(two[:one.shape[0]], one)
        np.testing.assert_allclose(two[one.shape[0]:], one + np.array([0, 2.0 * self.SIZE, 0, 2.0 * self.SIZE]), atol=1e-4)

    def test_default_line_height(self):
        two = font.layout("I\nI", 0.0, 0.0, 10.0)
        half = two.shape[0] // 2
        np.testing.assert_allclose(two[half:, 1] - two[:half, 1], 17.0, atol=1e-4)

    def test_each_line_is_aligned_on_its_own(self):
        out = font.layout("III\nI", 0.0, 0.0, 10.0, "right")
        self.assertAlmostEqual(float(out[:, [0, 2]].max()), 0.0, places=3)
        first = font.layout("III", 0.0, 0.0, 10.0, "right")
        n_first = first.shape[0]
        # the second line's only glyph also ends at x = 0
        self.assertAlmostEqual(float(out[n_first:, [0, 2]].max()), 0.0, places=3)

    def test_empty_line_still_moves_down(self):
        out = font.layout("I\n\nI", 0.0, 0.0, 10.0, line_height=2.0)
        n = len(font.glyph("I"))
        self.assertEqual(out.shape[0], 2 * n)
        np.testing.assert_allclose(out[n:, 1] - out[:n, 1], 40.0, atol=1e-4)

    def test_tracking(self):
        tight = font.layout("II", 0.0, 0.0, 10.0, tracking=0.0)
        loose = font.layout("II", 0.0, 0.0, 10.0, tracking=0.5)
        n = len(font.glyph("I"))
        shift = float(loose[n:, 0].min() - tight[n:, 0].min())
        self.assertAlmostEqual(shift, 0.5 * 10.0, places=3)
        self.assertAlmostEqual(font.measure("II", 10.0, 0.5) - font.measure("II", 10.0, 0.0), 5.0, places=6)

    def test_advance_is_width_plus_tracking(self):
        size, tracking = 10.0, 0.3
        out = font.layout("HH", 0.0, 0.0, size, tracking=tracking)
        n = len(font.glyph("H"))
        advance = float(out[n:, 0].min() - out[:n, 0].min())
        self.assertAlmostEqual(advance, (font.WIDTHS["H"] + tracking) * size, places=3)

    def test_space_advance(self):
        size, tracking = 10.0, 0.22
        out = font.layout("I I", 0.0, 0.0, size, tracking=tracking)
        n = len(font.glyph("I"))
        advance = float(out[n:, 0].min() - out[:n, 0].min())
        expected = (font.WIDTHS["I"] + tracking) * size + (font.SPACE_WIDTH + tracking) * size
        self.assertAlmostEqual(advance, expected, places=3)

    def test_measure_is_sum_of_advances_minus_one_gap(self):
        size, tracking = 12.0, 0.25
        text = "A B"
        expected = sum(font.WIDTHS[ch] + tracking for ch in text) * size - tracking * size
        self.assertAlmostEqual(font.measure(text, size, tracking), expected, places=9)

    def test_measure_takes_the_widest_line(self):
        self.assertAlmostEqual(font.measure("I\nWWW\nI", 10.0), font.measure("WWW", 10.0), places=9)

    def test_leading_and_trailing_spaces_count_in_measure(self):
        self.assertGreater(font.measure(" A ", 10.0), font.measure("A", 10.0))

    def test_unknown_character_draws_question_mark(self):
        a = font.layout("é", 0.0, 0.0, 10.0)
        b = font.layout("?", 0.0, 0.0, 10.0)
        np.testing.assert_array_equal(a, b)
        self.assertEqual(font.measure("é", 10.0), font.measure("?", 10.0))

    def test_lowercase_lays_out_like_capitals(self):
        np.testing.assert_array_equal(font.layout("infall", 3.0, 4.0, 12.0), font.layout("INFALL", 3.0, 4.0, 12.0))

    def test_measure_equals_extent_of_layout(self):
        samples = ("A", "INFALL", "WAVE 07   SCORE 1,234,567   ×3   HULL ###",
                   "THE QUICK BROWN FOX JUMPS OVER THE LAZY DOG? 0123456789 (+-=/%)", "!", "I.I", "(0)")
        for text in samples:
            for size in (14.0, 64.0, 200.0):
                for tracking in (0.0, 0.22, 0.6):
                    with self.subTest(text=text, size=size, tracking=tracking):
                        out = font.layout(text, 0.0, 0.0, size, tracking=tracking)
                        extent = float(out[:, [0, 2]].max() - out[:, [0, 2]].min())
                        self.assertAlmostEqual(font.measure(text, size, tracking), extent, delta=1e-3)

    def test_multiline_measure_equals_extent(self):
        text = "SCORE\n12,345"
        out = font.layout(text, 0.0, 0.0, 30.0)
        extent = float(out[:, [0, 2]].max() - out[:, [0, 2]].min())
        self.assertAlmostEqual(font.measure(text, 30.0), extent, delta=1e-3)


if __name__ == "__main__":
    unittest.main()
