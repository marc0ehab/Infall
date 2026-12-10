"""The crisper takes (infall/audio/takes.py): they work like synth.py's cues, and the numbers that
judge "crisp" move the way the brief asks, at the game's sound seed (0)."""
from __future__ import annotations

import unittest

import numpy as np

from infall.audio import synth
from infall.audio.takes import TAKES, average, render

CUES = ("shot", "hit", "kill_small", "kill_medium", "kill_big")
KILLS = ("kill_small", "kill_medium", "kill_big")
LOUDNESS_DB = 3.0          # how far a take's RMS may move from A's
BODY_DB = 3.0              # how far an explosion's 100-250 Hz may fall below A's


class TestMakers(unittest.TestCase):
    def test_every_take_has_every_cue(self):
        # C is only the five. B adds the sixteen cues from voices.py.
        self.assertEqual(set(TAKES), {"B", "C"})
        self.assertEqual(set(TAKES["C"]), set(CUES))
        self.assertTrue(set(CUES) <= set(TAKES["B"]))

    def test_finite_mono_for_every_variant(self):
        for take, makers in TAKES.items():
            for name in CUES:
                make = makers[name]
                for v in range(synth.CUES[name].variants):
                    with self.subTest(take=take, cue=name, variant=v):
                        x = make(np.random.default_rng([7, v]), v)
                        self.assertEqual(x.ndim, 1)
                        self.assertIn(x.dtype, (np.float32, np.float64))
                        self.assertTrue(np.all(np.isfinite(x)))
                        self.assertGreater(float(np.max(np.abs(x))), 0.0)
                        y = synth.finish(x)
                        self.assertEqual(float(y[0]), 0.0)          # starts and ends at exactly zero
                        self.assertEqual(float(y[-1]), 0.0)

    def test_same_seed_same_samples(self):
        for take, makers in TAKES.items():
            for name, make in makers.items():
                with self.subTest(take=take, cue=name):
                    a = make(np.random.default_rng([3, 1]), 0)
                    b = make(np.random.default_rng([3, 1]), 0)
                    np.testing.assert_array_equal(a, b)


class TestNumbers(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rendered = {name: render(name, 0) for name in CUES}
        cls.numbers = {name: average(takes) for name, takes in cls.rendered.items()}

    def each(self):
        for name in CUES:
            n = self.numbers[name]
            yield name, n["A"], n["B"], n["C"]

    def test_attack_is_at_least_as_fast_and_c_under_3_ms(self):
        for name, a, b, c in self.each():
            with self.subTest(cue=name):
                self.assertLessEqual(b.attack, a.attack)
                self.assertLessEqual(c.attack, a.attack)
                self.assertLess(c.attack, 0.003)

    def test_brighter_b_than_a_and_c_than_b(self):
        for name, a, b, c in self.each():
            with self.subTest(cue=name):
                self.assertGreater(b.centroid, a.centroid)
                self.assertGreater(c.centroid, b.centroid)
                self.assertGreater(b.bright, a.bright)
                self.assertGreater(c.bright, b.bright)

    def test_no_more_mud(self):
        for name, a, b, c in self.each():
            with self.subTest(cue=name):
                self.assertLessEqual(b.mud, a.mud)
                self.assertLessEqual(c.mud, a.mud)

    def test_tails_no_longer(self):
        for name, a, b, c in self.each():
            with self.subTest(cue=name):
                self.assertLessEqual(b.tail, a.tail)
                self.assertLessEqual(c.tail, a.tail)

    def test_loudness_holds(self):
        for name, a, b, c in self.each():
            with self.subTest(cue=name):
                self.assertLessEqual(abs(b.loud - a.loud), LOUDNESS_DB)
                self.assertLessEqual(abs(c.loud - a.loud), LOUDNESS_DB)

    def test_explosions_keep_their_thump(self):
        for name in KILLS:
            n = self.numbers[name]
            with self.subTest(cue=name):
                self.assertGreaterEqual(n["B"].body, n["A"].body - BODY_DB)
                self.assertGreaterEqual(n["C"].body, n["A"].body - BODY_DB)

    def test_takes_differ(self):
        for name in CUES:
            takes = self.rendered[name]
            for p, q in (("A", "B"), ("A", "C"), ("B", "C")):
                with self.subTest(cue=name, pair=p + q):
                    for x, y in zip(takes[p], takes[q]):
                        self.assertFalse(x.size == y.size and np.array_equal(x, y))
                    # not just different noise: the sound itself has moved
                    cp, cq = self.numbers[name][p].centroid, self.numbers[name][q].centroid
                    self.assertGreater(abs(cp - cq) / cp, 0.05)


if __name__ == "__main__":
    unittest.main()
