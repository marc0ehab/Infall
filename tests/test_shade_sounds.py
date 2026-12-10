"""The Shade's shield, the Shade burning away, and the campaign's win.

shield and won were silent. Their cues are placed or centred as the brief asks, and the levels
below are the ones the report gives: length and full-length RMS of the finished take B cue.
"""
from __future__ import annotations

import unittest

import numpy as np

from infall.audio import synth
from infall.audio.cues import EVENT_CUES, KILL_CUES, RULES, SILENT, Cues, cue_for
from infall.audio.mixer import Mixer
from infall.audio.synth import PEAK, SAMPLE_RATE
from infall.audio.takes import measure
from infall.audio.voices import EXTRA, NOTES
from infall.sim.kinds import BOSS_FALLS, SHADE, SHIELD_DOWN, SHIELD_UP
from infall.sim.world import EVENT_KINDS, Event, World

# (shortest s, longest s, quietest RMS dBFS, loudest RMS dBFS) of the finished cue.
LEVELS = {
    "shield_down": (0.50, 0.54, -24.0, -20.5),
    "shield_up": (0.40, 0.44, -17.0, -13.5),
    "won": (2.35, 2.45, -18.0, -14.5),
    "kill_shade": (1.85, 1.95, -20.0, -16.0),
}
BLOCK = 480


class TestShadeSounds(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.bank = synth.bank(0)

    def test_only_a_sectors_edge_is_silent_on_purpose(self):
        self.assertEqual(set(SILENT), {"sector_start", "sector_clear"})
        for kind in EVENT_KINDS:
            with self.subTest(event=kind):
                heard = kind == "kill" or kind in EVENT_CUES or kind in SILENT
                self.assertTrue(heard)
        self.assertEqual(cue_for(Event("shield", 1.0, 2.0, float(SHIELD_DOWN))), "shield_down")
        self.assertEqual(cue_for(Event("shield", 1.0, 2.0, float(SHIELD_UP))), "shield_up")
        self.assertEqual(cue_for(Event("won", 1.0, 2.0)), "won")
        self.assertIsNone(cue_for(Event("sector_clear", 0.0, 0.0, 4)))
        self.assertEqual(KILL_CUES[SHADE], "kill_shade")
        self.assertNotEqual(cue_for(Event("won", 0.0, 0.0)), "game_over")

    def test_lengths_are_finite_and_within_the_reported_levels(self):
        for name, (lo, hi, quiet, loud) in LEVELS.items():
            for i, samples in enumerate(self.bank.cues[name]):
                with self.subTest(cue=name, variant=i):
                    self.assertEqual(samples.dtype, np.float32)
                    self.assertTrue(np.isfinite(samples).all())
                    self.assertLessEqual(float(np.max(np.abs(samples))), PEAK + 1e-6)
                    self.assertEqual(float(np.max(np.abs(samples[:1]))), 0.0)
                    self.assertEqual(float(np.max(np.abs(samples[-1:]))), 0.0)
                    seconds = samples.shape[0] / SAMPLE_RATE
                    self.assertTrue(lo <= seconds <= hi, f"{seconds:.3f} s")
                    rms = 20.0 * np.log10(float(np.sqrt(np.mean(samples.astype(float) ** 2))))
                    self.assertTrue(quiet <= rms <= loud, f"{rms:.2f} dBFS")

    def test_the_burn_is_bright_the_close_is_low_and_the_death_is_not_a_blast(self):
        burn = measure(self.bank.cues["shield_down"][0])
        close = measure(self.bank.cues["shield_up"][0])
        death = measure(self.bank.cues["kill_shade"][0])
        brute = measure(self.bank.cues["kill_big"][0])
        sting = measure(self.bank.cues["game_over"][0])
        win = measure(self.bank.cues["won"][0])
        self.assertGreater(burn.bright, 0.5)
        self.assertGreater(burn.centroid, 4000.0)
        self.assertLess(close.centroid, 250.0)
        self.assertLess(close.bright, 0.01)
        self.assertGreater(death.centroid, brute.centroid * 2.0)
        self.assertGreater(death.bright, brute.bright)
        self.assertLess(death.body, brute.body - 10.0)
        self.assertGreater(win.centroid, sting.centroid)
        self.assertLess(win.attack, 0.7)          # it speaks during the clear, not after the sting's delay
        self.assertEqual(list(NOTES["won"]), sorted(NOTES["won"]))             # the line rises
        self.assertEqual(list(NOTES["game_over"]), sorted(NOTES["game_over"], reverse=True))
        self.assertLessEqual(EXTRA["won"], 1.2)

    def test_the_close_is_quieter_than_the_burn_and_the_win_sits_under_the_clear(self):
        self.assertLess(RULES["shield_up"].gain, RULES["shield_down"].gain)
        self.assertLess(RULES["won"].gain, RULES["wave_clear"].gain)
        self.assertLess(RULES["kill_shade"].gain, RULES["kill_big"].gain)
        self.assertTrue(RULES["won"].centred)
        self.assertFalse(RULES["shield_down"].centred)
        self.assertFalse(RULES["shield_up"].centred)
        self.assertFalse(RULES["kill_shade"].centred)

    def test_the_cues_fire_on_their_events(self):
        mixer = Mixer(self.bank)
        cues = Cues(mixer, seed=0)
        world = World(seed=1)
        hear = dict(listener=(0.0, 0.0), right=(1.0, 0.0))
        cues.feed([Event("shield", 30.0, 0.0, float(SHIELD_DOWN))], world, 1.0, **hear)
        mixer.mix(BLOCK)
        self.assertEqual(mixer.started["shield_down"], 1)
        caught = next(v for v in mixer.voices if v.name == "shield_down")
        self.assertGreater(caught.right, caught.left)
        cues.feed([Event("shield", -30.0, 0.0, float(SHIELD_UP))], world, 8.0, **hear)
        mixer.mix(BLOCK)
        self.assertEqual(mixer.started["shield_up"], 1)
        shut = next(v for v in mixer.voices if v.name == "shield_up")
        self.assertGreater(shut.left, shut.right)
        cues.feed([Event("wave_clear", 0.0, 0.0, 20), Event("sector_clear", 0.0, 0.0, 4),
                   Event("won", 3.0, 4.0)], world, 20.0, **hear)
        mixer.mix(BLOCK)
        self.assertEqual(mixer.started["won"], 1)
        self.assertEqual(mixer.started["wave_clear"], 1)
        self.assertEqual(mixer.started["game_over"], 0)
        victory = next(v for v in mixer.voices if v.name == "won")
        self.assertAlmostEqual(victory.left, victory.right)
        cues.feed([Event("boss", 12.0, 0.0, float(BOSS_FALLS)), Event("kill", 12.0, 0.0, float(SHADE))],
                  world, 30.0, **hear)
        mixer.mix(BLOCK)
        self.assertEqual(mixer.started["boss_falls"], 1)
        self.assertEqual(mixer.started["kill_shade"], 1)
        gone = next(v for v in mixer.voices if v.name == "kill_shade")
        self.assertGreater(gone.right, gone.left)


if __name__ == "__main__":
    unittest.main()
