"""Take B of the sixteen cues in voices.py.

They follow takes.py: a faster attack, more top end, less 200-600 Hz mud, and (for the dry ones)
a shorter body. The big moments grow a stereo tail on purpose. Loudness is judged over take A's
length, the way takes.average does it, so that tail is not counted as the cue getting quieter.
Phase 3's events (voices.EVENT_VOICES) have tests of their own in test_event_voices.py; their notes
and rooms sit in the same tables as the sixteen's, so the tables' checks here cover them too.
"""
from __future__ import annotations

import time
import unittest

import numpy as np

from infall.audio import synth
from infall.audio.cues import SCALE
from infall.audio.synth import PEAK, SAMPLE_RATE
from infall.audio.takes import TAKES, average, measure, render
from infall.audio.voices import EVENT_VOICES, EXTRA, NOISE, NOTES, VOICES, ceiling, fft_size

SIXTEEN = (
    "swallow", "spawn", "enemy_shot", "player_hit", "player_died", "player_swallowed",
    "respawn", "extra_life", "wave_start", "wave_clear", "hole_grows", "game_over",
    "start", "pause", "resume", "select",
)
# Dry and close. A longer tail here would be the cue changing job, not take B's tighter body.
DRY = ("swallow", "spawn", "enemy_shot", "player_hit", "respawn", "pause", "resume", "select")
LOUDNESS_DB = 3.0
# The bank took about 0.8 s on the development laptop (07-12-2026; 1.05 s before the room shared
# its bands and stopped padding to a power of two). The limit catches a cue that gets much slower
# without failing because the machine is busy.
BANK_SECONDS = 1.5


def _finish_as_it_was(x: np.ndarray, peak: float = 0.9) -> np.ndarray:
    """The mono finish() from before stereo: one scale, then a fade at each end. Inlined so a
    change to that path cannot update the test to match."""
    x = np.asarray(x, dtype=float)
    x = x * (peak / max(float(np.max(np.abs(x))), 1e-12))
    e = max(2, min(int(0.003 * 48000), x.size // 4))
    ramp = 0.5 - 0.5 * np.cos(np.pi * np.arange(e) / e)
    x[:e] *= ramp
    x[-e:] *= ramp[::-1]
    return x.astype(np.float32)


def _correlation(left: np.ndarray, right: np.ndarray) -> float:
    left = np.asarray(left, dtype=float)
    right = np.asarray(right, dtype=float)
    left = left - left.mean()
    right = right - right.mean()
    return float(np.dot(left, right) / (np.linalg.norm(left) * np.linalg.norm(right)))


class TestVoices(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        t0 = time.perf_counter()
        cls.bank = synth.bank(0)
        cls.bank_s = time.perf_counter() - t0
        cls.rendered = {name: render(name, 0) for name in SIXTEEN + tuple(EVENT_VOICES)}   # EXTRA has both
        cls.numbers = {name: average(takes) for name, takes in cls.rendered.items()}

    def test_bank_builds_quickly(self):
        # The quicker of two builds: one slow build is the machine, two is the code.
        t0 = time.perf_counter()
        synth.bank(0)
        best = min(self.bank_s, time.perf_counter() - t0)
        self.assertLess(best, BANK_SECONDS, f"bank took {best:.3f} s")

    def test_b_has_every_cue_and_the_sixteen_come_from_voices(self):
        self.assertEqual(set(TAKES["B"]), set(synth.CUES))
        self.assertEqual(set(VOICES), set(SIXTEEN))
        self.assertEqual(set(NOTES), set(SIXTEEN) | set(EVENT_VOICES))
        for name in SIXTEEN:
            self.assertIs(TAKES["B"][name], VOICES[name])

    def test_every_finished_cue_is_clean(self):
        for name, variants in self.bank.cues.items():
            self.assertEqual(len(variants), synth.CUES[name].variants)
            for i, x in enumerate(variants):
                with self.subTest(cue=name, variant=i):
                    self.assertEqual(x.dtype, np.float32)
                    self.assertTrue(np.isfinite(x).all())
                    self.assertLessEqual(float(np.max(np.abs(x))), PEAK + 1e-6)
                    self.assertEqual(float(np.max(np.abs(x[:1]))), 0.0)
                    self.assertEqual(float(np.max(np.abs(x[-1:]))), 0.0)
                    self.assertTrue(0.05 <= x.shape[0] / SAMPLE_RATE <= 6.0)
                    self.assertGreater(float(np.sqrt(np.mean(x.astype(float) ** 2))), 0.01)

    def test_same_seed_same_samples_and_noise_cues_change_with_the_seed(self):
        for name, make in VOICES.items():
            with self.subTest(cue=name):
                a = make(synth._rng(0, name, 0), 0)
                b = make(synth._rng(0, name, 0), 0)
                np.testing.assert_array_equal(a, b)
                other = make(synth._rng(1, name, 0), 0)
                if name in NOISE:
                    self.assertFalse(np.array_equal(a, other))
                else:
                    np.testing.assert_array_equal(a, other)

    def test_every_note_is_on_the_music_scale(self):
        # The hum's scale (cues.SCALE), the D minor pentatonic the music's score sits on.
        for name, notes in NOTES.items():
            self.assertGreater(len(notes), 0, name)
            for note in notes:
                self.assertIn(note % 12, SCALE, f"{name} uses MIDI {note}")

    def test_crisper_than_a_and_still_as_loud(self):
        for name in SIXTEEN:
            a, b = self.numbers[name]["A"], self.numbers[name]["B"]
            with self.subTest(cue=name):
                self.assertLessEqual(b.attack, a.attack)
                self.assertTrue(b.bright > a.bright or b.centroid > a.centroid)
                self.assertLess(b.mud, a.mud)
                self.assertLessEqual(abs(b.loud - a.loud), LOUDNESS_DB)
                self.assertNotIn("C", self.rendered[name])

    def test_dry_cues_stay_mono_and_their_body_ends_sooner(self):
        for name in DRY:
            with self.subTest(cue=name):
                self.assertNotIn(name, EXTRA)
                for x in self.rendered[name]["B"]:
                    self.assertEqual(x.ndim, 1)
                self.assertLessEqual(self.numbers[name]["B"].tail, self.numbers[name]["A"].tail)

    def test_big_moments_carry_a_wide_tail_with_clean_lows(self):
        for name, extra in EXTRA.items():
            with self.subTest(cue=name):
                self.assertNotIn(name, DRY)
                for x in self.rendered[name]["B"]:
                    self.assertEqual(x.shape[1], 2)
                    n_tail = int(round(extra * SAMPLE_RATE))
                    tail = x[-n_tail:]
                    self.assertEqual(float(x[-1, 0]), 0.0)
                    self.assertEqual(float(x[-1, 1]), 0.0)
                    # The room's own fade, not only finish()'s 3 ms edge: the end of the tail
                    # is quieter than the tail before that fade.
                    fade = int(0.2 * SAMPLE_RATE)
                    self.assertLess(float(np.max(np.abs(tail[-fade:]))), float(np.max(np.abs(tail[:-fade]))))
                    self.assertLess(abs(_correlation(tail[:, 0], tail[:, 1])), 0.7)
                    diff = tail[:, 0].astype(float) - tail[:, 1].astype(float)
                    power = np.abs(np.fft.rfft(diff)) ** 2
                    freqs = np.fft.rfftfreq(diff.size, 1.0 / SAMPLE_RATE)
                    self.assertLess(float(power[freqs < 120.0].sum() / power.sum()), 0.02)
                if extra >= 2.0:
                    self.assertLessEqual(extra, 4.0)

    def test_the_rooms_leave_no_flat_tops(self):
        # A hard clip at the dry peak left runs of samples sitting on it (wave_clear had 90);
        # the ceiling's bend leaves one sample at the top.
        for name in EXTRA:
            for x in self.rendered[name]["B"]:
                with self.subTest(cue=name):
                    top = float(np.max(np.abs(x)))
                    self.assertLessEqual(int(np.sum(np.abs(x) >= top * (1.0 - 1e-6))), 2)


class TestRoomParts(unittest.TestCase):
    def test_the_ceiling_bends_without_a_corner(self):
        x = np.linspace(-3.0, 3.0, 6001)
        y = ceiling(x, 1.0)
        self.assertLessEqual(float(np.max(np.abs(y))), 1.0)
        quiet = np.abs(x) <= 0.9
        np.testing.assert_array_equal(y[quiet], x[quiet])
        slope = np.diff(y) / np.diff(x)
        self.assertTrue(np.all(slope >= 0.0))        # never folds back (far out tanh rounds to 1: flat)
        # A hard clip's slope falls from 1 to 0 in one step; this bend moves it under 0.01 a step.
        self.assertLess(float(np.max(np.abs(np.diff(slope)))), 0.01)

    def test_fft_sizes_are_quick_and_barely_padded(self):
        for n in (1, 7, 1000, 48000, 144001, 262145, 264000):
            with self.subTest(n=n):
                m = fft_size(n)
                self.assertGreaterEqual(m, n)
                k = m
                for p in (2, 3, 5):
                    while k % p == 0:
                        k //= p
                self.assertEqual(k, 1, f"{m} has a factor above 5")
        self.assertLess(fft_size(264000), 1.05 * 264000)      # the next power of two is 524288


class TestFinishAndMeasure(unittest.TestCase):
    def test_mono_finish_matches_the_old_path(self):
        pause = synth.CUES["pause"].make(np.random.default_rng(0), 0)
        samples = [
            pause,
            np.sin(2.0 * np.pi * 440.0 * np.arange(4800) / 48000.0),
            np.linspace(-0.2, 0.8, 1000),
            np.ones(20),
        ]
        for i, raw in enumerate(samples):
            with self.subTest(i=i):
                np.testing.assert_array_equal(synth.finish(raw), _finish_as_it_was(raw))

    def test_a_mono_cue_measures_like_the_same_cue_on_both_sides(self):
        x = synth.finish(synth.CUES["shot"].make(synth._rng(0, "shot", 0), 0))
        wide = np.column_stack([x, x])
        for length in (None, x.shape[0] // 2, x.shape[0] * 2):
            a, b = measure(x, length), measure(wide, length)
            with self.subTest(length=length):
                self.assertEqual(a, b)


if __name__ == "__main__":
    unittest.main()
