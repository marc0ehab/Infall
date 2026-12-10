"""The music: its stems, the loop point, the swell's ends, what "play" and its layers leave out,
the one scale they share, and the tiers that grow with the waves."""
from __future__ import annotations

import time
import unittest

import numpy as np

from infall.audio import music
from infall.audio.synth import PEAK, SAMPLE_RATE

LIMIT_SECONDS = 12.0       # the build's budget on this machine
UNDER_PLAY = music.LOOPS[1:]        # "play" and the layers the tiers add: everything heard beside the cues
# The bands a step from one tier to the next is measured in: (from Hz, to Hz, the notes in a bar
# that its rhythm is looked for on). The heartbeat is low and on the 8 beats; the arpeggio's 16
# steps show in the two bands above.
BANDS = ((60.0, 250.0, 8), (250.0, 1000.0, 16), (1000.0, 2500.0, 16))
HEARD_DB = 2.0             # a step counts if a band's level, or the rhythm in it, rises by this much


def spectrum(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """A stem's energy at each frequency (left and right added), and the frequencies in Hz."""
    power = sum(np.abs(np.fft.rfft(x[:, c].astype(float))) ** 2 for c in range(2))
    return power, np.fft.rfftfreq(x.shape[0], 1.0 / SAMPLE_RATE)


def mixed(stems: dict[str, np.ndarray], mix: dict[str, float]) -> np.ndarray:
    """A mix as the game's deck sums it."""
    return sum(np.float32(level) * stems[name] for name, level in mix.items())


def peak(x: np.ndarray) -> float:
    return float(np.abs(x).max())


def on_the_chords(x: np.ndarray, late: int = 0) -> float:
    """The share of a loop's energy, bar by bar, that sits on the notes of that bar's chord (any
    octave; 60 Hz to 2.5 kHz). `late` reads the score that many bars late, which is what a loop
    that started that many bars early would be measured against."""
    bar = int(round(music.BAR_SECONDS * SAMPLE_RATE))
    skip = int(round(2.0 * SAMPLE_RATE))            # the bar before still rings in the room at first
    mono = x.astype(float).mean(axis=1)
    freqs = np.fft.rfftfreq(bar - skip, 1.0 / SAMPLE_RATE)
    keep = (freqs >= 60.0) & (freqs < 2500.0)
    note = 69.0 + 12.0 * np.log2(freqs[keep] / 440.0)
    near = np.abs(note - np.round(note)) < 0.3      # within a third of a semitone of a note
    klass = np.round(note).astype(int) % 12
    shares = []
    for b in range(len(music.SCORE)):
        power = np.abs(np.fft.rfft(mono[b * bar + skip:(b + 1) * bar])) ** 2
        _, organ, choir, arpeggio = music.SCORE[(b + late) % len(music.SCORE)]
        chord = {n % 12 for n in organ + choir + arpeggio}
        shares.append(power[keep][near & np.isin(klass, list(chord))].sum() / power[keep].sum())
    return float(np.mean(shares))


def bands_and_beats(x: np.ndarray) -> tuple[list[float], list[float]]:
    """For each of BANDS: a mix's level there in dB, and how much louder it is just after each of
    the band's note times than just before (the median, in dB): about 0 for held chords, well
    above for anything struck in time."""
    mono = x.astype(float).mean(axis=1)
    spec = np.fft.rfft(mono)
    freqs = np.fft.rfftfreq(mono.size, 1.0 / SAMPLE_RATE)
    window, gap = int(0.12 * SAMPLE_RATE), int(0.02 * SAMPLE_RATE)
    levels, beats = [], []
    for lo, hi, steps in BANDS:
        part = np.fft.irfft(np.where((freqs >= lo) & (freqs < hi), spec, 0.0), mono.size)
        levels.append(10.0 * np.log10(np.mean(part * part)))
        jumps = []
        for i in range(steps * len(music.SCORE)):
            at = int(round(i * music.BAR_SECONDS / steps * SAMPLE_RATE))
            before = part.take(np.arange(at - window, at), mode="wrap")
            after = part[at + gap:at + gap + window]
            jumps.append(10.0 * np.log10(np.mean(after * after) / np.mean(before * before)))
        beats.append(float(np.median(jumps)))
    return levels, beats


class TheMusic(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        t0 = time.perf_counter()
        cls.stems = music.build(0)
        cls.took = time.perf_counter() - t0

    def test_the_names_the_brief_fixed(self):
        self.assertIsInstance(music.VERSION, int)
        self.assertGreaterEqual(music.VERSION, 2, "1 was the music before the layers")
        self.assertEqual(music.LOOPS[:2], ("title", "play"))
        self.assertLessEqual(len(music.LOOPS), 5, "the game holds every loop in memory")
        self.assertEqual(music.STEMS, music.LOOPS + ("swell",), "the swell is the only one-shot")
        self.assertEqual(tuple(self.stems), music.STEMS)
        self.assertTrue(60.0 <= music.LOOP_SECONDS <= 100.0)
        with self.assertRaises(ValueError):
            music.build(0, rate=44_100)

    def test_every_stem_is_clean(self):
        for name, x in self.stems.items():
            with self.subTest(stem=name):
                self.assertEqual(x.dtype, np.float32)
                self.assertEqual((x.ndim, x.shape[1]), (2, 2), "shaped (frames, 2)")
                self.assertTrue(np.isfinite(x).all())
                self.assertLessEqual(peak(x), PEAK)
                self.assertGreater(peak(x), 0.2 * PEAK, "on the shared scale, but not left tiny")
                self.assertGreater(float(np.sqrt(np.mean(x.astype(float) ** 2))), 0.01, "not silent")
                self.assertGreater(peak(x[:, 0] - x[:, 1]), 0.1 * peak(x), "stereo, not one side copied")

    def test_the_loops_are_as_long_as_they_say(self):
        frames = int(round(music.LOOP_SECONDS * SAMPLE_RATE))
        for name in music.LOOPS:
            self.assertEqual(self.stems[name].shape[0], frames, name)

    def test_the_loop_point_has_no_jump(self):
        for name in music.LOOPS:
            with self.subTest(stem=name):
                x = self.stems[name].astype(float)
                inside = float(np.abs(np.diff(x, axis=0)).max())
                self.assertLessEqual(float(np.abs(x[0] - x[-1]).max()), inside)

    def test_the_loop_point_sounds_like_any_other_moment(self):
        # A jump in the reverb, or a part cut off at the end, would put a burst of highs across the
        # seam. Compare the highs in a short window over the seam with windows inside the loop.
        window = 2048
        for name in music.LOOPS:
            with self.subTest(stem=name):
                x = self.stems[name][:, 0].astype(float)

                def highs(piece: np.ndarray) -> float:
                    power = np.abs(np.fft.rfft(piece * np.hanning(window))) ** 2
                    return float(power[window // 4:].sum())       # above 6 kHz

                seam = highs(np.concatenate([x[-window // 2:], x[:window // 2]]))
                inside = [highs(x[i:i + window]) for i in range(0, x.size - window, 20 * window)]
                self.assertLessEqual(seam, 4.0 * max(inside))

    def test_the_swell_starts_and_ends_at_zero(self):
        x = self.stems["swell"]
        self.assertTrue(5.0 <= x.shape[0] / SAMPLE_RATE <= 9.0)
        self.assertEqual(x[0].tolist(), [0.0, 0.0])
        self.assertEqual(x[-1].tolist(), [0.0, 0.0])

    def test_the_swell_rises_blooms_and_fades(self):
        x = self.stems["swell"].astype(float)
        frame = SAMPLE_RATE // 4
        loud = np.sqrt((x[:x.shape[0] // frame * frame] ** 2).reshape(-1, frame * 2).mean(axis=1))
        top = int(np.argmax(loud))
        self.assertTrue(0.2 * loud.size < top < 0.7 * loud.size, "the bloom is inside, not at an end")
        self.assertLess(loud[0], 0.05 * loud[top])
        self.assertLess(loud[-1], 0.05 * loud[top])

    def test_play_and_its_layers_are_darker_than_title(self):
        title, freqs = spectrum(self.stems["title"])
        high = freqs >= 5000.0
        middle = (freqs >= 60.0) & (freqs < 2500.0)
        self.assertLess(title[freqs < 35.0].sum() / title.sum(), 1e-4, "title: nothing below 35 Hz")
        for name in UNDER_PLAY:
            with self.subTest(stem=name):
                power, _ = spectrum(self.stems[name])
                self.assertLess(power[high].sum(), title[high].sum())
                self.assertLess(power[high].sum() / power.sum(), 1e-3, "little above 5 kHz, where the gun and the hits live")
                self.assertGreater(power[middle].sum() / power.sum(), 0.9, "most of it between 60 Hz and 2.5 kHz")
                self.assertLess(power[freqs < 35.0].sum() / power.sum(), 1e-4, "nothing below 35 Hz")

    def test_title_and_play_are_in_step(self):
        # Both hold the same drone and the same low notes, sample for sample in step. Below 300 Hz
        # the two are nearly the same sound; a play stem that started late would not be.
        low = []
        for name in ("title", "play"):
            x = self.stems[name].astype(float).mean(axis=1)
            spec = np.fft.rfft(x)
            spec[np.fft.rfftfreq(x.size, 1.0 / SAMPLE_RATE) >= 300.0] = 0.0
            low.append(np.fft.irfft(spec, x.size))
        alike = float(np.dot(low[0], low[1]) / np.sqrt(np.dot(low[0], low[0]) * np.dot(low[1], low[1])))
        self.assertGreater(alike, 0.9)

    def test_every_loop_follows_the_score_bar_by_bar(self):
        # A layer plays each bar's chord in that bar. Measured against the score read one to seven
        # bars late, less of its energy lands on the chords: a layer out of step by a bar or more
        # would score best at one of those, not at none.
        for name in music.LOOPS:
            with self.subTest(stem=name):
                x = self.stems[name]
                here = on_the_chords(x)
                for late in range(1, len(music.SCORE)):
                    self.assertGreater(here, on_the_chords(x, late) + 0.01, f"against the score {late} bars late")

    def test_the_bar_check_catches_a_layer_a_bar_out(self):
        # The check above, checked: a layer that comes in one bar late, or four, must fail it, and
        # score best against the score read as many bars early.
        bar = int(round(music.BAR_SECONDS * SAMPLE_RATE))
        for name in UNDER_PLAY:
            for bars in (1, 4):
                with self.subTest(stem=name, bars=bars):
                    moved = np.roll(self.stems[name], bars * bar, axis=0)
                    scores = [on_the_chords(moved, late) for late in range(len(music.SCORE))]
                    self.assertEqual(int(np.argmax(scores)), len(music.SCORE) - bars)

    def test_the_stems_share_one_scale(self):
        # One gain for the whole build: the title alone, and every other mix with the swell on top
        # (at its own peak, since it can land anywhere), stay at PEAK or under, and the loudest of
        # them uses the room.
        swell = music.SWELL_LEVEL * peak(self.stems["swell"])
        tops = {"title": peak(mixed(self.stems, music.TITLE_MIX)),
                "game over": peak(mixed(self.stems, music.GAME_OVER_MIX)) + swell}
        for first, mix in music.TIERS:
            tops[f"wave {first}"] = peak(mixed(self.stems, mix)) + swell
        for name, top in tops.items():
            self.assertLessEqual(top, PEAK, name)
        self.assertGreaterEqual(max(tops.values()), 0.6 * PEAK, "nothing left quiet for no reason")
        self.assertGreaterEqual(tops["title"], 0.6 * PEAK, "the title uses the room too")

    def test_the_tiers_only_grow(self):
        firsts = [first for first, _ in music.TIERS]
        self.assertEqual(firsts[0], 1)
        self.assertIn(len(firsts), (4, 5))
        self.assertLessEqual(firsts[-1], 10, "the last tier starts by wave 10")
        self.assertGreaterEqual(sum(first <= 7 for first in firsts), len(firsts) - 1, "most of the change has come by wave 7")
        self.assertEqual(set(music.TIERS[0][1]), {"play"}, "wave 1 is the base alone")
        for (_, before), (first, mix) in zip(music.TIERS, music.TIERS[1:]):
            self.assertNotIn("title", mix)
            for name in music.LOOPS:
                self.assertGreaterEqual(mix.get(name, 0.0), before.get(name, 0.0), f"wave {first}: {name} never drops")
            self.assertNotEqual(mix, before)
        self.assertEqual(music.TITLE_MIX, {"title": 1.0})
        self.assertEqual(music.GAME_OVER_MIX.get("pulse", 0.0), 0.0, "game over is calm: no pulse")
        self.assertEqual(music.GAME_OVER_MIX.get("motion", 0.0), 0.0)

    def test_each_tier_can_be_heard_arriving(self):
        # Under gunfire a step has to be more than a number: against the tier before, some band of
        # the mix is at least HEARD_DB louder, or a rhythm has appeared in one (the mix jumps at
        # that band's note times by HEARD_DB more than it did).
        before = None
        for first, mix in music.TIERS:
            levels, beats = bands_and_beats(mixed(self.stems, mix))
            if before is not None:
                louder = max(now - was for now, was in zip(levels, before[0]))
                rhythm = max(now - was for now, was in zip(beats, before[1]))
                self.assertGreaterEqual(max(louder, rhythm), HEARD_DB,
                                        f"wave {first}: {louder:.1f} dB louder at most, rhythm {rhythm:.1f} dB stronger")
            before = (levels, beats)

    def test_the_same_seed_gives_the_same_samples(self):
        again = music.build(0)
        for name in music.STEMS:
            with self.subTest(stem=name):
                self.assertTrue(np.array_equal(self.stems[name], again[name]))

    def test_another_seed_gives_other_samples(self):
        # Only the swell is compared: it is quick to make alone, and it uses the seed the same way.
        # _swell leaves the level to the build's one scale, so the shape is what is compared.
        other = music._swell(1, music._room(music._rng(1, "room")))
        ours = music._swell(0, music._room(music._rng(0, "room")))
        self.assertEqual(other.shape, self.stems["swell"].shape)
        self.assertFalse(np.array_equal(other, ours))

    def test_the_build_is_quick_enough(self):
        self.assertLess(self.took, LIMIT_SECONDS)


if __name__ == "__main__":
    unittest.main()
