"""The seams of step 3: stereo cues, the music's deck in the mixer, the mixes music.py hands the
game, take B in the bank, and a music build that never loads OpenGL."""
from __future__ import annotations

import pathlib
import subprocess
import sys
import unittest

import numpy as np

from infall.audio import music, synth, takes
from infall.audio.mixer import CENTRE, STOP_FADE, Deck, Mixer, pan_gains
from infall.audio.synth import SAMPLE_RATE, Bank

ROOT = pathlib.Path(__file__).resolve().parents[1]
BLOCK = 480


def tiny_bank(**cues) -> Bank:
    return Bank(cues={name: [x] for name, x in cues.items()}, beds={})


def ramp_loop(n: int, scale: float = 1.0) -> np.ndarray:
    x = (np.arange(n, dtype=np.float32) / n) * scale
    return np.stack([x, -x], axis=1)


class StereoCues(unittest.TestCase):
    def test_a_stereo_cue_keeps_its_sides_with_the_pan_gains(self):
        left = np.full(BLOCK, 0.5, dtype=np.float32)
        right = np.full(BLOCK, 0.25, dtype=np.float32)
        m = Mixer(tiny_bank(wide=np.stack([left, right], axis=1)))
        m.play("wide", pan=0.3)
        out = m.mix(BLOCK)
        gl, gr = pan_gains(0.3)
        np.testing.assert_allclose(out[:, 0], 0.5 * gl, rtol=1e-6)
        np.testing.assert_allclose(out[:, 1], 0.25 * gr, rtol=1e-6)

    def test_a_cut_stereo_cue_fades_on_both_sides(self):
        x = np.full((SAMPLE_RATE, 2), 0.5, dtype=np.float32)
        m = Mixer(tiny_bank(wide=x))
        m.play("wide")
        m.mix(BLOCK)
        m.stop()
        out = m.mix(int(STOP_FADE * SAMPLE_RATE) + BLOCK)
        self.assertTrue(np.all(np.abs(out[-1]) < 1e-6))
        self.assertGreater(abs(float(out[0, 0])), 0.0)
        self.assertLess(float(np.abs(np.diff(out, axis=0)).max()), 0.01, "a slope, not a step")
        self.assertEqual(m.voices, [])


class TheDeck(unittest.TestCase):
    def test_nothing_plays_until_it_is_loaded_and_wanted(self):
        d = Deck()
        self.assertIsNone(d.render(BLOCK))
        d.load({"a": ramp_loop(4 * BLOCK)})
        self.assertIsNone(d.render(BLOCK))        # loaded, but nothing wanted yet
        self.assertEqual(d.pos, BLOCK)            # the music moves on even while silent

    def test_a_level_slides_at_the_fade_rate(self):
        d = Deck()
        d.load({"a": np.ones((SAMPLE_RATE, 2), dtype=np.float32)})
        d.want({"a": 1.0}, fade=0.1)              # 0 to 1 in 0.1 s: a 10 ms block moves it by 0.1
        out = d.render(BLOCK)
        self.assertAlmostEqual(d.level["a"], 0.1, places=6)
        self.assertAlmostEqual(float(out[0, 0]), 0.0, places=6)
        self.assertLess(float(out[-1, 0]), 0.1)
        for _ in range(20):
            out = d.render(BLOCK)
        self.assertEqual(d.level["a"], 1.0)
        np.testing.assert_allclose(out, 1.0)

    def test_every_loop_is_read_at_one_position(self):
        n = 3 * BLOCK
        d = Deck()
        d.load({"a": ramp_loop(n), "b": ramp_loop(n, 2.0)})
        d.want({"a": 1.0, "b": 1.0}, fade=1e-6)  # straight to full
        d.render(BLOCK)
        out = d.render(BLOCK)
        expected = 3.0 * (np.arange(BLOCK, 2 * BLOCK) / n)
        np.testing.assert_allclose(out[:, 0], expected, rtol=1e-5, atol=1e-6)
        np.testing.assert_allclose(out[:, 1], -expected, rtol=1e-5, atol=1e-6)

    def test_the_loop_runs_on_round_its_end(self):
        n = 1000
        d = Deck()
        d.load({"a": ramp_loop(n)})
        d.want({"a": 1.0}, fade=1e-6)
        d.render(BLOCK)                                                 # the level rises across this block
        out = np.concatenate([d.render(BLOCK) for _ in range(3)])     # frames 480 to 1920: round the end twice
        np.testing.assert_allclose(out[:, 0], (np.arange(BLOCK, 4 * BLOCK) % n) / n, rtol=1e-5, atol=1e-6)

    def test_int16_loops_play_at_their_scale(self):
        d = Deck()
        d.load({"a": np.full((SAMPLE_RATE, 2), 16384, dtype=np.int16)})
        d.want({"a": 1.0}, fade=1e-6)
        d.render(BLOCK)
        np.testing.assert_allclose(d.render(BLOCK), 16384 / 32767, rtol=1e-6)

    def test_an_int16_swell_plays_at_its_scale(self):
        # The stored music is int16, the swell too; a voice must not play its raw numbers.
        m = Mixer(tiny_bank())
        m.deck.load({"a": np.zeros((8 * BLOCK, 2), np.int16)}, {"swell": np.full((4 * BLOCK, 2), 16384, np.int16)})
        m.play("swell", gain=0.5)
        np.testing.assert_allclose(m.mix(BLOCK), 0.5 * 16384 / 32767, rtol=1e-6)

    def test_loops_must_be_stereo_and_one_length(self):
        with self.assertRaises(ValueError):
            Deck().load({"a": np.zeros((100, 2), np.float32), "b": np.zeros((99, 2), np.float32)})
        with self.assertRaises(ValueError):
            Deck().load({"a": np.zeros(100, np.float32)})

    def test_the_swell_plays_once_loaded_at_the_loops_scale_and_stop_leaves_it(self):
        m = Mixer(tiny_bank(click=np.ones(BLOCK, dtype=np.float32)))
        m.play("swell", gain=0.5)
        self.assertEqual(float(np.abs(m.mix(BLOCK)).max()), 0.0)      # no music yet: nothing to play
        swell = np.full((4 * BLOCK, 2), 0.4, dtype=np.float32)
        m.deck.load({"a": np.zeros((8 * BLOCK, 2), np.float32)}, {"swell": swell})
        m.play("swell", gain=0.5)
        out = m.mix(BLOCK)
        np.testing.assert_allclose(out, 0.2, rtol=1e-6)                # not panned: both sides whole
        m.stop()
        np.testing.assert_allclose(m.mix(BLOCK), 0.2, rtol=1e-6)       # stop() cuts cues, not the music


class TheBuses(unittest.TestCase):
    """The music level moves the deck's loops and its one-shots (the swell), and only those; the
    effects level moves the cues and the beds (the hum, the engine). Every part is a constant, so
    what each adds is plain."""
    TICK, HUM, LOOP, SWELL = 0.1, 0.2, 0.05, 0.08

    def mixer(self) -> Mixer:
        sounds = Bank(cues={"tick": [np.full(SAMPLE_RATE, self.TICK, np.float32)]},
                      beds={"hum": np.full(SAMPLE_RATE, self.HUM, np.float32)})
        m = Mixer(sounds)
        m.deck.load({"a": np.full((SAMPLE_RATE, 2), self.LOOP, np.float32)},
                    {"swell": np.full((SAMPLE_RATE, 2), self.SWELL, np.float32)})
        m.deck.want({"a": 1.0}, fade=1e-6)
        m.bed("hum", 1.0)
        m.play("tick")
        m.play("swell")
        m.mix(BLOCK)                              # everything slides into place over the first block
        return m

    def heard(self, music: float = 1.0, effects: float = 1.0, tick: bool = True) -> float:
        """Each side's sample: the hum and the tick in the middle, the loop and the swell whole."""
        return effects * CENTRE * (self.HUM + (self.TICK if tick else 0.0)) + music * (self.LOOP + self.SWELL)

    def test_at_full_both_play_as_they_were(self):
        np.testing.assert_allclose(self.mixer().mix(BLOCK), self.heard(), rtol=1e-6)

    def test_the_music_level_moves_only_the_music(self):
        m = self.mixer()
        m.set_level("music", 0.25)
        sliding = m.mix(BLOCK)
        np.testing.assert_allclose(sliding[0], self.heard(), rtol=1e-6, err_msg="it slides from where it was")
        self.assertLess(float(sliding[-1, 0]), self.heard())
        np.testing.assert_allclose(m.mix(BLOCK), self.heard(music=0.25), rtol=1e-6)

    def test_the_effects_level_moves_only_the_cues_and_the_beds(self):
        m = self.mixer()
        m.set_level("effects", 0.0)
        m.mix(BLOCK)
        np.testing.assert_allclose(m.mix(BLOCK), self.heard(effects=0.0), rtol=1e-6)

    def test_the_master_silences_both(self):
        m = self.mixer()
        m.set_master(0.0)
        m.mix(BLOCK)
        self.assertFalse(m.mix(BLOCK).any())

    def test_a_level_moves_through_blocks_with_nothing_on_its_bus(self):
        m = Mixer(tiny_bank())
        m.set_level("music", 0.5)
        m.mix(BLOCK)
        self.assertEqual(m.levels["music"].gain, 0.5, "no music yet, but the level is where it was set")

    def test_stop_ends_the_cues_and_leaves_the_swell_on_the_music(self):
        m = self.mixer()
        m.stop()
        m.mix(int(STOP_FADE * SAMPLE_RATE) + BLOCK)
        m.set_level("music", 0.5)
        m.mix(BLOCK)
        np.testing.assert_allclose(m.mix(BLOCK), self.heard(music=0.5, tick=False), rtol=1e-6)

    def test_an_unknown_level_is_refused(self):
        with self.assertRaises(KeyError):
            Mixer(tiny_bank()).set_level("drums", 0.5)


class TheMixes(unittest.TestCase):
    def test_every_mix_names_loops_the_build_makes(self):
        mixes = [music.TITLE_MIX, music.GAME_OVER_MIX] + [mix for _, mix in music.TIERS]
        for mix in mixes:
            for stem, level in mix.items():
                self.assertIn(stem, music.LOOPS)
                self.assertGreaterEqual(level, 0.0)

    def test_the_tiers_start_at_wave_1_and_go_up(self):
        firsts = [first for first, _ in music.TIERS]
        self.assertEqual(firsts[0], 1)
        self.assertEqual(firsts, sorted(set(firsts)))

    def test_a_wave_gets_the_last_tier_that_has_started(self):
        for first, mix in music.TIERS:
            self.assertIs(music.tier(first), mix)
        self.assertIs(music.tier(0), music.TIERS[0][1])
        self.assertIs(music.tier(10_000), music.TIERS[-1][1])


class TakeB(unittest.TestCase):
    def test_the_bank_plays_take_b_of_the_remade_cues(self):
        self.assertEqual(synth.TAKE, "B")
        b = synth.bank(0)
        a = synth.bank(0, take="A")
        for name, make in takes.TAKES["B"].items():
            with self.subTest(cue=name):
                for v in range(synth.CUES[name].variants):
                    expected = synth.finish(make(synth._rng(0, name, v), v))
                    np.testing.assert_array_equal(b.cues[name][v], expected)
                self.assertFalse(np.array_equal(a.cues[name][0], b.cues[name][0]))
        for name in synth.CUES:
            if name not in takes.TAKES["B"]:
                np.testing.assert_array_equal(a.cues[name][0], b.cues[name][0])


class NoOpenGL(unittest.TestCase):
    def test_the_music_and_the_mixer_load_without_opengl(self):
        # store.py is what `python -m infall.audio.store` runs to build the music
        code = ("import sys; import infall.audio.music, infall.audio.mixer, infall.audio.synth, infall.audio.store; "
                "print(any(m == 'OpenGL' or m.startswith('OpenGL.') for m in sys.modules))")
        out = subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True, timeout=60)
        self.assertEqual(out.returncode, 0, out.stderr)
        self.assertEqual(out.stdout.strip(), "False")


if __name__ == "__main__":
    unittest.main()
