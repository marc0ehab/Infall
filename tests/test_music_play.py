"""The music in the game: kept on disk (store.py), brought in without stalling the game
(MusicLoader), and played by the cue layer: the mix for each state and wave, one swell per wave
boundary, and the hole's hum in tune with it."""
from __future__ import annotations

import math
import pathlib
import tempfile
import unittest
from unittest import mock

import numpy as np

from infall.audio import music, store
from infall.audio.cues import (HUM_GLIDE, HUM_NOTE, MUSIC_PLAY, MUSIC_TITLE, PAUSE_FADE, RULES, SCALE, SWELL_GAP,
                               Cues, hum_rate)
from infall.audio.mixer import Deck, Mixer
from infall.audio.synth import SAMPLE_RATE, Bank
from infall.screens import GAME_OVER, PAUSED, PLAYING, TITLE
from infall.sim import waves
from infall.sim.world import Event, World

BLOCK = 480


def fake_stems(frames: int = 4800, shot: int = 2400) -> dict[str, np.ndarray]:
    """Stems shaped like music.build()'s, small and quick."""
    rng = np.random.default_rng(0)
    return {name: (0.5 * rng.uniform(-1.0, 1.0, (frames if name in music.LOOPS else shot, 2))).astype(np.float32)
            for name in music.STEMS}


def tiny_bank() -> Bank:
    """Every cue a short click; the hum a sine, so its speed can be followed."""
    t = np.arange(SAMPLE_RATE) / SAMPLE_RATE
    hum = (0.5 * np.sin(2.0 * np.pi * 55.0 * t)).astype(np.float32)
    return Bank(cues={name: [np.full(BLOCK, 0.1, np.float32)] for name in RULES},
                beds={"drone": hum, "engine": np.zeros(SAMPLE_RATE, np.float32)})


class TheStore(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.folder = pathlib.Path(self.dir.name)

    def tearDown(self):
        self.dir.cleanup()

    def test_a_build_comes_back_as_int16_split_into_loops_and_shots(self):
        stems = fake_stems()
        store.save(stems, 3, self.folder)
        self.assertTrue(store.stored(3, self.folder))
        loops, shots = store.load(3, self.folder)
        self.assertEqual(set(loops), set(music.LOOPS))
        self.assertEqual(set(loops) | set(shots), set(music.STEMS))
        for name, x in {**loops, **shots}.items():
            self.assertEqual(x.dtype, np.int16)
            np.testing.assert_array_equal(x, store.to_int16(stems[name]))
            self.assertLessEqual(float(np.abs(x / store.FULL - stems[name]).max()), 0.5 / store.FULL + 1e-7)

    def test_only_a_build_of_this_seed_and_code_is_read(self):
        store.save(fake_stems(), 3, self.folder)
        self.assertIsNone(store.load(4, self.folder), "another seed has its own file")
        with mock.patch.object(music, "VERSION", music.VERSION + 1):
            self.assertFalse(store.stored(3, self.folder), "a new version of the music builds again")
            self.assertIsNone(store.load(3, self.folder))
        self.assertNotEqual(store.key(3), store.key(4))

    def test_the_key_follows_the_code(self):
        before = store.key(0)
        real = pathlib.Path.read_bytes

        def edited(self):
            data = real(self)
            return data + b"\n# an edit" if self.name == "synth.py" else data
        with mock.patch.object(pathlib.Path, "read_bytes", edited):
            self.assertNotEqual(store.key(0), before, "an edit to synth.py builds the music again")

    def test_a_broken_file_is_not_read(self):
        store.path(5, self.folder).write_bytes(b"not a zip at all")
        self.assertFalse(store.stored(5, self.folder))
        self.assertIsNone(store.load(5, self.folder))

    def test_a_build_that_dies_while_writing_leaves_the_last_good_file(self):
        good = fake_stems()
        store.save(good, 2, self.folder)

        def dies(f, **arrays):
            f.write(b"PK half a file")
            raise MemoryError("stopped while writing")
        with mock.patch.object(store.np, "savez", dies), self.assertRaises(MemoryError):
            store.save(fake_stems(frames=9600), 2, self.folder)
        loops, _ = store.load(2, self.folder)
        np.testing.assert_array_equal(loops[music.LOOPS[0]], store.to_int16(good[music.LOOPS[0]]))


class TheLoader(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.folder = pathlib.Path(self.dir.name)

    def tearDown(self):
        self.dir.cleanup()

    def test_a_stored_build_loads_on_a_thread_of_its_own(self):
        store.save(fake_stems(), 1, self.folder)
        deck = Deck()
        loader = store.MusicLoader(deck, 1, self.folder)
        self.assertEqual(loader.start(), "loading")
        self.assertIsNone(loader.process, "nothing to build")
        self.assertEqual(loader.wait(10.0), "ready")
        self.assertTrue(deck.loaded)
        deck.take()
        self.assertEqual(set(deck.loops), set(music.LOOPS))
        self.assertIn("swell", deck.shots)

    def test_with_nothing_stored_it_builds_in_another_process_then_loads(self):
        # The real build, by the command the game uses: a few seconds.
        deck = Deck()
        loader = store.MusicLoader(deck, 0, self.folder)
        self.assertEqual(loader.start(), "building")
        self.assertIsNotNone(loader.process)
        self.assertEqual(loader.wait(180.0), "ready", "the build or its load failed")
        self.assertTrue(store.stored(0, self.folder))
        deck.take()
        lengths = {x.shape for x in deck.loops.values()}
        self.assertEqual(lengths, {(int(round(music.LOOP_SECONDS * SAMPLE_RATE)), 2)})
        self.assertGreater(loader.seconds["build"], 0.0)
        self.assertLess(loader.seconds["load"], 5.0)

    def test_a_failed_build_is_reported_not_retried(self):
        loader = store.MusicLoader(Deck(), 0, self.folder)
        loader.state, loader.process = "building", mock.Mock(**{"poll.return_value": 1, "returncode": 1})
        with mock.patch("builtins.print") as said:
            self.assertEqual(loader.poll(), "failed")
        self.assertIn("couldn't be built", said.call_args[0][0])
        self.assertEqual(loader.poll(), "failed")

    def test_close_stops_a_build_that_is_still_going(self):
        loader = store.MusicLoader(Deck(), 0, self.folder)
        self.assertEqual(loader.start(), "building")
        process = loader.process
        loader.close()
        self.assertIsNotNone(process.poll(), "the build's process has ended")
        self.assertEqual(loader.poll(), "closed")
        self.assertFalse(store.stored(0, self.folder))


class TheMusicInPlay(unittest.TestCase):
    def setUp(self):
        self.world = World(seed=1)
        self.mixer = Mixer(tiny_bank())
        self.cues = Cues(self.mixer, seed=0)
        stems = fake_stems()
        self.mixer.deck.load({n: stems[n] for n in music.LOOPS}, {n: x for n, x in stems.items() if n not in music.LOOPS})

    def wanted(self, state: str, wave: int = 1) -> tuple[dict[str, float], float]:
        self.world.director.wave = wave
        self.cues.update(state, self.world, state == PLAYING)
        return self.mixer.deck.wanted

    @staticmethod
    def scaled(mix: dict[str, float], level: float) -> dict[str, float]:
        return {name: level * v for name, v in mix.items()}

    def test_the_title_plays_the_title_mix(self):
        self.assertEqual(self.wanted(TITLE), (self.scaled(music.TITLE_MIX, MUSIC_TITLE), music.MIX_FADE))

    def test_each_wave_plays_its_tier(self):
        self.wanted(TITLE)
        for wave in range(1, 16):
            with self.subTest(wave=wave):
                levels, _ = self.wanted(PLAYING, wave)
                self.assertEqual(levels, self.scaled(music.tier(wave), MUSIC_PLAY))

    def test_a_pause_turns_the_music_down_quickly_and_back(self):
        self.wanted(PLAYING, 3)
        levels, fade = self.wanted(PAUSED, 3)
        self.assertEqual(levels, self.scaled(music.tier(3), MUSIC_PLAY * music.PAUSED_LEVEL))
        self.assertEqual(fade, PAUSE_FADE)
        self.assertEqual(self.wanted(PLAYING, 3), (self.scaled(music.tier(3), MUSIC_PLAY), PAUSE_FADE))
        self.assertEqual(self.wanted(GAME_OVER, 3), (self.scaled(music.GAME_OVER_MIX, MUSIC_PLAY), music.MIX_FADE))
        self.wanted(PAUSED, 3)
        self.assertEqual(self.wanted(TITLE)[1], music.MIX_FADE, "leaving a pause for the title is not a pause")

    def test_the_deck_is_asked_only_when_the_mix_changes(self):
        with mock.patch.object(self.mixer.deck, "want", wraps=self.mixer.deck.want) as want:
            for _ in range(100):
                self.wanted(PLAYING, 2)
            self.assertEqual(want.call_count, 1)
            self.wanted(GAME_OVER, 2)
            self.assertEqual(want.call_count, 2)

    def test_with_no_music_nothing_is_asked(self):
        cues = Cues(Mixer(tiny_bank()), seed=0)
        cues.update(TITLE, self.world, False)
        self.assertEqual(cues.mixer.deck.wanted, ({}, 1.0))

    def test_the_music_swells_once_at_each_wave_boundary(self):
        def swells() -> int:
            self.mixer.mix(BLOCK)
            return self.mixer.started["swell"]

        self.assertTrue(waves.grows_after(1, self.world.tuning.hole_growth_scale))
        self.cues.feed([Event("wave_clear", 0.0, 0.0, 1, 250)], self.world, 10.0)
        self.assertEqual(swells(), 1, "with the hole growing")
        swell = [v for v in self.mixer.voices if v.name == "swell"][0]
        self.assertAlmostEqual(swell.left, MUSIC_PLAY * music.SWELL_LEVEL)
        self.assertEqual(swell.pos, BLOCK - int(round(RULES["hole_grows"].delay * SAMPLE_RATE)), "with its rumble")
        self.cues.feed([Event("wave_start", 0.0, 0.0, 2)], self.world, 13.0)
        self.assertEqual(swells(), 1, "not again when the next wave starts")
        last = 50                                   # the hole has stopped growing by now
        self.assertFalse(waves.grows_after(last, self.world.tuning.hole_growth_scale))
        self.cues.feed([Event("wave_clear", 0.0, 0.0, last, 250)], self.world, 10.0 + SWELL_GAP + 20.0)
        self.assertEqual(swells(), 1, "a clear that doesn't grow the hole waits for the next start")
        self.cues.feed([Event("wave_start", 0.0, 0.0, last + 1)], self.world, 10.0 + SWELL_GAP + 23.0)
        self.assertEqual(swells(), 2)
        self.cues.stop()
        self.cues.feed([Event("wave_start", 0.0, 0.0, 1)], self.world, 10.0 + SWELL_GAP + 25.0)
        self.assertEqual(swells(), 3, "a new run's first wave swells, however soon")


class TheHum(unittest.TestCase):
    def test_the_hum_always_sits_on_the_scale_and_falls_as_the_hole_grows(self):
        self.assertEqual(hum_rate(1.0), 1.0, "a new hole hums its own A")
        notes = []
        for grown in np.linspace(1.0, 3.0, 400):
            rate = hum_rate(grown ** -0.5)
            note = HUM_NOTE + 12.0 * math.log2(rate)
            self.assertAlmostEqual(note, round(note), places=9)
            self.assertIn(round(note) % 12, SCALE)
            notes.append(round(note))
        self.assertEqual(notes, sorted(notes, reverse=True), "only ever down as the hole grows")
        self.assertGreaterEqual(len(set(notes)), 3, "and it does move")

    def test_the_game_sets_the_hum_on_the_scale_with_a_glide(self):
        world, mixer = World(seed=1), Mixer(tiny_bank())
        cues = Cues(mixer, seed=0)
        world.set_rs(1.7 * world.rs)
        cues.update(PLAYING, world, True)
        mixer.mix(BLOCK)
        drone = mixer.beds["drone"]
        self.assertIn(round(HUM_NOTE + 12.0 * math.log2(drone.target_rate)) % 12, SCALE)
        self.assertEqual(drone.glide, HUM_GLIDE)

    def test_a_gliding_bed_slides_no_faster_than_an_octave_per_glide(self):
        mixer = Mixer(tiny_bank())
        mixer.bed("drone", 0.3, 1.0)
        mixer.mix(BLOCK)
        target = 2.0 ** (-5.0 / 12.0)
        mixer.bed("drone", 0.3, target, HUM_GLIDE)
        drone = mixer.beds["drone"]
        mixer.mix(BLOCK)
        self.assertAlmostEqual(math.log2(drone.rate), -BLOCK / SAMPLE_RATE / HUM_GLIDE, places=9)
        blocks = math.ceil((5.0 / 12.0) * HUM_GLIDE * SAMPLE_RATE / BLOCK)
        for _ in range(blocks):
            mixer.mix(BLOCK)
        self.assertEqual(drone.rate, target)


if __name__ == "__main__":
    unittest.main()
