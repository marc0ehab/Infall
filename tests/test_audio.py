"""The sound: the cues, the mixer, the cue layer and the device, all without a sound card."""
from __future__ import annotations

import contextlib
import importlib.util
import io
import time
import unittest

import numpy as np

from infall.audio import Cues, Mixer, bank, open_sound
from infall.audio.cues import DRONE_LEVEL, EVENT_CUES, KILL_CUES, RULES, SILENT
from infall.audio.mixer import CENTRE, HOLD_FADE, KNEE, STOP_FADE, VOICES, pan_gains
from infall.audio.synth import PEAK, SAMPLE_RATE, Bank, band, finish
from infall.screens import PAUSED, PLAYING
from infall.sim import enemies
from infall.sim.kinds import BEAM_WARNS, DRONE
from infall.sim.world import EVENT_KINDS, Event, World

BANK = bank(0)             # about half a second to make, so once for every test
BLOCK = 480                # 10 ms


def energy(x: np.ndarray) -> float:
    return float(np.sum(np.asarray(x, dtype=float) ** 2))


def click_score(x: np.ndarray) -> float:
    """How far one 128-sample window's energy above 9 kHz sticks out from the windows around it.

    A share of the whole cue (the old 4e-8) cannot tell a click from take B. A bright attack, and a
    room that still has something above 9 kHz, use that share up without anything being cut off.
    After the first 20 ms, which is the attack on purpose, each window is compared with the ones
    beside it. A note stopped mid-cycle is a window its neighbours do not have. Stereo is the worse
    of the two sides."""
    x = np.asarray(x, dtype=float)
    if x.ndim == 2:
        return max(click_score(x[:, 0]), click_score(x[:, 1]))
    win = 128
    hp = band(x, 9000.0, 23000.0, soft=0.1)
    n = (x.shape[0] // win) * win
    windows = (hp[:n] ** 2).reshape(-1, win).sum(axis=1)
    skip = int(0.020 * SAMPLE_RATE) // win
    radius = 8
    floor = 1e-12 * float(np.mean(x * x)) * win
    score = 0.0
    for i in range(max(skip, radius), windows.size - radius):
        if windows[i] < floor:
            continue
        local = np.median(np.concatenate([windows[i - radius:i], windows[i + 1:i + radius + 1]]))
        score = max(score, windows[i] / (local + floor))
    return float(score)


class TheCues(unittest.TestCase):
    def test_every_cue_is_clean(self):
        for name, variants in BANK.cues.items():
            for i, x in enumerate(variants):
                with self.subTest(cue=name, variant=i):
                    self.assertEqual(x.dtype, np.float32)
                    self.assertTrue(np.isfinite(x).all())
                    self.assertLessEqual(float(np.max(np.abs(x))), PEAK + 1e-6)
                    self.assertEqual(float(np.max(np.abs(x[:1]))), 0.0, "must start at zero")
                    self.assertEqual(float(np.max(np.abs(x[-1:]))), 0.0, "must end at zero")
                    self.assertTrue(0.05 <= x.shape[0] / SAMPLE_RATE <= 6.0)
                    self.assertGreater(np.sqrt(np.mean(x.astype(float) ** 2)), 0.01, "not silent")

    def test_tonal_cues_have_no_clicks_inside(self):
        # Pause is the brightest of these and scores about 400. A sine cut off mid-cycle scores
        # in the millions. 800 sits between the two.
        for name in ("respawn", "wave_clear", "wave_start", "pause", "resume", "start"):
            with self.subTest(cue=name):
                self.assertLess(click_score(BANK.cues[name][0]), 800.0)

    def test_a_note_cut_off_mid_cycle_is_a_click(self):
        t = np.arange(int(0.4 * SAMPLE_RATE)) / SAMPLE_RATE
        cut = np.sin(2.0 * np.pi * 440.0 * t)
        cut[int(0.18 * SAMPLE_RATE):] = 0.0
        self.assertGreater(click_score(finish(cut)), 800.0)

    def test_beds_loop_without_a_seam(self):
        for name, loop in BANK.beds.items():
            with self.subTest(bed=name):
                x = loop.astype(float)
                self.assertTrue(np.isfinite(x).all())
                self.assertLessEqual(float(np.max(np.abs(x))), 1.0)
                steps = np.abs(np.diff(x))
                self.assertLessEqual(abs(x[0] - x[-1]), float(steps.max()), "the wrap is no bigger than any step inside")

    def test_same_seed_same_samples(self):
        again = bank(0)
        for name in BANK.cues:
            for a, b in zip(BANK.cues[name], again.cues[name]):
                self.assertTrue(np.array_equal(a, b), name)
        self.assertFalse(np.array_equal(BANK.cues["kill_small"][0], bank(1).cues["kill_small"][0]))


class Mapping(unittest.TestCase):
    def test_every_event_kind_makes_a_sound_or_is_listed_silent(self):
        for kind in EVENT_KINDS:
            with self.subTest(event=kind):
                self.assertTrue(kind == "kill" or kind in EVENT_CUES or kind in SILENT)

    def test_every_cue_has_a_rule_and_samples(self):
        self.assertEqual(set(RULES), set(BANK.cues))
        for name in list(EVENT_CUES.values()) + list(KILL_CUES.values()):
            self.assertIn(name, RULES)

    def test_every_enemy_kind_has_a_kill_sound(self):
        for kind in range(len(enemies.STATS)):
            self.assertIn(kind, KILL_CUES)


class TheMixer(unittest.TestCase):
    def setUp(self):
        self.m = Mixer(BANK)

    def drain(self, most: int = 2000) -> np.ndarray:
        out = []
        for _ in range(most):
            out.append(self.m.mix(BLOCK))
            if not self.m.voices:
                break
        return np.concatenate(out)

    def test_silence_when_nothing_plays(self):
        self.assertFalse(self.m.mix(BLOCK).any())

    def test_an_empty_block_is_fine(self):
        # A frame shorter than one sample asks for 0 frames (the smoke run's first frame can).
        self.m.bed("drone", 0.3)
        self.m.play("hit")
        self.assertEqual(self.m.mix(0).shape, (0, 2))
        self.assertEqual(self.m.started["hit"], 1, "the commands were still taken")
        self.assertTrue(self.m.mix(BLOCK).any())

    def test_a_cue_plays_whole_then_stops(self):
        x = BANK.cues["hit"][0]
        self.m.play("hit", gain=0.5)
        out = self.drain()
        self.assertEqual(self.m.voices, [])
        expected = energy(x) * 0.25          # half the gain; in the middle each side gets half the power
        self.assertAlmostEqual(energy(out) / expected, 1.0, places=4)

    def test_pan_keeps_the_power(self):
        for pan in (-1.0, -0.3, 0.0, 0.6, 1.0):
            left, right = pan_gains(pan)
            self.assertAlmostEqual(left ** 2 + right ** 2, 1.0)
        self.m.play("hit", pan=-1.0)
        out = self.drain()
        self.assertGreater(energy(out[:, 0]), 1e6 * energy(out[:, 1]))

    def test_a_delay_waits(self):
        self.m.play("hit", delay=0.02)
        out = self.drain()
        wait = int(0.02 * SAMPLE_RATE)
        self.assertFalse(out[:wait].any())
        self.assertTrue(out[wait:wait + 100].any())

    def test_the_limiter_keeps_the_sum_below_one(self):
        for _ in range(30):
            self.m.play("player_died", gain=1.0)
        out = self.m.mix(BLOCK * 20)
        self.assertLessEqual(float(np.max(np.abs(out))), 1.0)
        self.assertGreater(self.m.peak, 1.0)
        self.assertGreater(self.m.limited, 0)

    def test_the_caps_hold_and_cut_voices_fade_away(self):
        for _ in range(50):
            self.m.play("kill_small")
        self.m.mix(BLOCK)
        self.assertLessEqual(len([v for v in self.m.voices if not v.cut]), VOICES)
        self.assertLessEqual(self.m.most_voices, VOICES)
        self.m.mix(BLOCK)                         # longer than CUT_FADE: the cut ones are gone
        self.assertLessEqual(len(self.m.voices), VOICES)
        m = Mixer(BANK)
        for _ in range(50):
            m.play("kill_small", limit=4)
        m.mix(BLOCK)
        self.assertLessEqual(len([v for v in m.voices if not v.cut]), 4)

    def test_stop_fades_out_instead_of_clicking(self):
        self.m.play("game_over")
        self.m.mix(SAMPLE_RATE)                   # a second in: the chord is sounding
        self.m.stop()
        fade = int(STOP_FADE * SAMPLE_RATE)
        out = self.m.mix(fade + BLOCK)
        self.assertFalse(out[fade:].any(), "silent once the fade is over")
        self.assertTrue(out[:20].any(), "the fade starts from where the sound was")
        half = fade // 2
        self.assertGreater(energy(out[:half]), 3.0 * energy(out[half:fade]), "it fades rather than stops")
        self.assertEqual(self.m.voices, [])

    def test_a_held_cue_waits_where_it_is_and_goes_on_from_there(self):
        t = np.arange(SAMPLE_RATE) / SAMPLE_RATE
        tone = (0.5 * np.sin(2.0 * np.pi * 440.0 * t)).astype(np.float32)
        m = Mixer(Bank(cues={"tone": [tone]}, beds={}))
        m.play("tone")
        m.mix(2 * BLOCK)
        m.hold()
        fade = int(HOLD_FADE * SAMPLE_RATE)
        at = 2 * BLOCK + fade                     # it plays only its fade, then waits there
        out = m.mix(BLOCK)[:, 0]
        v = m.voices[0]
        self.assertTrue(v.held)
        self.assertEqual(v.pos, at)
        self.assertTrue(np.allclose(out[:fade], CENTRE * tone[2 * BLOCK:at] * (1.0 - np.arange(fade) / fade),
                                    atol=1e-6), "it fades out rather than stops")
        self.assertFalse(out[fade:].any(), "then it is silent")
        for _ in range(20):
            self.assertFalse(m.mix(BLOCK).any())
        self.assertEqual(v.pos, at, "held, it doesn't move")
        m.release()
        out = m.mix(BLOCK)[:, 0]
        ramp = np.minimum(1.0, (np.arange(BLOCK) + 1.0) / fade)
        self.assertTrue(np.allclose(out, CENTRE * tone[at:at + BLOCK] * ramp, atol=1e-6),
                        "it goes on from where it was, fading back in")
        self.assertFalse(v.held)
        self.assertEqual(v.level, 1.0)

    def test_cues_started_while_others_are_held_play_and_the_music_is_never_held(self):
        self.m.play("game_over")
        self.m.mix(SAMPLE_RATE // 2)
        self.m.hold()
        self.m.play("pause")                      # as the pause screen does: after the hold
        self.m.mix(BLOCK)
        self.assertEqual([v.name for v in self.m.voices if v.held], ["game_over"])
        self.assertEqual(self.m.started["pause"], 1)
        self.assertTrue(self.m.mix(BLOCK).any(), "the pause cue sounds")
        m = Mixer(Bank(cues={}, beds={}))
        m.deck.load({"play": np.zeros((4800, 2), np.float32)}, {"swell": np.full((SAMPLE_RATE, 2), 0.1, np.float32)})
        m.play("swell")
        m.mix(BLOCK)
        m.hold()
        self.assertTrue(np.allclose(m.mix(BLOCK), 0.1), "the music's one-shot plays on")
        self.assertFalse(m.voices[0].held)

    def test_a_held_delay_waits_too(self):
        self.m.play("hit", delay=0.02)
        self.m.hold()
        for _ in range(10):
            self.assertFalse(self.m.mix(BLOCK).any())
        wait = int(0.02 * SAMPLE_RATE)
        self.assertEqual(self.m.voices[0].pos, -wait, "the delay doesn't run while held")
        self.m.release()
        out = self.drain()
        self.assertFalse(out[:wait].any())
        self.assertTrue(out[wait:wait + 100].any(), "then it waits out its delay and plays")

    def test_stop_drops_held_cues(self):
        self.m.play("game_over")
        self.m.mix(SAMPLE_RATE // 2)
        self.m.hold()
        self.m.mix(BLOCK)
        self.m.stop()                             # back to the title from the pause screen
        self.assertFalse(self.m.mix(BLOCK).any())
        self.assertEqual(self.m.voices, [])
        self.m.release()
        self.assertFalse(self.m.mix(BLOCK).any(), "nothing comes back")

    def test_beds_slide_to_their_level(self):
        self.m.bed("drone", 0.5)
        out = self.m.mix(BLOCK)[:, 0]
        ramp = np.linspace(0.0, 0.5, BLOCK, endpoint=False)
        self.assertTrue(np.allclose(out, CENTRE * BANK.beds["drone"][:BLOCK] * ramp, atol=1e-6))
        self.m.bed("drone", 0.0)
        self.m.mix(BLOCK)
        self.assertFalse(self.m.mix(BLOCK).any(), "silent again once the level is 0")

    def test_mute_slides_down(self):
        self.m.bed("drone", 0.5)
        self.m.mix(BLOCK)
        self.m.set_master(0.0)
        down = self.m.mix(BLOCK)[:, 0]
        self.assertGreater(float(np.abs(down[:50]).max()), 0.0)
        self.assertFalse(self.m.mix(BLOCK).any())

    def test_a_10ms_block_at_the_voice_cap_is_quick(self):
        for i in range(VOICES):
            self.m.play("game_over" if i % 2 else "hole_grows")
        self.m.bed("drone", 0.3)
        self.m.bed("engine", 0.2, 1.2)
        self.m.mix(BLOCK)
        self.assertEqual(len(self.m.voices), VOICES)
        start = time.perf_counter()
        for _ in range(50):
            self.m.mix(BLOCK)
        per_block = (time.perf_counter() - start) / 50 * 1000.0
        self.assertLess(per_block, 2.0, f"{per_block:.2f} ms to mix 10 ms of sound")


class TheCueLayer(unittest.TestCase):
    def setUp(self):
        self.world = World(seed=1)
        self.mixer = Mixer(BANK)
        self.cues = Cues(self.mixer, seed=0)

    def test_a_burst_in_one_frame_stays_under_the_caps(self):
        rule = RULES["kill_small"]
        burst = [Event("kill", float(i), 0.0, DRONE, 100) for i in range(50)]
        self.cues.feed(burst, self.world, 0.0)
        self.mixer.mix(BLOCK)
        self.assertEqual(self.mixer.started["kill_small"], rule.per_frame)
        for frame in range(1, 200):
            self.cues.feed(burst, self.world, frame / 60.0)
            self.mixer.mix(800)
            self.assertLessEqual(len([v for v in self.mixer.voices if not v.cut]), min(rule.voices, VOICES))

    def test_shots_keep_their_gap(self):
        for step in range(120):                   # a shot every 1/120 s for a second
            self.cues.feed([Event("shot", 0.0, 40.0)], self.world, step / 120.0)
        self.mixer.mix(BLOCK)
        self.assertLessEqual(self.mixer.started["shot"], int(1.0 / RULES["shot"].gap) + 1)

    def test_the_death_sound_covers_its_hit(self):
        self.cues.feed([Event("player_hit", 0.0, 40.0, 0), Event("player_died", 0.0, 40.0)], self.world, 0.0)
        self.mixer.mix(BLOCK)
        self.assertEqual(self.mixer.started["player_hit"], 0)
        self.assertEqual(self.mixer.started["player_died"], 1)

    def test_the_hole_rumbles_when_a_wave_clear_grows_it(self):
        self.cues.feed([Event("wave_clear", 0.0, 0.0, 1, 250)], self.world, 0.0)
        self.mixer.mix(BLOCK)
        self.assertEqual(self.mixer.started["hole_grows"], 1)
        sandbox = World(seed=1)
        sandbox.tuning.waves = False
        mixer = Mixer(BANK)
        Cues(mixer).feed([Event("wave_clear", 0.0, 0.0, 1, 250)], sandbox, 0.0)
        mixer.mix(BLOCK)
        self.assertEqual(mixer.started["hole_grows"], 0)

    def test_pan_follows_the_screen_not_the_map(self):
        east = [Event("kill", 30.0, 0.0, DRONE, 100)]
        self.cues.feed(east, self.world, 0.0, listener=(0.0, 0.0), right=(1.0, 0.0))
        self.mixer.mix(BLOCK)
        v = self.mixer.voices[-1]
        self.assertGreater(v.right, v.left)
        mixer = Mixer(BANK)                       # the chase camera turned round: east is now on the left
        Cues(mixer).feed(east, self.world, 0.0, listener=(0.0, 0.0), right=(-1.0, 0.0))
        mixer.mix(BLOCK)
        self.assertGreater(mixer.voices[-1].left, mixer.voices[-1].right)

    def test_sound_never_touches_the_worlds_randomness(self):
        before = (self.world.digest(), self.world.rng.bit_generator.state, self.world.fx_rng.bit_generator.state)
        events = [Event(k, 1.0, 2.0, DRONE if k == "kill" else 0, 10) for k in EVENT_KINDS]
        for frame in range(30):
            self.cues.feed(events, self.world, frame / 60.0)
            self.cues.update(PLAYING, self.world, True)
            self.mixer.mix(800)
        after = (self.world.digest(), self.world.rng.bit_generator.state, self.world.fx_rng.bit_generator.state)
        self.assertEqual(before, after)

    def test_beds_follow_the_game(self):
        drone, engine = self.mixer.beds["drone"], self.mixer.beds["engine"]
        self.world.thrust[:] = (self.world.tuning.boost_thrust, 0.0)
        self.cues.update(PLAYING, self.world, True)
        self.mixer.mix(BLOCK)
        self.assertGreater(engine.target, 0.0)
        self.cues.update(PAUSED, self.world, False)
        self.mixer.mix(BLOCK)
        self.assertEqual(engine.target, 0.0, "no engine while paused")
        self.assertEqual(drone.target, DRONE_LEVEL[PAUSED])
        rate = drone.target_rate
        self.world.set_rs(2.0 * self.world.rs)
        self.cues.update(PLAYING, self.world, True)
        self.mixer.mix(BLOCK)
        self.assertLess(drone.target_rate, rate, "a bigger hole hums lower")

    def test_pausing_holds_the_worlds_sounds_and_going_on_lets_them_go_on(self):
        self.cues.feed([Event("beam", 60.0, 0.0, float(BEAM_WARNS))], self.world, 0.0)
        self.mixer.mix(SAMPLE_RATE // 2)          # half a second of the warning's ticks
        warn = next(v for v in self.mixer.voices if v.name == "beam_warn")
        self.cues.ui("pause")
        self.mixer.mix(BLOCK)
        pause = next(v for v in self.mixer.voices if v.name == "pause")
        self.assertTrue(warn.held)
        self.assertFalse(pause.held, "the pause cue itself plays")
        at = warn.pos
        for _ in range(100):                      # a second paused
            self.cues.update(PAUSED, self.world, False)
            self.mixer.mix(BLOCK)
        self.assertEqual(warn.pos, at, "the warning waits with the world")
        self.cues.ui("resume")
        self.mixer.mix(BLOCK)
        self.assertFalse(warn.held)
        self.assertEqual(warn.pos, at + BLOCK, "and goes on from where it was")

    def test_same_seed_same_mix(self):
        def render(seed: int) -> bytes:
            mixer = Mixer(BANK)
            cues = Cues(mixer, seed)
            out = []
            for frame in range(40):
                cues.feed([Event("shot", 0.0, 40.0), Event("kill", 10.0, 30.0, DRONE, 100)], self.world, frame / 60.0)
                cues.update(PLAYING, self.world, True)
                out.append(mixer.mix(800))
            return np.concatenate(out).tobytes()
        self.assertEqual(render(5), render(5))

    def test_open_sound_without_playing_opens_no_device(self):
        sound = open_sound(seed=0, play=False)
        self.assertIsNone(sound.device)
        self.assertEqual(sound.pull(1.0 / 60.0).shape, (800, 2))


class TheVolume(unittest.TestCase):
    """The two volume sliders set the mixer's music and effects levels (Cues.set_volume); M's
    mute sets its master level."""

    def setUp(self):
        self.world = World(seed=1)
        self.mixer = Mixer(BANK)
        self.cues = Cues(self.mixer, seed=0)

    def targets(self) -> dict[str, float]:
        """Where each of the mixer's levels is going, once a block has taken the commands in."""
        self.mixer.mix(BLOCK)
        return {name: level.target for name, level in self.mixer.levels.items()}

    def test_full_is_the_mix_as_it_was(self):
        self.cues.set_volume("music", 1.0)
        self.cues.set_volume("effects", 1.0)
        self.mixer.mix(BLOCK)
        self.assertEqual({name: level.gain for name, level in self.mixer.levels.items()},
                         {"music": 1.0, "effects": 1.0, "master": 1.0},
                         "exactly 1, so the mixer skips the multiplies as before")

    def test_each_slider_sets_its_own_level_on_the_curve(self):
        self.cues.set_volume("music", 0.5)
        self.assertEqual(self.targets(), {"music": 0.25, "effects": 1.0, "master": 1.0})    # 12 dB down half way
        self.cues.set_volume("effects", 0.6)
        t = self.targets()
        self.assertAlmostEqual(t["effects"], 0.36)
        self.assertEqual((t["music"], t["master"]), (0.25, 1.0), "the other levels stay where they were")
        with self.assertRaises(KeyError):
            self.cues.set_volume("drums", 0.5)

    def test_m_silences_everything_and_keeps_the_levels(self):
        self.cues.set_volume("music", 0.5)
        self.cues.set_volume("effects", 0.6)
        self.assertTrue(self.cues.toggle_mute())
        t = self.targets()
        self.assertEqual(t["master"], 0.0)
        self.assertEqual(t["music"], 0.25)
        self.assertAlmostEqual(t["effects"], 0.36)
        self.assertFalse(self.cues.toggle_mute())
        self.assertEqual(self.targets()["master"], 1.0, "unmuting goes back to the sliders' levels, not to full")
        self.cues.toggle_mute()
        self.cues.set_volume("effects", 0.4)
        self.assertFalse(self.cues.muted, "moving a slider unmutes")
        t = self.targets()
        self.assertEqual(t["master"], 1.0)
        self.assertAlmostEqual(t["effects"], 0.16)

    def test_a_slider_sends_the_master_only_to_undo_m(self):
        """A tool that mutes the mixer itself (check_sound) stays muted when a slider moves."""
        self.mixer.set_master(0.0)
        self.cues.set_volume("music", 0.5)
        self.assertEqual(self.targets()["master"], 0.0)

    def test_nothing_else_sends_a_level(self):
        """check_sound mutes the mixer itself while it drives a real sound card: playing the game
        on top must leave it muted, and the two buses where they were."""
        self.mixer.set_master(0.0)
        self.mixer.mix(BLOCK)
        for frame in range(60):
            self.cues.feed([Event("shot", 0.0, 40.0), Event("kill", 5.0, 30.0, DRONE, 100)], self.world, frame / 60.0)
            self.cues.update(PLAYING if frame < 30 else PAUSED, self.world, frame < 30)
            self.cues.ui("select")
            self.assertFalse(self.mixer.mix(800).any(), f"sound at frame {frame}")
        self.assertEqual(self.targets(), {"music": 1.0, "effects": 1.0, "master": 0.0})

    def test_the_output_follows_the_level(self):
        """The same quiet cue mixed with the effects slider at full and at half: a quarter of the
        signal, so 12 dB down (well under the limiter's knee, which would otherwise bend the
        louder one)."""
        def rms(level: float) -> float:
            mixer = Mixer(BANK)
            cues = Cues(mixer, seed=0)
            cues.set_volume("effects", level)
            mixer.mix(BLOCK)                          # the level slides to where it was set over one block
            cues.ui("select")
            out = np.concatenate([mixer.mix(BLOCK) for _ in range(30)])
            self.assertLess(float(np.abs(out).max()), KNEE, "below the limiter's knee")
            return float(np.sqrt(np.mean(out.astype(float) ** 2)))
        self.assertAlmostEqual(rms(0.5) / rms(1.0), 0.25, places=5)


class Recorder:
    """A mixer that keeps a copy of every block it hands over."""

    def __init__(self, mixer: Mixer):
        self.mixer = mixer
        self.blocks: list[np.ndarray] = []

    def mix(self, frames: int) -> np.ndarray:
        out = self.mixer.mix(frames)
        self.blocks.append(out.copy())
        return out

    def set_master(self, gain: float) -> None:
        self.mixer.set_master(gain)


class Broken:
    """A mixer that always fails."""

    def mix(self, frames: int) -> np.ndarray:
        raise RuntimeError("broken on purpose")

    def set_master(self, gain: float) -> None:
        pass


@unittest.skipUnless(importlib.util.find_spec("miniaudio"), "the miniaudio package isn't installed")
class TheDevice(unittest.TestCase):
    """miniaudio's null backend: real calls from miniaudio's own thread, and no sound card at all."""

    def open(self, mixer):
        from infall.audio.device import Device
        device = Device(mixer, buffer_ms=10, backends=["null"])
        self.addCleanup(device.close)
        return device

    def wait_for(self, device, calls: int, timeout: float = 5.0) -> None:
        end = time.perf_counter() + timeout
        while device.calls < calls and time.perf_counter() < end:
            time.sleep(0.005)
        self.assertGreaterEqual(device.calls, calls, "miniaudio's thread stopped calling")

    def test_the_mix_reaches_the_card(self):
        mixer = Mixer(BANK)
        mixer.play("shot")
        device = self.open(mixer)
        self.wait_for(device, 3)
        device.close()
        self.assertEqual(device.backend.lower(), "null")
        self.assertEqual(device.errors, 0)
        self.assertEqual(mixer.started["shot"], 1, "the game's command reached the card's thread")
        self.assertEqual(mixer.frames, device.frames, "every frame the card asked for came from the mixer")

    def test_close_fades_out_before_it_stops(self):
        mixer = Mixer(BANK)
        mixer.bed("drone", 0.3)
        recorder = Recorder(mixer)
        device = self.open(recorder)
        self.wait_for(device, 3)
        device.close()
        device.close()                                       # a second close does nothing
        self.assertTrue(any(np.any(b) for b in recorder.blocks), "the hum was playing")
        for block in recorder.blocks[-4:]:
            self.assertFalse(np.any(block), "the card's last blocks before it stopped were silent")

    def test_a_failing_mixer_plays_silence_and_keeps_going(self):
        with contextlib.redirect_stdout(io.StringIO()) as said:
            device = self.open(Broken())
            self.wait_for(device, 3)
            device.close()
        self.assertEqual(device.errors, device.calls, "every call failed, and the calls kept coming")
        self.assertIn("the mixer failed", said.getvalue())


if __name__ == "__main__":
    unittest.main()
