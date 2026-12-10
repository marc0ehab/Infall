"""Phase 3's events in voices of their own (voices.EVENT_VOICES), and how cues.py plays them.

An upgrade taken, a boss coming in or beaten, a rock of the belt breaking, and the pulsar's beam
warning, sweeping and burning an enemy each played another cue until now: its stand-in, which is
still the new cue's take A. Each new cue is judged against it: about as loud over the stand-in's
length, the way takes.measure does it. The sweep lasts ten times its stand-in, so it sits several
dB under it instead. Their rooms are also checked in test_voices.py, with the sixteen's.
The second weapon's four (phase 4) are judged the same way against the seams' stand-ins. The dry
click lasts under half of its stand-in, so it too sits several dB under it. So is the tides' tear
(phase 4), against the swallow it played until now.
"""
from __future__ import annotations

import unittest

import numpy as np

from infall.audio import music, synth
from infall.audio.cues import EVENT_CUES, KILL_CUES, PHASE_CUES, RULES, SCALE, SWELL_CUES, Cues, cue_for
from infall.audio.mixer import Mixer
from infall.audio.synth import PEAK, SAMPLE_RATE, Bank
from infall.audio.takes import TAKES, measure
from infall.audio.voices import EVENT_VOICES, EXTRA, LANCE_HOLD, NOISE, NOTES, VOICES
from infall.sim import lance, upgrades
from infall.sim.kinds import (BEAM_SWEEPS, BEAM_WARNS, BOSS_ARRIVES, BOSS_FALLS, BOSS_KINDS, ENEMY_KINDS, ORBITER,
                              ROCK_KINDS, SHADE, SHIELD_DOWN, SHIELD_UP, WEAPON_CHARGED, WEAPON_EMPTY)
from infall.sim.world import Event, World

# Each new cue, and the cue its event played before it had a voice of its own
STAND_IN = {"upgrade": "extra_life", "boss_arrives": "wave_start", "boss_falls": "wave_start",
            "rock_break": "kill_small", "beam_warn": "spawn", "beam_sweep": "spawn", "beam_burn": "hit",
            # Silent until now. The named cue is the nearest job, and its take A maker is this
            # cue's take A (shield_down shares beam_burn's, which is the hit).
            "shield_down": "beam_burn", "shield_up": "pause", "won": "wave_clear", "kill_shade": "kill_big",
            # The second weapon's four: the seams' stand-ins, still their take A
            "weapon_pulse": "kill_small", "weapon_lance": "spawn", "weapon_charged": "select", "weapon_empty": "pause",
            # The tides' tear: the swallow it played, still its take A
            "torn": "swallow"}
VARIANTS = {"upgrade": 1, "boss_arrives": 1, "boss_falls": 1, "rock_break": 3, "beam_warn": 1, "beam_sweep": 1,
            "beam_burn": 3, "shield_down": 1, "shield_up": 1, "won": 1, "kill_shade": 1,
            "weapon_pulse": 1, "weapon_lance": 1, "weapon_charged": 1, "weapon_empty": 1,
            "torn": 3}
LENGTH = {                     # seconds, shortest and longest, for each one's job
    "upgrade": (0.8, 2.0),         # a short room
    "boss_arrives": (4.0, 6.0),    # the big moments: a room of 2 to 4 s after the call
    "boss_falls": (4.0, 6.0),
    "rock_break": (0.1, 0.3),      # dozens a minute: small and quick
    "beam_warn": (1.5, 2.0),       # over by the time the sweep starts, 2 s after the warning
    "beam_sweep": (2.7, 3.3),      # about as long as the sweep, 3 s
    "beam_burn": (0.1, 0.4),
    "shield_down": (0.4, 0.7),     # a crack that reads, and ends while the sweep is still crossing
    "shield_up": (0.3, 0.55),      # a short close, gone before the player is still listening for it
    "won": (2.1, 2.7),             # the rising line plus a short room, about the clear's length
    "kill_shade": (1.7, 2.1),      # as long as kill_big, the voice it replaces
    "weapon_pulse": (0.3, 0.7),    # a short shove: the rush dies with it
    "weapon_lance": (lance.TIME, lance.TIME + 0.1),     # the lance's 0.4 s, and a moment to let go
    "weapon_charged": (0.05, 0.15),    # a tick
    "weapon_empty": (0.05, 0.1),   # a click, as short as the bank allows (test_audio.py)
    "torn": (1.5, 2.2),            # longer than the swallow's 1.42 s, which it outranks; one comes every 4.6 s
                                   # in sector 4 on average, but in runs, so its rule caps how many ring at once
}
DRY = ("rock_break", "beam_warn", "beam_burn", "shield_down", "shield_up", "kill_shade",
       "weapon_lance", "weapon_charged", "weapon_empty", "torn")
ROOMS = ("upgrade", "boss_arrives", "boss_falls", "won")  # stereo, with a room
CENTRED = ("upgrade", "boss_arrives", "boss_falls", "beam_sweep", "won",
           "weapon_pulse", "weapon_lance", "weapon_charged", "weapon_empty")   # the four happen at the ship
PLACED = ("rock_break", "beam_warn", "beam_burn", "shield_down", "shield_up", "kill_shade", "torn")
LOUDNESS_DB = 3.0              # how far from the stand-in's RMS, over the stand-in's length
SWEEP_UNDER_DB = (4.0, 9.0)    # how far under it the sweep sits, over the stand-in's length and over its own
SWEEP_TAIL = 1.0               # s: the end of the sweep, judged like a room's tail
CLICK_UNDER_DB = (4.0, 10.0)   # how far under its stand-in the dry click sits, over the stand-in's length,
                               # which holds all of it
PULSE_HEAVIER_DB = 20.0        # the pulse's body (100-250 Hz) over the hit's and a shot's
PULSE_DEEP = 0.5               # the share of the pulse's power under 200 Hz: most of it is the push
PULSE_WIDE = (0.1, 0.35)       # s: the pulse's rush is out on both sides here
LANCE_HOLDS_DB = 3.0           # the lance's level, in 0.1 s steps while it lasts, stays within this
LANCE_GONE_DB = 30.0           # and is this far under that soon after it ends
TONELESS = 0.1                 # spectral flatness, 500 Hz to 12 kHz: noise is near 1 and a note near 0
# The tear, told from the swallow, the kills and a rock by what each part of it does
TORN_THUMP = 0.1               # the share of its first 0.4 s under 200 Hz stays under this: a kill's thump is over half
TORN_BRIGHT = 2500.0           # Hz: its first 0.15 s is centred over this (the swallow's about 1 kHz)...
TORN_FALLS = 0.7               # ...and 0.4-0.55 s in, under this share of that (the swallow's rises)
TORN_SWELL_FROM = 0.5          # s: its part under 200 Hz is loudest after this (a kill's at its start)...
TORN_SWELL_LASTS = 1.1         # ...and stays within 20 dB of that for longer than this, in 25 ms steps (the
                               # swallow's thud about 0.4 s, a big kill's 0.9 s)
BLOCK = 480


def _correlation(left: np.ndarray, right: np.ndarray) -> float:
    left = np.asarray(left, dtype=float) - float(np.mean(left))
    right = np.asarray(right, dtype=float) - float(np.mean(right))
    return float(np.dot(left, right) / (np.linalg.norm(left) * np.linalg.norm(right)))


def _above(x: np.ndarray, hz: float) -> np.ndarray:
    """x with everything under hz taken out."""
    spec = np.fft.rfft(np.asarray(x, dtype=float))
    spec[np.fft.rfftfreq(len(x), 1.0 / SAMPLE_RATE) < hz] = 0.0
    return np.fft.irfft(spec, len(x))


def _flatness(x: np.ndarray) -> float:
    """Spectral flatness from 500 Hz to 12 kHz: the power's geometric mean over its mean."""
    n = max(4096, len(x))
    power = np.abs(np.fft.rfft(np.asarray(x, dtype=float), n)) ** 2
    freqs = np.fft.rfftfreq(n, 1.0 / SAMPLE_RATE)
    power = power[(freqs >= 500.0) & (freqs <= 12000.0)] + 1e-20
    return float(np.exp(np.mean(np.log(power))) / np.mean(power))


def _db(x: np.ndarray, start: float, end: float) -> float:
    """RMS level from start to end seconds, in dB."""
    part = np.asarray(x[int(round(start * SAMPLE_RATE)):int(round(end * SAMPLE_RATE))], dtype=float)
    return float(10.0 * np.log10(max(float(np.mean(part ** 2)), 1e-30)))


def _mono_part(x: np.ndarray, start: float, end: float) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    return (x if x.ndim == 1 else x.mean(axis=1))[int(round(start * SAMPLE_RATE)):int(round(end * SAMPLE_RATE))]


def _low_share(x: np.ndarray, start: float, end: float, hz: float = 200.0) -> float:
    """The share of the power under hz from start to end seconds."""
    part = _mono_part(x, start, end)
    power = np.abs(np.fft.rfft(part)) ** 2
    return float(power[np.fft.rfftfreq(part.size, 1.0 / SAMPLE_RATE) < hz].sum() / max(float(power.sum()), 1e-30))


def _centroid(x: np.ndarray, start: float, end: float) -> float:
    """The spectral centroid from start to end seconds, Hz."""
    part = _mono_part(x, start, end)
    power = np.abs(np.fft.rfft(part)) ** 2
    return float((np.fft.rfftfreq(part.size, 1.0 / SAMPLE_RATE) * power).sum() / max(float(power.sum()), 1e-30))


def _low_part(x: np.ndarray, hz: float = 200.0, within_db: float = 20.0, step: float = 0.025) -> tuple[float, float]:
    """(when the part under hz is loudest, s; how long it stays within within_db of that, s), in `step` s steps."""
    whole = _mono_part(x, 0.0, len(x) / SAMPLE_RATE)
    spec = np.fft.rfft(whole)
    spec[np.fft.rfftfreq(whole.size, 1.0 / SAMPLE_RATE) >= hz] = 0.0
    low = np.fft.irfft(spec, whole.size)
    w = int(round(step * SAMPLE_RATE))
    level = np.sqrt(np.mean(low[:low.size // w * w].reshape(-1, w) ** 2, axis=1))
    return float(np.argmax(level) * step), float(np.sum(level >= level.max() * 10.0 ** (-within_db / 20.0)) * step)


def tiny_bank() -> Bank:
    """Every cue a short flat block, long enough to outlast the first mix."""
    return Bank(cues={name: [np.full(4 * BLOCK, 0.1, np.float32)] for name in RULES},
                beds={"drone": np.zeros(SAMPLE_RATE, np.float32), "engine": np.zeros(SAMPLE_RATE, np.float32)})


class TestEventVoices(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.bank = synth.bank(0)

    def test_names_variants_and_takes(self):
        self.assertEqual(set(EVENT_VOICES), set(STAND_IN))
        self.assertFalse(set(EVENT_VOICES) & set(VOICES), "the sixteen stay the sixteen")
        for name, make in EVENT_VOICES.items():
            with self.subTest(cue=name):
                self.assertIs(TAKES["B"][name], make)
                self.assertNotIn(name, TAKES["C"])
                self.assertEqual(synth.CUES[name].variants, VARIANTS[name])
                self.assertEqual(len(self.bank.cues[name]), VARIANTS[name])
                # Take A is the stand-in's maker, so take A sounds as the game did before
                self.assertIs(synth.CUES[name].make, synth.CUES[STAND_IN[name]].make)
                variants = self.bank.cues[name]
                for i in range(1, len(variants)):
                    self.assertFalse(np.array_equal(variants[0], variants[i]), "variants differ")

    def test_take_a_still_builds(self):
        a = synth.bank(0, take="A")
        self.assertEqual(set(a.cues), set(synth.CUES))

    def test_every_new_cue_is_clean_and_fits_its_job(self):
        for name in EVENT_VOICES:
            lo, hi = LENGTH[name]
            for i, x in enumerate(self.bank.cues[name]):
                with self.subTest(cue=name, variant=i):
                    self.assertEqual(x.dtype, np.float32)
                    self.assertTrue(np.isfinite(x).all())
                    self.assertLessEqual(float(np.max(np.abs(x))), PEAK + 1e-6)
                    self.assertEqual(float(np.max(np.abs(x[0]))), 0.0, "starts at zero, on both sides")
                    self.assertEqual(float(np.max(np.abs(x[-1]))), 0.0, "ends at zero, on both sides")
                    seconds = x.shape[0] / SAMPLE_RATE
                    self.assertTrue(lo <= seconds <= hi, f"{seconds:.2f} s")
                    self.assertGreater(float(np.sqrt(np.mean(x.astype(float) ** 2))), 0.01, "not silent")

    def test_same_seed_same_samples_and_another_seed_differs(self):
        for name, make in EVENT_VOICES.items():
            for v in range(VARIANTS[name]):
                with self.subTest(cue=name, variant=v):
                    a = make(synth._rng(0, name, v), v)
                    np.testing.assert_array_equal(a, make(synth._rng(0, name, v), v))
                    other = make(synth._rng(1, name, v), v)
                    if name in NOISE:
                        self.assertFalse(np.array_equal(a, other))
                    else:
                        np.testing.assert_array_equal(a, other)

    def test_every_note_is_on_the_music_scale(self):
        for name in EVENT_VOICES:
            with self.subTest(cue=name):
                self.assertGreater(len(NOTES[name]), 0)
                for note in NOTES[name]:
                    self.assertIn(note % 12, SCALE, f"{name} uses MIDI {note}")

    def test_the_dry_ones_are_mono_and_the_big_ones_have_long_rooms(self):
        for name in DRY:
            with self.subTest(cue=name):
                self.assertNotIn(name, EXTRA)
                for x in self.bank.cues[name]:
                    self.assertEqual(x.ndim, 1)
        for name in ROOMS:
            with self.subTest(cue=name):
                self.assertIn(name, EXTRA)
                self.assertEqual(self.bank.cues[name][0].shape[1], 2)
        for name in ("boss_arrives", "boss_falls"):
            self.assertTrue(2.0 <= EXTRA[name] <= 4.0, name)
        self.assertLessEqual(EXTRA["upgrade"], EXTRA["extra_life"], "a short room, like the extra ship's")
        self.assertNotIn("beam_sweep", EXTRA)                 # wide from its own two sides, not a room
        self.assertEqual(self.bank.cues["beam_sweep"][0].shape[1], 2)
        self.assertNotIn("weapon_pulse", EXTRA)               # so is the pulse's rush
        self.assertEqual(self.bank.cues["weapon_pulse"][0].shape[1], 2)

    def test_stereo_tails_fade_to_zero_differ_and_keep_the_lows_clean(self):
        for name in ROOMS + ("beam_sweep",):
            x = self.bank.cues[name][0]
            with self.subTest(cue=name):
                tail = x[-int(round(EXTRA.get(name, SWEEP_TAIL) * SAMPLE_RATE)):]
                self.assertEqual(float(x[-1, 0]), 0.0)
                self.assertEqual(float(x[-1, 1]), 0.0)
                fade = int(0.2 * SAMPLE_RATE)
                self.assertLess(float(np.max(np.abs(tail[-fade:]))), float(np.max(np.abs(tail[:-fade]))))
                self.assertLess(abs(_correlation(tail[:, 0], tail[:, 1])), 0.7)
                diff = tail[:, 0].astype(float) - tail[:, 1].astype(float)
                power = np.abs(np.fft.rfft(diff)) ** 2
                freqs = np.fft.rfftfreq(diff.size, 1.0 / SAMPLE_RATE)
                self.assertLess(float(power[freqs < 120.0].sum() / power.sum()), 0.02)

    def test_as_loud_as_the_stand_in_and_the_sweep_under_it(self):
        for name in EVENT_VOICES:
            stand = self.bank.cues[STAND_IN[name]]
            n = stand[0].shape[0]
            ref = float(np.mean([measure(x, n).loud for x in stand]))
            loud = float(np.mean([measure(x, n).loud for x in self.bank.cues[name]]))
            with self.subTest(cue=name, stand_in=STAND_IN[name], db=round(loud - ref, 2)):
                if name == "beam_sweep":
                    own = float(np.mean([measure(x).loud for x in self.bank.cues[name]]))
                    for got in (loud, own):
                        self.assertTrue(SWEEP_UNDER_DB[0] <= ref - got <= SWEEP_UNDER_DB[1], f"{got - ref:+.2f} dB")
                elif name == "weapon_empty":
                    self.assertTrue(CLICK_UNDER_DB[0] <= ref - loud <= CLICK_UNDER_DB[1], f"{loud - ref:+.2f} dB")
                else:
                    self.assertLessEqual(abs(loud - ref), LOUDNESS_DB)

    def test_the_pulse_is_a_deep_heavy_shove_that_opens_out(self):
        pulse = self.bank.cues["weapon_pulse"][0]
        mono = pulse.astype(float).mean(axis=1)
        power = np.abs(np.fft.rfft(mono)) ** 2
        self.assertGreater(float(power[np.fft.rfftfreq(mono.size, 1.0 / SAMPLE_RATE) < 200.0].sum() / power.sum()),
                           PULSE_DEEP, "deep: the push, not the rush, carries it")
        self.assertLess(measure(pulse).centroid, measure(self.bank.cues["hit"][0]).centroid, "lower than the hit")
        for other in ("hit", "shot"):
            with self.subTest(than=other):
                x = self.bank.cues[other][0]
                self.assertGreater(measure(pulse).body, measure(x).body + PULSE_HEAVIER_DB, "heavier")
                self.assertGreater(pulse.shape[0], 3 * x.shape[0], "and no chirp")
        a, b = (int(s * SAMPLE_RATE) for s in PULSE_WIDE)
        self.assertLess(_correlation(_above(pulse[a:b, 0], 700.0), _above(pulse[a:b, 1], 700.0)), 0.5)
        diff = pulse[:, 0].astype(float) - pulse[:, 1].astype(float)          # the push is the same both sides
        power = np.abs(np.fft.rfft(diff)) ** 2
        freqs = np.fft.rfftfreq(diff.size, 1.0 / SAMPLE_RATE)
        self.assertLess(float(power[freqs < 120.0].sum() / power.sum()), 0.02)

    def test_the_lance_holds_as_long_as_the_lance_and_is_not_the_pulsar(self):
        self.assertEqual(LANCE_HOLD, lance.TIME)
        x = self.bank.cues["weapon_lance"][0]
        held = [_db(x, s, s + 0.1) for s in np.arange(0.05, lance.TIME - 0.1 + 1e-9, 0.1)]
        held.append(_db(x, lance.TIME - 0.05, lance.TIME))                    # up to the lance's last moment
        self.assertLess(max(held) - min(held), LANCE_HOLDS_DB, [round(h, 1) for h in held])
        self.assertLess(_db(x, lance.TIME + 0.02, x.shape[0] / SAMPLE_RATE), min(held) - LANCE_GONE_DB)
        self.assertNotIn("weapon_lance", NOISE)                                # pure tones: no hiss, no crackle
        pulsar = set(NOTES["beam_warn"]) | set(NOTES["beam_sweep"]) | set(NOTES["beam_burn"])
        self.assertFalse(set(NOTES["weapon_lance"]) & pulsar)

    def test_the_dry_click_is_toneless(self):
        self.assertGreater(_flatness(self.bank.cues["weapon_empty"][0]), TONELESS)
        for name in ("pause", "select", "weapon_charged"):                    # notes, which the measure tells apart
            with self.subTest(note=name):
                self.assertLess(_flatness(self.bank.cues[name][0]), TONELESS)

    def test_the_tear_opens_bright_with_no_thump_falls_and_swells_low_and_long(self):
        torn, swallow = self.bank.cues["torn"], self.bank.cues["swallow"]
        self.assertGreater(min(x.shape[0] for x in torn), max(x.shape[0] for x in swallow), "longer than the swallow")
        for i, x in enumerate(torn):
            with self.subTest(variant=i):
                self.assertLess(_low_share(x, 0.0, 0.4), TORN_THUMP, "no thump at its start, as a kill has")
                opening = _centroid(x, 0.0, 0.15)
                self.assertGreater(opening, TORN_BRIGHT, "it opens bright: the rip")
                self.assertLess(_centroid(x, 0.4, 0.55), TORN_FALLS * opening, "and falls, as its stream winds in")
                at, lasts = _low_part(x)
                self.assertGreater(at, TORN_SWELL_FROM, "then the swell, as the flare lights")
                self.assertGreater(lasts, TORN_SWELL_LASTS, f"{lasts:.2f} s: a swell, not a thud")
        # The same measures tell the others apart: a kill thumps at once, the swallow opens low and its thud
        # is short, and nothing else here holds a low part as long
        for name in ("kill_small", "kill_medium", "kill_big"):
            for i, x in enumerate(self.bank.cues[name]):
                with self.subTest(cue=name, variant=i):
                    self.assertGreater(_low_share(x, 0.0, 0.4), TORN_THUMP)
                    self.assertLess(_low_part(x)[0], TORN_SWELL_FROM)
        for name in ("swallow", "kill_big", "rock_break", "player_swallowed"):
            for i, x in enumerate(self.bank.cues[name]):
                with self.subTest(cue=name, variant=i):
                    self.assertLess(_low_part(x)[1], TORN_SWELL_LASTS)
        for i, x in enumerate(swallow):
            with self.subTest(cue="swallow", variant=i):
                self.assertLess(_centroid(x, 0.0, 0.15), TORN_BRIGHT)
                self.assertGreater(_centroid(x, 0.4, 0.55), TORN_FALLS * _centroid(x, 0.0, 0.15))


class TestWiring(unittest.TestCase):
    def test_each_event_and_value_gives_its_own_cue(self):
        def cue(kind: str, value: int) -> str | None:
            return cue_for(Event(kind, 3.0, 4.0, float(value)))

        for i in range(len(upgrades.UPGRADES)):
            self.assertEqual(cue("upgrade", i), "upgrade")
        self.assertEqual(cue("boss", BOSS_ARRIVES), "boss_arrives")
        self.assertEqual(cue("boss", BOSS_FALLS), "boss_falls")
        for kind in ROCK_KINDS:
            self.assertEqual(cue("rock_break", kind), "rock_break")
        self.assertEqual(cue("beam", BEAM_WARNS), "beam_warn")
        self.assertEqual(cue("beam", BEAM_SWEEPS), "beam_sweep")
        for kind in ENEMY_KINDS + BOSS_KINDS:
            self.assertEqual(cue("beam_hit", kind), "beam_burn")
        self.assertEqual(cue("shield", SHIELD_DOWN), "shield_down")
        self.assertEqual(cue("shield", SHIELD_UP), "shield_up")
        self.assertEqual(cue("won", 0), "won")
        self.assertEqual(KILL_CUES[SHADE], "kill_shade")
        for kind in ENEMY_KINDS:          # whatever was torn, by either hole: the event doesn't say which
            self.assertEqual(cue("torn", kind), "torn")

    def test_every_cue_an_event_can_give_has_a_rule_and_samples(self):
        names = set(EVENT_CUES.values()) | {n for by_value in PHASE_CUES.values() for n in by_value.values()}
        # kill_shade is chosen by the enemy's kind (KILL_CUES), not by the event's name.
        self.assertTrue(set(EVENT_VOICES) <= names | set(KILL_CUES.values()))
        self.assertTrue(names <= set(RULES))
        self.assertTrue(names <= set(synth.CUES))

    def test_the_rules_place_or_centre_each_as_designed(self):
        for name in CENTRED:
            self.assertTrue(RULES[name].centred, name)
        for name in PLACED:
            self.assertFalse(RULES[name].centred, name)
        for name in EVENT_VOICES:
            self.assertGreater(RULES[name].gain, 0.0)
            self.assertEqual(RULES[name].delay, 0.0, f"{name} plays as its event comes")

    def test_a_boss_coming_in_swells_the_music(self):
        mixer = Mixer(tiny_bank())
        rng = np.random.default_rng(0)
        stems = {name: (0.2 * rng.uniform(-1.0, 1.0, (4800 if name in music.LOOPS else 2400, 2))).astype(np.float32)
                 for name in music.STEMS}
        mixer.deck.load({n: stems[n] for n in music.LOOPS}, {n: x for n, x in stems.items() if n not in music.LOOPS})
        cues = Cues(mixer, seed=0)
        self.assertIn("boss_arrives", SWELL_CUES)
        # As World raises it: the boss's spawn and its arrival, in one step
        cues.feed([Event("spawn", 60.0, 0.0, float(ORBITER)), Event("boss", 60.0, 0.0, float(BOSS_ARRIVES))],
                  World(seed=1), 30.0)
        mixer.mix(BLOCK)
        self.assertEqual(mixer.started["boss_arrives"], 1)
        self.assertEqual(mixer.started["swell"], 1)

    def test_the_warning_comes_from_the_beams_side_and_the_sweep_from_everywhere(self):
        mixer = Mixer(tiny_bank())
        cues = Cues(mixer, seed=0)
        world = World(seed=1)
        cues.feed([Event("beam", 60.0, 0.0, float(BEAM_WARNS))], world, 1.0, listener=(0.0, 0.0), right=(1.0, 0.0))
        mixer.mix(BLOCK)
        warn = [v for v in mixer.voices if v.name == "beam_warn"]
        self.assertEqual(len(warn), 1)
        self.assertGreater(warn[0].right, warn[0].left, "from the east, where the beam comes in")
        cues.feed([Event("beam", 60.0, 0.0, float(BEAM_SWEEPS))], world, 3.0, listener=(0.0, 0.0), right=(1.0, 0.0))
        mixer.mix(BLOCK)
        sweep = [v for v in mixer.voices if v.name == "beam_sweep"]
        self.assertEqual(len(sweep), 1)
        self.assertAlmostEqual(sweep[0].left, sweep[0].right)

    def test_a_run_of_dry_presses_never_stacks_and_charges_back_together_tick_once(self):
        click = synth.finish(TAKES["B"]["weapon_empty"](synth._rng(0, "weapon_empty", 0), 0))
        rule = RULES["weapon_empty"]
        self.assertGreaterEqual(rule.gap, click.shape[0] / SAMPLE_RATE, "each click ends before the next may start")
        bank = tiny_bank()
        bank.cues["weapon_empty"] = [click]
        mixer = Mixer(bank)
        cues = Cues(mixer, seed=0)
        world = World(seed=1)
        frame = SAMPLE_RATE // 60
        most = 0
        for f in range(60):        # a dry press every frame for a second, as fast as World can raise them
            cues.feed([Event("weapon", 0.0, 0.0, float(WEAPON_EMPTY))], world, f / 60.0)
            mixer.mix(frame)
            most = max(most, sum(v.name == "weapon_empty" for v in mixer.voices))
        self.assertEqual(most, 1)
        self.assertEqual(mixer.cuts, 0)
        self.assertTrue(0.5 / rule.gap <= mixer.started["weapon_empty"] <= 1.0 / rule.gap + 1.0, "still clicking")
        # Two charges back in one step, and a third a frame later (a swallow can do it): one tick
        cues.feed([Event("weapon", 0.0, 0.0, float(WEAPON_CHARGED))] * 2, world, 2.0)
        cues.feed([Event("weapon", 0.0, 0.0, float(WEAPON_CHARGED))], world, 2.0 + 1.0 / 60.0)
        mixer.mix(frame)
        self.assertEqual(mixer.started["weapon_charged"], 1)
        # A quiet tick: the quietest of the four, and under a menu's (its stand-in, about as loud in the bank)
        four = ("weapon_pulse", "weapon_lance", "weapon_charged", "weapon_empty")
        self.assertEqual(min(four, key=lambda n: RULES[n].gain), "weapon_charged")
        self.assertLess(RULES["weapon_charged"].gain, RULES["select"].gain)

    def test_a_close_pass_tearing_several_plays_each_but_only_so_many_ring(self):
        rule = RULES["torn"]
        self.assertGreater(rule.gain, RULES["swallow"].gain, "it outranks the swallow")
        bank = tiny_bank()
        bank.cues["torn"] = [synth.finish(TAKES["B"]["torn"](synth._rng(0, "torn", v), v)) for v in range(3)]
        mixer = Mixer(bank)
        cues = Cues(mixer, seed=0)
        world = World(seed=1)
        kinds = ENEMY_KINDS[:3]
        # Several torn in one step: they play as one, a little louder than one alone
        cues.feed([Event("torn", 10.0, 0.0, float(k), 150) for k in kinds], world, 1.0)
        mixer.mix(BLOCK)
        self.assertEqual(mixer.started["torn"], rule.per_frame)
        group = max(v.left for v in mixer.voices if v.name == "torn")
        # Then one every 0.2 s as the pass goes on, each far longer than that: each is heard as it comes,
        # and the oldest gives way past the cap
        step = int(0.2 * SAMPLE_RATE)
        most = 0
        for k in range(1, 11):
            cues.feed([Event("torn", 10.0, 0.0, float(kinds[0]), 150)], world, 1.0 + 0.2 * k)
            mixer.mix(step)
            most = max(most, sum(v.name == "torn" and not v.cut for v in mixer.voices))
        self.assertGreater(0.2, rule.gap)
        self.assertEqual(mixer.started["torn"], rule.per_frame + 10)
        self.assertEqual(most, rule.voices)
        self.assertLess(rule.voices, bank.cues["torn"][0].shape[0] / step, "the cap holds them under how many overlap")
        alone = max(v.left for v in mixer.voices if v.name == "torn" and not v.cut)
        self.assertGreater(group, alone, "the group's one is louder")


if __name__ == "__main__":
    unittest.main()
