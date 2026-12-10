"""Crisper takes of the cues, for the owner to compare with today's.

Today's cues in synth.py are take A. This module makes two more of the gun, the hit and the three
kill explosions, and (for B only) merges in from voices.py the other sixteen cues and the events'
own voices (voices.EVENT_VOICES: phase 3's seven, the Shade's three, the win, the second
weapon's four and the tides' tear):
- B, crisp: today's sound, cleaner and brighter. A sharper first few milliseconds, more top end,
  less of the 200-600 Hz mud, and a body that ends sooner. The whole bank is voiced this way.
- C, crisper: bolder, and only for the gun, the hit and the kills. A hard snap at the very start,
  a brighter and tighter body, and kicks that punch instead of boom.
Each maker has the same signature as synth.py's, (rng, variant) -> samples, and the same number
of variants (synth.CUES). TAKES maps take -> cue name -> maker. A take that doesn't list a cue
leaves take A's maker in the bank.

How each take differs is set in the tables below, one row per take, so B and C can be read side
by side. measure() turns a finished cue into the numbers used to judge "crisp": attack, brightness,
mud, body, tail and loudness; render() and average() give them for every take of a cue, averaged
over its variants. tools/ab_takes.py prints them and the tests check them.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np

from . import synth
from .synth import (SAMPLE_RATE, Rng, band, buzz, decay, glide, noise, place, press, seconds, sine,
                    snap, tail, unit)
from .voices import EVENT_VOICES, VOICES

# ------------------------------------------------------------ the gun: a falling chirp with a tick on top
@dataclass(frozen=True)
class Gun:
    length: float        # s, the whole sound (A: 0.10)
    top: float           # Hz the chirp starts at, before the variant's pitch (A: 1700)
    bottom: float        # Hz it settles toward (A: 520)
    fall: float          # s, the chirp's pitch is a factor of e closer to `bottom` every `fall` (A: 0.022)
    tau: float           # s, the body dies by a factor of e this often (A: 0.028)
    rise: float          # s, the body's rise (A: 0.001)
    under: float         # level of the rounded square an octave below; weight, but its harmonics are the mud (A: 0.3)
    edge: float          # level of a rounded square at the chirp's own pitch: bright harmonics (A: 0)
    sheen: float         # level of a sine an octave above the chirp, dying twice as fast (A: 0)
    tick: float          # level (RMS, against the body's ~0.5) of the noise tick at the start (A: 0.12)
    tick_band: tuple[float, float]   # Hz the tick spans (A: 2500-7000)
    tick_rise: float     # s, the tick's and the strike's rise; about finish()'s fade-in, so the fade doesn't swallow them (A: 0.0005)
    tick_tau: float      # s, the tick's decay (A: 0.004)
    strike: float        # extra level of the body in its first few ms, an accent that sharpens the onset (A: 0)
    strike_tau: float    # s, how fast the accent dies away
    punch: float         # level of a short low knock under the start: weight without mud (A: 0)
    drive: float         # soft clipping of the whole sound: denser and louder for its peak (A: 0, none)


GUN: dict[str, Gun] = {
    "B": Gun(length=0.085, top=1800.0, bottom=560.0, fall=0.020, tau=0.024, rise=0.0005,
             under=0.14, edge=0.10, sheen=0.16, tick=0.6, tick_band=(3000.0, 10000.0), tick_rise=0.002,
             tick_tau=0.002, strike=0.0, strike_tau=0.002, punch=0.0, drive=0.8),
    "C": Gun(length=0.070, top=2400.0, bottom=700.0, fall=0.014, tau=0.015, rise=0.0003,
             under=0.0, edge=0.30, sheen=0.30, tick=1.2, tick_band=(4000.0, 12000.0), tick_rise=0.002,
             tick_tau=0.002, strike=0.0, strike_tau=0.002, punch=0.35, drive=2.0),
}
GUN_PITCH = (0.92, 0.96, 1.0, 1.04, 1.08)     # the five variants, as today
PUNCH = (260.0, 110.0, 0.008, 0.010)          # the knock: from Hz, to Hz, glide s, decay s


# ------------------------------------------------------------ the hit: a short metallic ring
@dataclass(frozen=True)
class Ring:
    length: float        # s, the whole sound (A: 0.08)
    pitch: float         # Hz of the ring's lowest partial (A: 2300)
    partials: tuple[tuple[float, float], ...]   # (multiple of pitch, level) (A: 1, 1.47, 2.09, 2.56)
    tau: float           # s, the lowest partial's decay; higher ones die sooner (A: 0.02)
    tick: float          # level of the noise tick at the start (A: 0.15)
    tick_band: tuple[float, float]   # Hz (A: 3000-9000)
    tick_rise: float     # s, the tick's and the strike's rise (A: 0.0003)
    tick_tau: float      # s (A: 0.003)
    strike: float        # extra level of the ring in its first few ms, an accent that sharpens the onset (A: 0)
    strike_tau: float    # s, how fast the accent dies away
    knock: float        # level of a short buzzing knock, the shot landing on something solid; `floor` cuts its lowest part, so mostly its harmonics are heard (A: 0)
    drive: float         # soft clipping of the whole sound (A: 0, none)
    floor: float         # Hz; everything below is cut after the clipping, whose difference tones would land in the mud (A: none)


RING: dict[str, Ring] = {
    "B": Ring(length=0.07, pitch=2400.0, partials=((1.0, 1.0), (1.47, 0.6), (2.09, 0.5), (2.56, 0.35), (3.3, 0.25)),
              tau=0.015, tick=0.30, tick_band=(3500.0, 11000.0), tick_rise=0.002, tick_tau=0.002, strike=1.0,
              strike_tau=0.002, knock=0.0, drive=1.5, floor=1200.0),
    "C": Ring(length=0.06, pitch=2700.0, partials=((1.0, 1.0), (1.47, 0.7), (2.09, 0.55), (2.56, 0.4), (3.3, 0.25)),
              tau=0.010, tick=0.8, tick_band=(4500.0, 13000.0), tick_rise=0.002, tick_tau=0.0015, strike=1.0,
              strike_tau=0.002, knock=0.25, drive=2.5, floor=1200.0),
}
RING_PITCH = (0.94, 1.0, 1.07)
KNOCK = (1400.0, 700.0, 0.006, 0.007)          # the hit's knock: from Hz, to Hz, glide s, decay s


# ------------------------------------------------------------ the explosions
@dataclass(frozen=True)
class Blast:
    """Today's explosion (synth.explosion) has noise in three bands (low, mid, high) and a falling
    thump. A take scales each part of a cue's own settings, so one row serves all three kills."""
    rise: float          # s, every band's rise (A: 0.002)
    levels: tuple[float, float, float]   # x the low, mid and high bands' levels (A: 1, 1, 1)
    taus: tuple[float, float, float]     # x their decays (A: 1, 1, 1)
    mud: float           # what is left of 200-600 Hz in the noise, as a gain (A: 1)
    thump: float         # level of the falling thump, against the low band's RMS of 1 (A: 1.3)
    thump_rise: float    # s, the thump's rise (A: 0.003)
    thump_from: float    # x the thump's starting pitch: higher is a punchier kick (A: 1)
    thump_fall: float    # x how long its pitch takes to fall (A: 1)
    thump_tau: float     # x its decay (A: 1)
    thump_drive: float   # its roundness; more drive, more harmonics for small speakers (A: 1.5)
    crack: float         # peak of the bright snap at the very start, against the rest of the blast's peak (A: 0)
    crack_rise: float    # s, the snap's rise: about as long as finish()'s fade-in, so it is at full strength as soon as the cue can be heard
    crack_tau: float     # s, the snap's decay
    air: float           # level of a top band, 6-14 kHz, that fizzes briefly (A: 0)
    air_tau: float       # x the high band's decay, for the air
    crackle: float       # x the debris clicks (A: 1)
    crackle_band: tuple[float, float]    # Hz the clicks span (A: 1500-7000)
    drive: float         # soft clipping of the whole blast (A: 0, none)


BLAST: dict[str, Blast] = {
    "B": Blast(rise=0.001, levels=(0.8, 0.85, 1.5), taus=(0.85, 0.8, 1.0), mud=0.55, thump=1.8,
               thump_rise=0.0015, thump_from=1.15, thump_fall=0.85, thump_tau=0.9, thump_drive=1.5,
               crack=0.8, crack_rise=0.002, crack_tau=0.004, air=0.35, air_tau=0.8, crackle=1.2,
               crackle_band=(2000.0, 9000.0), drive=1.5),
    "C": Blast(rise=0.0004, levels=(0.7, 0.7, 2.0), taus=(0.7, 0.6, 1.0), mud=0.35, thump=2.0,
               thump_rise=0.0005, thump_from=1.5, thump_fall=0.6, thump_tau=0.8, thump_drive=2.0,
               crack=1.2, crack_rise=0.002, crack_tau=0.004, air=0.6, air_tau=0.8, crackle=1.5,
               crackle_band=(2500.0, 11000.0), drive=2.5),
}
MUD = (200.0, 600.0)          # Hz, the band B and C turn down
AIR = (6000.0, 14000.0)       # Hz, the top band B and C add
CRACK = (1800.0, 12000.0)     # Hz, the explosions' snap
KILL_PITCH = (1.0, 0.9, 1.1)  # the thump's pitch in each variant, as today

# ------------------------------------------------------------ the numbers that judge a take
ENV_WINDOW = 0.001            # s, the RMS window of the envelope
ATTACK_SHARE = 0.9            # attack: the time to this share of the envelope's peak
TAIL_DB = 30.0                # tail: the last time the envelope is within this many dB of its peak
BRIGHT_FROM = 3000.0          # Hz, "top end" starts here
BODY = (100.0, 250.0)         # Hz, the weight an explosion needs to thump


# ------------------------------------------------------------ the makers
def _gun(style: Gun, rng: Rng, v: int) -> np.ndarray:
    p = GUN_PITCH[v]
    t = seconds(style.length)
    f = glide(style.top * p, style.bottom * p, t, style.fall)
    body = (0.7 * sine(f) + style.under * buzz(0.5 * f, 2.0) + style.edge * buzz(f, 2.5)) * decay(t, style.tau, style.rise)
    body = body + style.sheen * sine(2.0 * f) * decay(t, 0.5 * style.tau, style.rise)
    body = body * (1.0 + style.strike * decay(t, style.strike_tau, style.tick_rise))
    x = body + style.tick * snap(rng, t, *style.tick_band) * decay(t, style.tick_tau, style.tick_rise)
    if style.punch > 0.0:
        f0, f1, fall, tau = PUNCH
        x = x + style.punch * sine(glide(f0 * p, f1 * p, t, fall)) * decay(t, tau, 0.0003)
    return press(x, style.drive) * tail(t, 0.01)


def _ring(style: Ring, rng: Rng, v: int) -> np.ndarray:
    f = style.pitch * RING_PITCH[v]
    t = seconds(style.length)
    ring = sum(a * np.sin(2.0 * np.pi * k * f * t) * decay(t, style.tau / k ** 0.5, 0.0003)
               for k, a in style.partials)
    ring = ring * (1.0 + style.strike * decay(t, style.strike_tau, style.tick_rise))
    x = ring + style.tick * snap(rng, t, *style.tick_band) * decay(t, style.tick_tau, style.tick_rise)
    if style.knock > 0.0:
        f0, f1, fall, tau = KNOCK
        x = x + style.knock * buzz(glide(f0, f1, t, fall), 1.5) * decay(t, tau, 0.0003)
    x = press(x, style.drive)
    x = x - band(x, 0.5, style.floor)        # from 0.5 Hz, so the mask is whole at 0 Hz and takes the DC too
    return x * tail(t, 0.01)


def _thump(style: Blast, duration: float, f0: float, f1: float, tau: float) -> np.ndarray:
    """synth.thump, with the take's rise, pitch, fall and drive."""
    t = seconds(duration)
    f = glide(f0 * style.thump_from, f1, t, 0.6 * tau * style.thump_fall)
    return buzz(f, style.thump_drive) * decay(t, tau * style.thump_tau, style.thump_rise) * tail(t, 0.05)


def _blast(style: Blast, rng: Rng, duration: float, low: tuple[float, float], low_tau: float,
           bands: tuple[tuple[float, float, float, float], ...], crackle: float = 0.0) -> np.ndarray:
    """synth.explosion, voiced by the take: the same bands and thump, with less mud, a snap at the
    start, a fizz of air on top and brighter debris."""
    t = seconds(duration)
    src = noise(rng, t)
    src = src - (1.0 - style.mud) * band(src, *MUD)
    x = np.zeros(t.size)
    for (lo, hi, level, tau), k, s in zip(bands, style.levels, style.taus):
        x += k * level * unit(band(src, lo, hi)) * decay(t, s * tau, style.rise)
    top = bands[-1][3]
    x += style.air * unit(band(src, *AIR)) * decay(t, style.air_tau * top, style.rise)
    x += style.thump * _thump(style, duration, low[0], low[1], low_tau)
    loudest = float(np.max(np.abs(x)))
    if crackle > 0.0:
        clicks = (rng.random(t.size) < 0.0015) * rng.choice((-1.0, 1.0), t.size)
        clicks = band(clicks, *style.crackle_band) * decay(t, 0.35 * duration, 0.02)
        x += style.crackle * crackle * 0.5 * loudest * clicks / max(float(np.max(np.abs(clicks))), 1e-9)
    x += style.crack * loudest * snap(rng, t, *CRACK) * decay(t, style.crack_tau, style.crack_rise)
    return x * tail(t, 0.05)


def _kill_small(style: Blast, rng: Rng, v: int) -> np.ndarray:
    p = KILL_PITCH[v]
    return press(_blast(style, rng, 0.5, (170.0 * p, 60.0 * p), 0.09,
                        ((60, 400, 1.0, 0.14), (400, 1800, 0.8, 0.07), (1800, 8000, 0.5, 0.025))), style.drive)


def _kill_medium(style: Blast, rng: Rng, v: int) -> np.ndarray:
    p = KILL_PITCH[v]
    return press(_blast(style, rng, 0.85, (140.0 * p, 45.0 * p), 0.13,
                        ((50, 350, 1.0, 0.25), (350, 1600, 0.8, 0.12), (1600, 8000, 0.45, 0.04)), crackle=0.8),
                 style.drive)


def _kill_big(style: Blast, rng: Rng, v: int) -> np.ndarray:
    """A brute: a long blast, and a second one just after (pressed together, so the second
    doesn't stack up louder than the first's snap)."""
    p = KILL_PITCH[v]
    x = _blast(style, rng, 1.9, (110.0 * p, 32.0 * p), 0.28,
               ((35, 300, 1.2, 0.6), (300, 1400, 0.8, 0.28), (1400, 7000, 0.4, 0.08)), crackle=1.0)
    second = _blast(style, rng, 1.0, (90.0 * p, 35.0 * p), 0.2,
                    ((40, 300, 1.0, 0.35), (300, 1500, 0.7, 0.15), (1500, 7000, 0.35, 0.05)))
    return press(place(x, second, 0.2, 0.7), style.drive)


def _maker(fn: Callable, style) -> Callable[[Rng, int], np.ndarray]:
    def make(rng: Rng, v: int) -> np.ndarray:
        return fn(style, rng, v)
    make.__name__ = fn.__name__.lstrip("_")
    return make


def _combat(take: str) -> dict[str, Callable[[Rng, int], np.ndarray]]:
    return {"shot": _maker(_gun, GUN[take]),
            "hit": _maker(_ring, RING[take]),
            "kill_small": _maker(_kill_small, BLAST[take]),
            "kill_medium": _maker(_kill_medium, BLAST[take]),
            "kill_big": _maker(_kill_big, BLAST[take])}


TAKES: dict[str, dict[str, Callable[[Rng, int], np.ndarray]]] = {
    "B": {**_combat("B"), **VOICES, **EVENT_VOICES},
    "C": _combat("C"),
}


# ------------------------------------------------------------ measuring a take
@dataclass(frozen=True)
class Numbers:
    attack: float        # s from the start to ATTACK_SHARE of the envelope's peak
    centroid: float      # Hz, the spectrum's centre of mass (by power)
    bright: float        # share of the energy above BRIGHT_FROM
    mud: float           # share of the energy in MUD
    body: float          # dBFS, RMS of the BODY band
    tail: float          # s from the start to the last moment within TAIL_DB of the envelope's peak
    loud: float          # dBFS, RMS


def envelope(x: np.ndarray) -> np.ndarray:
    """The RMS of x over a centred ENV_WINDOW, at every sample."""
    w = max(1, int(round(ENV_WINDOW * SAMPLE_RATE)))
    return np.sqrt(np.convolve(np.asarray(x, dtype=float) ** 2, np.ones(w) / w, mode="same"))


def _power(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Per-sample power and the rfft power of a mono cue, or of the two sides of a stereo one.

    A mono cue copied onto both sides gives the same two arrays as the mono cue. Stereo power is
    the mean of the sides, which is the RMS of the two of them."""
    if x.ndim == 1:
        return x * x, np.abs(np.fft.rfft(x)) ** 2
    power_t = 0.5 * (x[:, 0] * x[:, 0] + x[:, 1] * x[:, 1])
    spectrum = 0.5 * (np.abs(np.fft.rfft(x[:, 0])) ** 2 + np.abs(np.fft.rfft(x[:, 1])) ** 2)
    return power_t, spectrum


def measure(x: np.ndarray, length: int | None = None) -> Numbers:
    """The numbers for a finished cue, mono or stereo (samples, 2).

    length: the RMS is taken over this many samples from the start. A shorter cue is padded with
    silence, so it isn't counted louder for being shorter. A longer one is heard only for that
    opening, so a reverb tail doesn't make it look quieter."""
    x = np.asarray(x, dtype=float)
    power_t, power = _power(x)
    size = power_t.size
    w = max(1, int(round(ENV_WINDOW * SAMPLE_RATE)))
    e = np.sqrt(np.convolve(power_t, np.ones(w) / w, mode="same"))
    peak = float(e.max())
    attack = int(np.argmax(e >= ATTACK_SHARE * peak)) / SAMPLE_RATE
    within = np.nonzero(e >= peak * 10.0 ** (-TAIL_DB / 20.0))[0]
    end = (int(within[-1]) + 1) / SAMPLE_RATE
    f = np.fft.rfftfreq(size, 1.0 / SAMPLE_RATE)
    total = float(power.sum())
    n = max(size, length or 0)
    body = float(power[(f >= BODY[0]) & (f < BODY[1])].sum())
    # Parseval: a band's mean power in time is its share of the spectrum's power, over n samples
    body_rms = np.sqrt(2.0 * body / (size * n))
    if length and 0 < length < size:
        heard, denom = float(np.sum(power_t[:length])), length
    else:
        heard, denom = float(np.sum(power_t)), n
    return Numbers(attack=attack,
                   centroid=float((f * power).sum() / total),
                   bright=float(power[f >= BRIGHT_FROM].sum() / total),
                   mud=float(power[(f >= MUD[0]) & (f < MUD[1])].sum() / total),
                   body=float(20.0 * np.log10(max(body_rms, 1e-12))),
                   tail=end,
                   loud=float(20.0 * np.log10(max(np.sqrt(heard / denom), 1e-12))))


def render(name: str, seed: int = 0) -> dict[str, list[np.ndarray]]:
    """Take ("A", and "B" or "C" when that take has the cue) -> a cue's variants, finished as the
    game finishes them, each from the generator the game's bank would give it."""
    makers = {"A": synth.CUES[name].make}
    for take, table in TAKES.items():
        if name in table:
            makers[take] = table[name]
    return {take: [synth.finish(make(synth._rng(seed, name, v), v)) for v in range(synth.CUES[name].variants)]
            for take, make in makers.items()}


def average(takes: dict[str, list[np.ndarray]]) -> dict[str, Numbers]:
    """Take -> its numbers, each the mean over the variants. Loudness and body are over A's
    length, so a shorter take isn't counted louder for being shorter, and a tail isn't counted
    quieter for being long."""
    lengths = [x.shape[0] for x in takes["A"]]
    out = {}
    for take, variants in takes.items():
        ns = [measure(x, n) for x, n in zip(variants, lengths)]
        out[take] = Numbers(**{f: float(np.mean([getattr(m, f) for m in ns])) for f in Numbers.__dataclass_fields__})
    return out
