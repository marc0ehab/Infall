"""Every sound in the game, made from numbers when the game starts: there are no sound files.

A cue is a short float32 array at SAMPLE_RATE: mono, or stereo as (samples, 2) where a sound
needs width (the mixer plays both). Each is built from a few parts:
- Oscillators whose pitch glides. The phase is the running sum of the frequency, so the pitch
  can move while the sound plays without a jump.
- Noise shaped in the frequency domain: an FFT, a mask that keeps one band, and back. An
  explosion is noise split into bands that die away at different speeds, the highs first,
  which is how a closing low-pass filter sounds.
- Envelopes: a short rise, then a fall by a factor of e every tau seconds.
- A short raised-cosine fade at each end, so every cue starts and ends at exactly zero and
  never clicks.

The beds (the hole's hum and the engine) are loops written straight into the frequency domain,
using only whole-number bins of the loop's length, so their end runs into their start without
a seam.

bank(seed) makes all of it. The same seed always gives the same samples. The bank holds take
TAKE of every cue takes.py remakes: B, the user's pick on 07-12-2026 ("all B"). B's shot, hit
and kills are voiced in takes.py; its other sixteen cues, and phase 3's seven events, are voiced
in voices.py. The seven have no take A of their own: CUES gives each the maker of the cue that
played for it before. Take C remakes only the five. Take A, this module's own, stays for
tools/ab_takes.py.
"""
from __future__ import annotations

import zlib
from dataclasses import dataclass
from typing import Callable

import numpy as np

SAMPLE_RATE = 48_000
PEAK = 0.9             # every cue is scaled to this peak; the cue layer sets how loud each one plays
EDGE = 0.003           # seconds of fade at each end of a cue
TAKE = "B"             # the take of the shot, the hit and the kills that the game plays (takes.py)
Rng = np.random.Generator


# ------------------------------------------------------------ building blocks
def seconds(duration: float) -> np.ndarray:
    """The times of the samples of a sound this long."""
    return np.arange(int(round(duration * SAMPLE_RATE))) / SAMPLE_RATE


def midi(note: float) -> float:
    """A note's frequency in Hz (69 is A4 at 440 Hz; 60 is middle C)."""
    return 440.0 * 2.0 ** ((note - 69.0) / 12.0)


def smoothstep(a: float, b: float, x) -> np.ndarray:
    s = np.clip((np.asarray(x, dtype=float) - a) / (b - a), 0.0, 1.0)
    return s * s * (3.0 - 2.0 * s)


def phase(freq: np.ndarray) -> np.ndarray:
    """An oscillator's phase (radians) when its frequency follows freq (Hz, one value per sample)."""
    return 2.0 * np.pi * np.concatenate(([0.0], np.cumsum(freq[:-1]))) / SAMPLE_RATE


def glide(f0: float, f1: float, t: np.ndarray, tau: float) -> np.ndarray:
    """A pitch that starts at f0 and settles toward f1, a factor of e closer every tau seconds."""
    return f1 + (f0 - f1) * np.exp(-t / tau)


def sweep(f0: float, f1: float, t: np.ndarray, length: float, power: float = 1.0) -> np.ndarray:
    """A pitch that moves from f0 to f1 over `length` seconds at an even musical pace, then stays.
    power > 1 makes it start slowly and speed up."""
    s = np.clip(t / length, 0.0, 1.0) ** power
    return f0 * (f1 / f0) ** s


def sine(freq: np.ndarray) -> np.ndarray:
    return np.sin(phase(freq))


def buzz(freq: np.ndarray, drive: float = 3.0) -> np.ndarray:
    """A rounded square wave: a sine pushed through tanh. More drive, more edge."""
    return np.tanh(drive * np.sin(phase(freq))) / np.tanh(drive)


def saw(freq: np.ndarray, most: int = 40) -> np.ndarray:
    """A sawtooth with no aliasing: its harmonics at 1/k each, up to the highest that stays below
    half the sample rate at the sound's highest pitch."""
    p = phase(freq)
    n = max(1, min(most, int(0.45 * SAMPLE_RATE / float(np.max(freq)))))
    return sum(np.sin(k * p) / k for k in range(1, n + 1)) * (2.0 / np.pi)


def noise(rng: Rng, t: np.ndarray) -> np.ndarray:
    return rng.standard_normal(t.size)


def band(x: np.ndarray, lo: float, hi: float, soft: float = 0.25) -> np.ndarray:
    """x keeping only the frequencies from lo to hi Hz. The mask's edges are smooth over `soft`
    octaves either side, so the band doesn't ring."""
    octave = np.log2(np.maximum(np.fft.rfftfreq(x.size, 1.0 / SAMPLE_RATE), 1.0))
    mask = smoothstep(np.log2(lo) - soft, np.log2(lo) + soft, octave)
    mask *= 1.0 - smoothstep(np.log2(hi) - soft, np.log2(hi) + soft, octave)
    return np.fft.irfft(np.fft.rfft(x) * mask, x.size)


def unit(x: np.ndarray) -> np.ndarray:
    """x scaled to an RMS of 1, so parts can be mixed by how loud they are."""
    rms = float(np.sqrt(np.mean(x * x)))
    return x / rms if rms > 0.0 else x


SNAP_DRIVE = 3.0          # tanh drive of a tick: rounds noise peaks, so a tick can be loud without one spike setting the cue's peak


def snap(rng: Rng, t: np.ndarray, lo: float, hi: float) -> np.ndarray:
    """Noise from lo to hi Hz, its peaks rounded off by tanh: about as loud as plain noise of the
    same band, but it never spikes past 1."""
    return np.tanh(SNAP_DRIVE * unit(band(noise(rng, t), lo, hi))) / np.tanh(SNAP_DRIVE)


def press(x: np.ndarray, drive: float) -> np.ndarray:
    """Soft clipping: the loud parts bent toward the peak, so the sound is denser for the same
    peak. drive 0 leaves x alone."""
    if drive <= 0.0:
        return x
    return np.tanh(drive * x / max(float(np.max(np.abs(x))), 1e-12)) / np.tanh(drive)


def decay(t: np.ndarray, tau: float, attack: float = 0.002) -> np.ndarray:
    """Rises over `attack` seconds, then falls by a factor of e every tau seconds. It is 0 at
    t = 0, so a part that starts later (t moved and clipped at 0) starts without a click."""
    rise = np.clip(t / attack, 0.0, 1.0) if attack > 0.0 else 1.0
    return rise * np.exp(-np.maximum(t - attack, 0.0) / tau)


def swell(t: np.ndarray, attack: float, hold: float, release: float) -> np.ndarray:
    """Rises smoothly over `attack`, holds, then falls smoothly over `release` (seconds)."""
    return smoothstep(0.0, attack, t) * (1.0 - smoothstep(attack + hold, attack + hold + release, t))


def tail(t: np.ndarray, length: float = 0.03) -> np.ndarray:
    """1, then a smooth fall to 0 over the last `length` seconds of t. A part that ends inside a
    cue (a note, a thump) still rings when its array runs out; this makes it end quietly instead
    of with a click."""
    end = t[-1] + 1.0 / SAMPLE_RATE
    return 1.0 - smoothstep(end - length, end, t)


def place(out: np.ndarray, x: np.ndarray, at: float, gain: float = 1.0) -> np.ndarray:
    """Add x into out, starting `at` seconds in (anything past out's end is dropped)."""
    i = int(round(at * SAMPLE_RATE))
    n = max(0, min(x.size, out.size - i))
    out[i:i + n] += gain * x[:n]
    return out


def finish(x: np.ndarray, peak: float = PEAK) -> np.ndarray:
    """Scale to `peak`, fade both ends to exactly zero, and store as float32.

    Mono stays mono, and that path is the one this module has always used. Stereo (samples, 2)
    is scaled by one factor for both sides, and both ends of both sides fade."""
    x = np.asarray(x, dtype=float)
    if x.ndim == 1:
        x = x * (peak / max(float(np.max(np.abs(x))), 1e-12))
        e = max(2, min(int(EDGE * SAMPLE_RATE), x.size // 4))
        ramp = 0.5 - 0.5 * np.cos(np.pi * np.arange(e) / e)     # starts at exactly 0
        x[:e] *= ramp
        x[-e:] *= ramp[::-1]
        return x.astype(np.float32)
    x = x * (peak / max(float(np.max(np.abs(x))), 1e-12))
    e = max(2, min(int(EDGE * SAMPLE_RATE), x.shape[0] // 4))
    ramp = 0.5 - 0.5 * np.cos(np.pi * np.arange(e) / e)
    x[:e] *= ramp[:, None]
    x[-e:] *= ramp[::-1, None]
    return x.astype(np.float32)


# ------------------------------------------------------------ instruments
SOFT = ((1, 1.0), (2, 0.45), (3, 0.2), (4, 0.1))
BRIGHT = ((1, 1.0), (2, 0.6), (3, 0.4), (4, 0.25), (5, 0.15), (6, 0.08))
BELL = ((1.0, 1.0), (2.0, 0.35), (2.76, 0.3), (5.4, 0.12), (8.93, 0.05))   # a struck metal bar's partials


def pluck(freq: float, duration: float, tau: float, partials=SOFT) -> np.ndarray:
    """A plucked or struck note: partials (multiple of freq, level) that start together, the
    higher ones dying sooner."""
    t = seconds(duration)
    return sum(a * np.sin(2.0 * np.pi * k * freq * t) * decay(t, tau / k ** 0.7, 0.002) for k, a in partials) * tail(t)


def pad(freq: float, duration: float, attack: float, release: float, rng: Rng, harmonics: int = 6,
        detune: float = 0.004) -> np.ndarray:
    """A soft held note: three slightly detuned copies of a gentle sawtooth, slowly beating."""
    t = seconds(duration)
    x = np.zeros(t.size)
    for d in (-detune, 0.0, detune):
        for k in range(1, harmonics + 1):
            x += np.sin(2.0 * np.pi * k * freq * (1.0 + d) * t + rng.uniform(0.0, 2.0 * np.pi)) / k ** 1.4
    return x * swell(t, attack, max(0.0, duration - attack - release), release)


def brass(freq: float, duration: float, rng: Rng) -> np.ndarray:
    """A horn-like note: bright as it starts, mellower as it holds (the higher harmonics fade first)."""
    t = seconds(duration)
    bright = 0.3 + 0.7 * np.exp(-t / 0.18)
    x = np.zeros(t.size)
    for d in (-0.003, 0.0, 0.003):
        for k in range(1, 13):
            if k * freq > 0.45 * SAMPLE_RATE:
                break
            x += bright ** (k - 1) * np.sin(2.0 * np.pi * k * freq * (1.0 + d) * t + rng.uniform(0.0, 2.0 * np.pi)) / k
    return x * swell(t, 0.03, max(0.0, duration - 0.25), 0.22)


def thump(duration: float, f0: float, f1: float, tau: float) -> np.ndarray:
    """A low hit whose pitch drops. The rounded square adds harmonics, so small speakers that
    can't play the fundamental still let it through."""
    t = seconds(duration)
    return buzz(glide(f0, f1, t, 0.6 * tau), 1.5) * decay(t, tau, 0.003) * tail(t, 0.05)


def explosion(rng: Rng, duration: float, low: tuple[float, float], low_tau: float,
              bands: tuple[tuple[float, float, float, float], ...], crackle: float = 0.0) -> np.ndarray:
    """A blast: noise in bands (lo Hz, hi Hz, level, tau) that die away at different speeds, a
    falling low thump (from, to Hz), and, if crackle > 0, scattered clicks of debris."""
    t = seconds(duration)
    src = noise(rng, t)
    x = np.zeros(t.size)
    for lo, hi, level, tau in bands:
        x += level * unit(band(src, lo, hi)) * decay(t, tau, 0.002)
    x += 1.3 * thump(duration, low[0], low[1], low_tau)
    if crackle > 0.0:
        clicks = (rng.random(t.size) < 0.0015) * rng.choice((-1.0, 1.0), t.size)
        clicks = band(clicks, 1500.0, 7000.0) * decay(t, 0.35 * duration, 0.02)
        x += crackle * 0.5 * float(np.max(np.abs(x))) * clicks / max(float(np.max(np.abs(clicks))), 1e-9)
    return x * tail(t, 0.05)


def falling(rng: Rng, duration: float, f0: float, f1: float, orbit0: float, orbit1: float,
            thud: float) -> np.ndarray:
    """Something falling into the hole, as it would sound from outside. Its pitch sinks, slowly at
    first and then fast, and it fades out: redshift and dimming. It circles faster as it falls
    (the wobble speeds up), and the hole closes over it with a low thud."""
    t = seconds(duration)
    s = t / duration
    f = f0 * (f1 / f0) ** (s ** 1.7)
    wobble = 0.5 + 0.5 * np.sin(phase(orbit0 * (orbit1 / orbit0) ** s))
    tone = 0.6 * sine(f) + 0.3 * sine(2.003 * f) + 0.25 * buzz(0.5 * f, 2.5)
    level = smoothstep(0.0, 0.12, s) * (1.0 - smoothstep(0.6, 0.95, s))
    air = smoothstep(0.0, 0.5, s) * (1.0 - smoothstep(0.7, 0.95, s))
    x = tone * (0.45 + 0.55 * wobble) * level + 0.3 * unit(band(noise(rng, t), 250.0, 2500.0)) * air * (0.6 + 0.4 * wobble)
    out = place(np.zeros(seconds(duration + 0.25).size), x, 0.0)      # room for the thud to ring out
    return place(out, thump(0.55, 95.0, 38.0, 0.15), 0.78 * duration, thud)


def whoosh_down(rng: Rng, duration: float, top: float = 6000.0, bottom: float = 150.0, steps: int = 8) -> np.ndarray:
    """Noise whose pitch falls: a few bands, each sounding in turn from the top down."""
    t = seconds(duration)
    src = noise(rng, t)
    edges = np.geomspace(top, bottom, steps + 1)
    x = np.zeros(t.size)
    for i in range(steps):
        centre = (i + 0.5) / steps * duration
        reach = 1.5 * duration / steps
        x += unit(band(src, edges[i + 1], edges[i])) * np.clip(1.0 - np.abs(t - centre) / reach, 0.0, 1.0) ** 2
    return x * swell(t, 0.02, duration - 0.2, 0.18)


def blips(notes: tuple[int, ...]) -> np.ndarray:
    out = np.zeros(seconds(0.16).size)
    for i, n in enumerate(notes):
        place(out, pluck(midi(n), 0.08, 0.03, ((1, 1.0), (2, 0.2))), 0.065 * i)
    return out


# ------------------------------------------------------------ the cues (rng, variant) -> samples
def shot(rng: Rng, v: int) -> np.ndarray:
    """The player's gun: a quick falling chirp with a click on top. Five pitches, so a stream of
    shots doesn't sound like one sample repeated."""
    p = (0.92, 0.96, 1.0, 1.04, 1.08)[v]
    t = seconds(0.10)
    f = glide(1700.0 * p, 520.0 * p, t, 0.022)
    body = (0.7 * sine(f) + 0.3 * buzz(0.5 * f, 2.0)) * decay(t, 0.028, 0.001)
    return body + 0.12 * unit(band(noise(rng, t), 2500.0, 7000.0)) * decay(t, 0.004, 0.0005)


def hit(rng: Rng, v: int) -> np.ndarray:
    """A shot striking an enemy: a short metallic ring."""
    f = 2300.0 * (0.94, 1.0, 1.07)[v]
    t = seconds(0.08)
    ring = sum(a * np.sin(2.0 * np.pi * k * f * t) * decay(t, 0.02 / k ** 0.5, 0.0005)
               for k, a in ((1.0, 1.0), (1.47, 0.6), (2.09, 0.4), (2.56, 0.25)))
    return ring + 0.15 * unit(band(noise(rng, t), 3000.0, 9000.0)) * decay(t, 0.003, 0.0003)


def kill_small(rng: Rng, v: int) -> np.ndarray:
    p = (1.0, 0.9, 1.1)[v]
    return explosion(rng, 0.5, (170.0 * p, 60.0 * p), 0.09,
                     ((60, 400, 1.0, 0.14), (400, 1800, 0.8, 0.07), (1800, 8000, 0.5, 0.025)))


def kill_medium(rng: Rng, v: int) -> np.ndarray:
    p = (1.0, 0.9, 1.1)[v]
    return explosion(rng, 0.85, (140.0 * p, 45.0 * p), 0.13,
                     ((50, 350, 1.0, 0.25), (350, 1600, 0.8, 0.12), (1600, 8000, 0.45, 0.04)), crackle=0.8)


def kill_big(rng: Rng, v: int) -> np.ndarray:
    """A brute: a long blast, and a second one just after."""
    p = (1.0, 0.9, 1.1)[v]
    x = explosion(rng, 1.9, (110.0 * p, 32.0 * p), 0.28,
                  ((35, 300, 1.2, 0.6), (300, 1400, 0.8, 0.28), (1400, 7000, 0.4, 0.08)), crackle=1.0)
    second = explosion(rng, 1.0, (90.0 * p, 35.0 * p), 0.2,
                       ((40, 300, 1.0, 0.35), (300, 1500, 0.7, 0.15), (1500, 7000, 0.35, 0.05)))
    return place(x, second, 0.2, 0.7)


def swallow(rng: Rng, v: int) -> np.ndarray:
    p = (1.0, 0.92, 1.09)[v]
    return falling(rng, 1.4, 640.0 * p, 70.0 * p, 3.0, 22.0, 0.9)


def spawn(rng: Rng, v: int) -> np.ndarray:
    """An enemy warping in: a rising, wavering tone with a little shimmer."""
    p = (1.0, 1.12)[v]
    t = seconds(0.55)
    f = sweep(240.0 * p, 1250.0 * p, t, 0.45) * (1.0 + 0.012 * np.sin(2.0 * np.pi * 7.0 * t))
    tone = 0.6 * sine(f) + 0.25 * sine(1.5 * f) + 0.15 * sine(2.01 * f)
    return (tone + 0.15 * unit(band(noise(rng, t), 3000.0, 9000.0))) * swell(t, 0.36, 0.05, 0.13)


def enemy_shot(rng: Rng, v: int) -> np.ndarray:
    """An enemy's slug: lower and buzzier than the player's shot, so the two are easy to tell apart."""
    p = (0.94, 1.0, 1.07)[v]
    t = seconds(0.17)
    f = glide(950.0 * p, 230.0 * p, t, 0.045)
    zap = buzz(f, 4.0) * (0.75 + 0.25 * np.sin(2.0 * np.pi * 75.0 * t)) * decay(t, 0.05, 0.002)
    return zap + 0.3 * sine(2.0 * f) * decay(t, 0.02, 0.001)


def player_hit(rng: Rng, v: int) -> np.ndarray:
    """The ship is damaged: a distorted crunch and a short alarm chirp."""
    t = seconds(0.5)
    grit = 0.5 * unit(band(noise(rng, t), 200.0, 2500.0)) * decay(t, 0.06, 0.001)
    crunch = np.tanh(3.0 * (buzz(glide(170.0, 70.0, t, 0.12), 3.0) + grit)) * decay(t, 0.14, 0.002)
    return crunch + 0.45 * sine(glide(1500.0, 900.0, t, 0.05)) * decay(t, 0.07, 0.002)


def player_died(rng: Rng, v: int) -> np.ndarray:
    """The ship blows up: the biggest blast, and the ship's power winding down under it."""
    x = explosion(rng, 2.6, (120.0, 30.0), 0.35,
                  ((35, 300, 1.3, 0.8), (300, 1500, 0.9, 0.35), (1500, 8000, 0.5, 0.1)), crackle=1.0)
    t = seconds(2.6)
    down = saw(sweep(420.0, 35.0, t, 1.6), most=24) * decay(t, 0.6, 0.01)
    return x + 0.35 * float(np.max(np.abs(x))) * down


def player_swallowed(rng: Rng, v: int) -> np.ndarray:
    return falling(rng, 2.8, 900.0, 40.0, 2.0, 30.0, 1.4)


def respawn(rng: Rng, v: int) -> np.ndarray:
    out = np.zeros(seconds(0.75).size)
    for i, n in enumerate((60, 64, 67, 72)):
        place(out, pluck(midi(n), 0.5, 0.18), 0.055 * i, 1.0 - 0.1 * i)
    return out


def extra_life(rng: Rng, v: int) -> np.ndarray:
    out = np.zeros(seconds(1.0).size)
    for i, n in enumerate((72, 76, 79, 84)):
        place(out, pluck(midi(n), 0.6, 0.3, BRIGHT), 0.075 * i)
    return place(out, pluck(midi(96), 0.4, 0.2, BELL), 0.3, 0.3)


def wave_start(rng: Rng, v: int) -> np.ndarray:
    """A two-note horn call, a fourth up, with a low hit under each note."""
    out = np.zeros(seconds(1.2).size)
    place(out, brass(midi(57), 0.36, rng), 0.0)
    place(out, brass(midi(62), 0.8, rng), 0.3)
    place(out, brass(midi(69), 0.8, rng), 0.3, 0.5)
    for at in (0.0, 0.3):
        place(out, thump(0.4, 110.0, 50.0, 0.12), at, 1.2)
    return out


def wave_clear(rng: Rng, v: int) -> np.ndarray:
    out = np.zeros(seconds(1.7).size)
    for i, n in enumerate((67, 71, 74, 79)):
        place(out, pluck(midi(n), 1.2, 0.5, BELL), 0.1 * i)
    return out


def hole_grows(rng: Rng, v: int) -> np.ndarray:
    """A deep swell that sinks a little in pitch, with a rumble and a slow groan on top."""
    t = seconds(3.2)
    sub = sine(sweep(55.0, 41.0, t, 3.0)) + 0.5 * sine(sweep(82.5, 61.5, t, 3.0))
    body = 0.35 * sine(sweep(220.0, 164.0, t, 3.0)) + 0.2 * sine(sweep(330.0, 246.0, t, 3.0))
    rumble = 0.6 * unit(band(noise(rng, t), 40.0, 400.0))
    groan = 0.3 * unit(band(noise(rng, t), 300.0, 900.0)) * (0.5 + 0.5 * np.sin(2.0 * np.pi * 3.0 * t))
    return (sub + body + rumble + groan) * swell(t, 1.0, 0.9, 1.3)


def game_over(rng: Rng, v: int) -> np.ndarray:
    """Three notes falling into a minor chord, over a low A."""
    out = np.zeros(seconds(3.4).size)
    for i, n in enumerate((64, 60, 57)):
        place(out, pad(midi(n), 3.4 - 0.45 * i, 0.08, 1.4, rng), 0.45 * i, 0.8)
    return place(out, pad(midi(45), 2.4, 0.3, 1.4, rng), 0.9, 0.6)


def start(rng: Rng, v: int) -> np.ndarray:
    """A run starts: a bright chord, the title's letters falling into the hole, a thud as they land."""
    out = np.zeros(seconds(1.8).size)
    for n in (57, 64, 69, 73):
        place(out, pluck(midi(n), 1.2, 0.35, BRIGHT), 0.0, 0.5)
    place(out, whoosh_down(rng, 1.5), 0.05, 0.35)
    return place(out, thump(0.6, 90.0, 40.0, 0.2), 1.15, 1.2)


def pause(rng: Rng, v: int) -> np.ndarray:
    return blips((81, 76))


def resume(rng: Rng, v: int) -> np.ndarray:
    return blips((76, 81))


def select(rng: Rng, v: int) -> np.ndarray:
    """A choice changed on the title's menu: one short, soft blip."""
    return pluck(midi(84), 0.09, 0.025, ((1, 1.0), (2, 0.15)))


# ------------------------------------------------------------ the beds: seamless loops
def loop(rng: Rng, length: float, partials: tuple[tuple[float, float], ...],
         noise_band: tuple[float, float, float]) -> np.ndarray:
    """A loop made in the frequency domain: sines (Hz, level), each moved to the nearest of the
    loop's own bins (multiples of 1/length Hz), plus a band of noise (lo, hi, RMS level) with
    random phases. Every part repeats a whole number of times, so the loop has no seam."""
    n = int(round(length * SAMPLE_RATE))
    spec = np.zeros(n // 2 + 1, dtype=complex)
    for f, a in partials:
        spec[int(round(f * length))] += a * n / 2.0 * np.exp(1j * rng.uniform(0.0, 2.0 * np.pi))
    lo, hi, level = noise_band
    octave = np.log2(np.maximum(np.fft.rfftfreq(n, 1.0 / SAMPLE_RATE), 1.0))
    shape = smoothstep(np.log2(lo) - 0.3, np.log2(lo) + 0.3, octave)
    shape *= 1.0 - smoothstep(np.log2(hi) - 0.3, np.log2(hi) + 0.3, octave)
    hiss = np.fft.irfft(shape * (rng.standard_normal(shape.size) + 1j * rng.standard_normal(shape.size)), n)
    x = np.fft.irfft(spec, n) + level * unit(hiss)
    return (x * (0.8 / float(np.max(np.abs(x))))).astype(np.float32)


def drone(rng: Rng) -> np.ndarray:
    """The hole's hum: a low A with its harmonics, pairs of them a fraction of a hertz apart so
    they beat slowly, over a breath of low noise. Higher harmonics carry it on small speakers."""
    return loop(rng, 4.0, ((55.0, 1.0), (55.25, 0.7), (110.0, 0.55), (110.75, 0.35), (165.0, 0.3),
                           (220.25, 0.22), (275.0, 0.12), (330.5, 0.08)), (60.0, 420.0, 0.25))


def engine(rng: Rng) -> np.ndarray:
    """The ship's thrust: a rush of noise over a low hum."""
    return loop(rng, 2.0, ((95.0, 0.5), (190.0, 0.3), (285.5, 0.15)), (300.0, 3000.0, 1.0))


# ------------------------------------------------------------ the bank
@dataclass(frozen=True)
class Cue:
    make: Callable[[Rng, int], np.ndarray]
    variants: int = 1


CUES: dict[str, Cue] = {
    "shot": Cue(shot, 5),
    "hit": Cue(hit, 3),
    "kill_small": Cue(kill_small, 3),
    "kill_medium": Cue(kill_medium, 3),
    "kill_big": Cue(kill_big, 2),
    "swallow": Cue(swallow, 3),
    "spawn": Cue(spawn, 2),
    "enemy_shot": Cue(enemy_shot, 3),
    "player_hit": Cue(player_hit),
    "player_died": Cue(player_died),
    "player_swallowed": Cue(player_swallowed),
    "respawn": Cue(respawn),
    "extra_life": Cue(extra_life),
    "wave_start": Cue(wave_start),
    "wave_clear": Cue(wave_clear),
    "hole_grows": Cue(hole_grows),
    "game_over": Cue(game_over),
    "start": Cue(start),
    "pause": Cue(pause),
    "resume": Cue(resume),
    "select": Cue(select),
    # Phase 3's events. Take B is voices.py's; take A is the cue that played for the event before
    # it had a voice of its own, so bank(take="A") still builds and sounds as it did.
    "upgrade": Cue(extra_life),
    "boss_arrives": Cue(wave_start),
    "boss_falls": Cue(wave_start),
    "rock_break": Cue(kill_small, 3),
    "beam_warn": Cue(spawn),
    "beam_sweep": Cue(spawn),
    "beam_burn": Cue(hit, 3),
    # The Shade's shield, its death and the campaign's win were silent. Take A is the cue nearest
    # in the job, so bank(take="A") still builds from a voice the game already had:
    # the shield burning off is the beam's burn, whose take A is the hit;
    # the shield coming back is the pause's short falling close;
    # the win is the wave-clear chime that already marks a clear;
    # the Shade's kill played kill_big.
    "shield_down": Cue(hit),
    "shield_up": Cue(pause),
    "won": Cue(wave_clear),
    "kill_shade": Cue(kill_big),
    # The second weapon's four (phase 4, step 1): take A keeps the seams' stand-ins, the cue nearest
    # in the job; take B voices each in voices.EVENT_VOICES:
    # the pulse's burst is a small blast; the lance is the rising tone the beam's stand-ins were;
    # a charge coming back is the menu's short blip; the dry click is the pause's falling close.
    "weapon_pulse": Cue(kill_small),
    "weapon_lance": Cue(spawn),
    "weapon_charged": Cue(select),
    "weapon_empty": Cue(pause),
    # The tides' tear (phase 4, step 2): take A is the swallow it played until it had a voice of its own, with
    # the swallow's three variants; take B voices it in voices.EVENT_VOICES.
    "torn": Cue(swallow, 3),
}
BEDS: dict[str, Callable[[Rng], np.ndarray]] = {"drone": drone, "engine": engine}


@dataclass
class Bank:
    cues: dict[str, list[np.ndarray]]    # name -> its variants
    beds: dict[str, np.ndarray]          # name -> a seamless loop


def _rng(seed: int, name: str, variant: int) -> Rng:
    """Each cue's own generator, so adding or changing one cue leaves the others' samples alone."""
    return np.random.default_rng([seed, zlib.crc32(name.encode()), variant])


def bank(seed: int = 0, take: str = TAKE) -> Bank:
    """Every cue and bed. take "A" is this module's cues. "B" or "C" replaces a cue when takes.py
    has a maker for it: B remakes every cue, C the shot, the hit and the three kills."""
    makers = {name: cue.make for name, cue in CUES.items()}
    if take != "A":
        from .takes import TAKES               # here, not at the top: takes.py imports this module
        makers.update(TAKES[take])
    cues = {name: [finish(makers[name](_rng(seed, name, v), v)) for v in range(cue.variants)]
            for name, cue in CUES.items()}
    beds = {name: make(_rng(seed, name, 0)) for name, make in BEDS.items()}
    return Bank(cues, beds)
