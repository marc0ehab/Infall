"""Take B of the sixteen cues that synth.py still speaks in take A's voice, and the voices of
phase 3's seven events (EVENT_VOICES: an upgrade taken, a boss coming in or beaten, a rock
breaking, the pulsar's beam warning, sweeping and burning), which until then played other cues.
The Shade's shield, the Shade burning away and the campaign's win are voiced here too, and so
are phase 4's second weapon's four: the pulse, the lance, a charge coming back and the dry click,
and the tides' tear (torn), which played the swallow until then.

The shot, the hit and the three kills are voiced in takes.py. These follow the same idea: a
sharper start, more top end, less of the 200-600 Hz mud, and a body that ends sooner. Small
sounds stay dry and mono. The big moments, and a short room on the wave-clear chime, the
extra life and the upgrade, are stereo: a tail made here, different on each side, highs dying
before the lows, with little energy below 120 Hz in the wet part. The beam's sweep is stereo
without a room: each side has noise of its own.

The music is in D and a cue can land on any bar, so every pitched cue uses the D minor
pentatonic (C, D, F, G, A), the hum's scale (cues.SCALE). NOTES is the MIDI notes each cue
uses. There is no E, B, B flat or C sharp.
"""
from __future__ import annotations

import numpy as np

from .synth import (SAMPLE_RATE, Rng, band, decay, glide, midi, noise, phase, place, press,
                    seconds, sine, smoothstep, snap, sweep, swell, tail, unit, whoosh_down)

# How many seconds of reverb follow the dry sound. Absent: the cue stays dry (mono, or the sweep's
# own two sides). The big moments, the six and a boss coming in or beaten, are 2 to 4 s; the
# chime, the extra life and the upgrade get a short room.
EXTRA: dict[str, float] = {
    "player_died": 3.0,
    "player_swallowed": 2.8,
    "wave_start": 3.0,
    "hole_grows": 2.6,
    "game_over": 2.5,
    "start": 2.6,
    "wave_clear": 0.85,
    "extra_life": 0.75,
    "boss_arrives": 3.4,
    "boss_falls": 3.0,
    "upgrade": 0.7,
    "won": 0.95,             # a short room, a little past the wave-clear chime it plays with
}
# Cues whose samples change with the generator. The others are pure tones.
NOISE = frozenset({
    "swallow", "spawn", "enemy_shot", "player_hit", "player_died", "player_swallowed",
    "extra_life", "wave_start", "wave_clear", "hole_grows", "game_over", "start",
    "upgrade", "boss_arrives", "boss_falls", "rock_break", "beam_warn", "beam_sweep", "beam_burn",
    "shield_down", "won", "kill_shade",
    "weapon_pulse", "weapon_charged", "weapon_empty",
    "torn",
})

# MIDI notes actually used. A glide lists both ends; variants are all in the one tuple.
SWALLOW = ((69, 38), (67, 38), (72, 38))          # A4, G4 or C5, down to D2
SPAWN = ((65, 81), (67, 86))                      # F4->A5, G4->D6
ENEMY = ((77, 55), (79, 53), (81, 57))            # F5->G3, G5->F3, A5->A3
RESPAWN = (62, 65, 69, 74)                        # D4 F4 A4 D5
LIFE = (74, 77, 81, 86, 93)                       # D5 F5 A5 D6, and an A6 bell
WAVE_START = (57, 62, 69, 45, 33)                 # A3 D4 A4, and the knocks A2->A1
WAVE_CLEAR = (62, 69, 74, 81)                     # D4 A4 D5 A5
HOLE = (38, 36, 45, 43, 81, 79, 86)               # D2->C2, A2->G2, A5->G5, D6
GAME_OVER = (69, 65, 62, 50, 45)                  # A4 F4 D4, pedal D3 and A2
START = (62, 69, 74, 81, 38, 26)                  # D4 A4 D5 A5, thud D2->D1
PAUSE = (81, 77)                                  # A5 down to F5
RESUME = (77, 81)                                 # F5 up to A5
SELECT = (86,)                                    # D6
ALARM = (81, 74, 86, 50, 38)                      # A5->D5, a D6 beep, crunch D3->D2
SWALLOWED = (81, 26, 38)                          # A5 down to D1, thud on D
DIED = (69, 38, 45, 33, 26)                       # wind-down A4->D2, subs A2->A1 and D1
# Phase 3's events
POWER = (74, 86, 93, 98)                          # upgrade: a zip D5->D6 that lands on D6 A6 D7
ARRIVAL = (33, 38, 45, 50, 57, 26)                # boss_arrives: A1->D2 under D2->A2, answered by D3 A3; knock D2->D1
VICTORY = (98, 96, 93, 91, 89, 86, 62, 69, 74, 38)    # boss_falls: D7 C7 A6 G6 F6 D6 falling, then D4 A4 D5 on D2
ROCK = (77, 79, 81)                               # rock_break: the stone's knock, F5, G5 or A5
TICKS = (86, 89, 91, 93)                          # beam_warn: the pulsar's ticks climb D6 F6 G6 A6
SEAR = (93, 98)                                   # beam_sweep: the beam's tone, A6 up to D7 and back
BURN = (93,)                                      # beam_burn: a trace of the beam's A6
CATCH = (93, 98)                                  # shield_down: the beam's A6 flicked up to D7
CLOSE = (50, 45, 38)                              # shield_up: D3 down to A2, and the latch on D2
WON_LINE = (74, 77, 81, 86)                       # won: D5 F5 A5 D6, rising; the resolve reuses D5 A5 D6
BURN_AWAY = (93, 86, 81, 74)                      # kill_shade: the beam's A6 falling away to D5
# Phase 4's second weapon
SHOVE = (50, 33)                                  # weapon_pulse: the push, D3 falling to A1
GLASS = (96, 103, 108)                            # weapon_lance: C7 G7 C8 held, the strike on C7; none of the
                                                  # pulsar's notes (TICKS, SEAR, BURN)
READY = (91, 96)                                  # weapon_charged: G6 flicked up to C7
LATCH = (103,)                                    # weapon_empty: the clicks' knock, G7, damped too fast to be a note
# Phase 4's tear
TORN = ((69, 62, 74), (67, 60, 72), (72, 65, 77))  # torn: each variant's note, pulled into the fifth under it and the
                                                  # fourth over it, an octave apart: A4 to D4 and D5, G4 to C4 and C5,
                                                  # C5 to F4 and F5. The stream's comb winds down from the lower one
FLARE = (38, 45)                                  # torn: the swell as the flare lights, D2 and A2; the stream winds
                                                  # down to its D2

NOTES: dict[str, tuple[int, ...]] = {
    "swallow": tuple(n for pair in SWALLOW for n in pair),
    "spawn": tuple(n for pair in SPAWN for n in pair),
    "enemy_shot": tuple(n for pair in ENEMY for n in pair),
    "player_hit": ALARM,
    "player_died": DIED,
    "player_swallowed": SWALLOWED,
    "respawn": RESPAWN,
    "extra_life": LIFE,
    "wave_start": WAVE_START,
    "wave_clear": WAVE_CLEAR,
    "hole_grows": HOLE,
    "game_over": GAME_OVER,
    "start": START,
    "pause": PAUSE,
    "resume": RESUME,
    "select": SELECT,
    "upgrade": POWER,
    "boss_arrives": ARRIVAL,
    "boss_falls": VICTORY,
    "rock_break": ROCK,
    "beam_warn": TICKS,
    "beam_sweep": SEAR,
    "beam_burn": BURN,
    "shield_down": CATCH,
    "shield_up": CLOSE,
    "won": WON_LINE,
    "kill_shade": BURN_AWAY,
    "weapon_pulse": SHOVE,
    "weapon_lance": GLASS,
    "weapon_charged": READY,
    "weapon_empty": LATCH,
    "torn": tuple(n for notes in TORN for n in notes) + FLARE,
}

# The room: (lo Hz, hi Hz, level, seconds to fall by a factor of e). The bottom band starts
# above 120 Hz, the middle of the mud is left thin, and the top dies first. The decays are
# long so a 2-4 s tail is still up at the end; widen() shortens them for the smaller rooms.
ROOM = (
    (150.0, 380.0, 0.42, 2.40),
    (700.0, 2400.0, 0.85, 1.35),
    (2400.0, 11000.0, 0.50, 0.40),
)
PRE_DELAY = 0.018
ROOM_FADE = 0.22

# The second weapon's four (phase 4): the numbers that set how each one sounds. Times in seconds.
# weapon_pulse: a deep push and a rush of air that falls away and opens out to both sides
PULSE_LENGTH = 0.55          # the whole shove; the rush has died away by its end
PULSE_PUSH_TAU = 0.07        # the push dies by a factor of e this often
PULSE_PUSH_FALL = 0.04       # s: its pitch comes a factor of e closer to A1 this often
PULSE_PUSH_RISE = 0.003      # the push's rise: about finish()'s fade-in, so the fade doesn't swallow it
PULSE_EDGE = 0.3             # how open the push is as it starts (blare()), so small speakers hear it land...
PULSE_EDGE_TAU = 0.02        # ...closing to a plain sine this fast
PULSE_TICK = 0.16            # the bright tick on the press, against the push's peak
PULSE_RUSH = 0.8             # the rush's peak, against the push's: under it, so the push carries the shove
PULSE_RUSH_FROM = 7000.0     # Hz: the rush starts bright...
PULSE_RUSH_TO = 1200.0       # ...and falls to here as it goes, above the mud and the music's organ and choir
PULSE_RUSH_BANDS = 5         # bands of noise between the two, sounding in turn from the top down
PULSE_RUSH_SPAN = 0.3        # s the bands take to fall
PULSE_RUSH_REACH = 1.5       # each band sounds this many of the steps between turns either side of its own
PULSE_RUSH_SOFT = 0.25       # octaves over which each band's edges fade
PULSE_RUSH_TAU = 0.12        # the rush dies by a factor of e this often
PULSE_RUSH_RISE = 0.012      # the rush's rise
PULSE_OPEN = (0.015, 0.15)   # s: the rush is one sound in the middle until the first, and one each side by the second
PULSE_FADE = 0.03            # s of fade at its end
# weapon_lance: a held fifth, high and glassy, for as long as the lance lasts
LANCE_HOLD = 0.4             # s the lance lasts (sim/lance.py TIME): the beam holds this long
LANCE_LET_GO = 0.025         # s either side of LANCE_HOLD over which the beam goes: half gone as the lance ends
LANCE_END = 0.45             # s, the whole cue
LANCE_LEVELS = (0.8, 1.0, 0.35)  # each of GLASS's notes held at this level, C7 G7 and C8: over the gun's
                             # chirp and the music's choir, where a fight leaves room
LANCE_STRUCK = 96            # MIDI: the glass is struck on C7
LANCE_TWIN = 0.3             # each held note has a twin this loud, a few Hz above it, so the light shimmers
LANCE_BEATS = (6.0, 9.0)     # Hz the twin sits above the lowest held note and the highest: quicker at the top
LANCE_BODY = 0.9             # the held beam's peak, against the strike's
LANCE_SAG = 0.2              # the share of the beam's level it loses by LANCE_HOLD
LANCE_RISE = 0.004           # s the beam takes to speak
LANCE_STRIKE = ((1.0, 1.0, 0.035), (2.76, 0.35, 0.018), (5.4, 0.12, 0.009))    # the glass struck on C7 as it
                             # leaves the nose: (multiple of the note, level, seconds to fall by a factor of e)
LANCE_STRIKE_RISE = 0.002    # s the strike takes to rise
LANCE_FADE = 0.02            # s of fade at its end, after the beam has let go
# weapon_charged: a short quiet tick
CHARGE_LENGTH = 0.09         # the whole tick
CHARGE_FLICK = 0.005         # s for the pitch to flick most of the way up, G6 to C7
CHARGE_TAU = 0.022           # it dies by a factor of e this often
CHARGE_RISE = 0.002          # its rise
CHARGE_OCTAVE = 0.3          # the octave above, against the note
CHARGE_TICK = 0.12           # the bright tick at its start, against its peak...
CHARGE_TICK_BAND = (6000.0, 12000.0)    # ...in this band, Hz
CHARGE_PRESS = 1.2           # soft clipping: a denser tick for its peak
CHARGE_FADE = 0.008          # s of fade at its end
# weapon_empty: two dry clicks, the press and the catch coming back
CLICK_LENGTH = 0.065         # the whole sound
CLICKS = ((0.003, 1.0, 1500.0, 6500.0, 0.0022),     # (at s, level, band's low Hz, high Hz, s to fall by a
          (0.030, 0.55, 1000.0, 4500.0, 0.0028))    # factor of e); the first just past finish()'s fade-in
CLICK_RISE = 0.0004          # s each click takes to rise: a snap
CLICK_KNOCK = 0.5            # the knock under each click, against the click's noise
CLICK_KNOCK_TAU = 0.0015     # s it takes to fall by a factor of e: a colour, gone before it can be a note
CLICK_PRESS = 2.0            # soft clipping
CLICK_FADE = 0.006           # s of fade at its end

# The tides' tear (phase 4): the numbers that set how an enemy torn apart sounds. Times in seconds.
TORN_LENGTH = 1.8            # the whole sound: longer than the swallow's 1.42, as the tear outranks it
TORN_LEAD = 0.25             # its opening, the tear itself: the pull and the swell are levelled against the rip here
# the pull: TORN's note pulled into two that part, as the body is stretched
TORN_PULL = 0.5              # the pull's own length
TORN_PULL_TIME = 0.12        # the two take this long to part...
TORN_PULL_POWER = 0.6        # ...quickly at first (sweep()'s power)
TORN_PULL_TAUS = (0.15, 0.08)    # the lower and the upper die by a factor of e this often: the upper is flung off
TORN_PULL_RISE = 0.003       # their rise
TORN_PULL_OCTAVE = 0.25      # each one's octave, against it
TORN_PULL_TURN = 0.25        # of a turn: where the upper one's phase starts, so the two don't meet in one spike
TORN_PULL_FADE = 0.03        # s of fade at the pull's end
TORN_PULL_DB = -3.0          # the pull's RMS over TORN_LEAD, against the rip's
# the rip and its stream: grains of noise that come slower and slower, falling from bright to dull
TORN_STREAM = 0.9            # the rip and its stream (43200 samples, a quick length for the FFT)
TORN_RIP_RATE = (160.0, 12.0)    # grains a second as it tears, and at the end: the tear stretches out...
TORN_RIP_SPAN = 0.8          # ...over this long, evenly in octaves
TORN_RIP_JITTER = 0.35       # each grain moved by up to this share of the spacing, so it tears rather than buzzes
TORN_GRAIN = 0.0012          # a grain's noise dies by a factor of e this often...
TORN_GRAIN_SPAN = 5.0        # ...and it lasts this many of those, by when it is under 1% of its start
TORN_GRAIN_LEVELS = (0.4, 1.0)   # each grain's level, drawn between these: the tear catches unevenly
TORN_GRIT = 1.5              # tanh drive on the grains at an RMS of 1: no one grain can set the cue's peak
TORN_BREATH = 0.3            # the stream's steady noise under the grains, against them (RMS)
TORN_STREAM_TAU = 0.7        # the rip and its stream die by a factor of e this often...
TORN_STREAM_RISE = 0.003     # ...after this rise
TORN_STREAM_FADE = 0.08      # s of fade at the stream's end
TORN_FALL = (6000.0, 700.0)  # Hz: the stream's band falls from the first to the second...
TORN_FALL_BANDS = 4          # ...in bands that sound in turn from the top down...
TORN_FALL_SPAN = 0.8         # ...over this long; the comb's pitch falls over it too
TORN_FALL_REACH = 1.5        # each band sounds this many of the steps between turns either side of its own
TORN_FALL_SOFT = 0.3         # octaves over which each band's edges fade
TORN_COMB = 0.7              # the stream winds: it is heard with this much of itself a period of the comb's pitch
                             # later (and this squared two periods later); that pitch winds down from the pull's
                             # lower note to FLARE's D2, as the stream winds into the hole
# the swell: FLARE's open fifth as the flare lights, opening as it swells
TORN_SWELL_LEVELS = (1.0, 0.6)   # D2 and A2
TORN_SWELL_AT = 0.4          # it starts as the stream nears the disk's edge...
TORN_SWELL_RISE = 0.35       # ...rises to its loudest over this...
TORN_SWELL_TAU = 0.45        # ...then dies by a factor of e this often
TORN_SWELL_BRIGHT = (0.08, 0.22)  # blare()'s brightness at rest and at its loudest
TORN_SWELL_DB = -4.0         # its RMS over TORN_SWELL_WINDOW round its loudest, against the rip's over TORN_LEAD:
                             # under the tear
TORN_SWELL_WINDOW = 0.2      # s
TORN_PRESS = 2.0             # soft clipping of the whole: denser for its peak, and as loud as the swallow over its length
TORN_FADE = 0.06             # s of fade at its end


# ------------------------------------------------------------ shared parts
def thin(x: np.ndarray, amount: float) -> np.ndarray:
    """Turn down 200-600 Hz. amount 0 leaves x alone; 1 removes that band."""
    if amount <= 0.0:
        return x
    return x - amount * band(x, 200.0, 600.0, soft=0.22)


def lean(x: np.ndarray, hz: float = 480.0, amount: float = 0.8) -> np.ndarray:
    """Turn down lows with a short causal smoother. A sharp start stays where it is."""
    a = float(np.exp(-2.0 * np.pi * hz / SAMPLE_RATE))
    kernel = (1.0 - a) * a ** np.arange(128)
    low = np.convolve(np.asarray(x, dtype=float), kernel)[:x.size]
    return x - amount * low


def add_tick(rng: Rng, x: np.ndarray, level: float, lo: float = 4200.0, hi: float = 10000.0) -> np.ndarray:
    """A short bright tick at the start, quieter than x's peak so it can't steal it."""
    t = seconds(x.size / SAMPLE_RATE)
    if t.size != x.size:
        t = np.arange(x.size) / SAMPLE_RATE
    tick = snap(rng, t, lo, hi) * decay(t, 0.0032, 0.0014)
    peak = max(float(np.max(np.abs(x))), 1e-9)
    tpeak = max(float(np.max(np.abs(tick))), 1e-9)
    return x + (level * peak / tpeak) * tick


def _harmonics(freq: float, t: np.ndarray, n_harm: int, roll: float, top: float, tau: float,
               attack: float, phases: np.ndarray, bright: np.ndarray | float = 1.0) -> np.ndarray:
    """Harmonics of freq summed at once. Phases are spread out, so they don't pile up into one spike."""
    ks = np.arange(1, n_harm + 1)
    ks = ks[ks * freq < top]
    if ks.size == 0:
        return np.zeros(t.size)
    if attack > 0.0:
        rise = np.minimum(t / attack, 1.0)
        fall_t = np.maximum(t - attack, 0.0)
    else:
        rise = 1.0
        fall_t = t
    amp = (ks ** -roll) * np.asarray(bright, dtype=float)
    if np.ndim(amp):
        amp = np.asarray(amp)[:ks.size]
    base = 2.0 * np.pi * freq * t
    out = np.zeros(t.size)
    # One harmonic at a time: a (samples, harmonics) array is what made the long choirs slow.
    for i, k in enumerate(ks):
        env = rise * np.exp(-fall_t * (float(k) ** 0.6) / tau)
        gain = float(amp[i]) if np.ndim(amp) else float(amp)
        out += gain * env * np.sin(base * float(k) + float(phases[i]))
    return out


def struck(freq: float, duration: float, tau: float, attack: float = 0.004,
           roll: float = 0.62, top: float = 6800.0) -> np.ndarray:
    """A struck note: harmonics up to `top` Hz, the higher ones dying sooner."""
    t = seconds(duration)
    phases = 0.55 * np.arange(1, 15)
    x = _harmonics(freq, t, 14, roll, top, tau, attack, phases)
    return x * tail(t, min(0.03, duration * 0.28))


def sub_sweep(f0: float, f1: float, duration: float, tau: float, attack: float = 0.004) -> np.ndarray:
    """A low sine that falls. No harmonics, so a note under 200 Hz doesn't spray the mud band."""
    t = seconds(duration)
    return sine(glide(f0, f1, t, 0.55 * tau)) * decay(t, tau, attack) * tail(t, min(0.05, duration * 0.3))


def horn(freq: float, duration: float, rng: Rng) -> np.ndarray:
    """A short horn: bright as it speaks, then thinner, with a quick rise."""
    t = seconds(duration)
    x = np.zeros(t.size)
    # Higher partials are already quieter, and they die sooner inside _harmonics.
    for d in (-0.003, 0.003):
        phases = rng.uniform(0.0, 2.0 * np.pi, 12)
        x += _harmonics(freq * (1.0 + d), t, 12, 0.72, 7500.0, duration, 0.001, phases)
    hold = max(0.0, duration - 0.012 - 0.1)
    return x * swell(t, 0.01, hold, 0.1) * tail(t, 0.025)


def choir(freq: float, duration: float, rng: Rng) -> np.ndarray:
    """A held note, brighter than take A's pad and without a heavy low-mid pile-up.

    One voice, not a doubled choir: the room supplies the width, and a second voice of the same
    length was most of the bank's build."""
    t = seconds(duration)
    phases = rng.uniform(0.0, 2.0 * np.pi, 5)
    x = _harmonics(freq, t, 5, 0.7, 6500.0, max(duration, 0.05), 0.002, phases)
    x *= 1.0 + 0.035 * np.sin(2.0 * np.pi * 0.65 * t)
    release = min(1.15, duration * 0.42)
    hold = max(0.0, duration - 0.04 - release)
    return x * swell(t, 0.03, hold, release)


def _fall(rng: Rng, duration: float, f0: float, f1: float, thud_at: float, thud: float,
          hold: float = 1.0) -> np.ndarray:
    """Something sinking into the hole: pitch falls, a bright haze around it, a low D at the end."""
    t = seconds(duration)
    s = t / duration
    f = f0 * (f1 / f0) ** (s ** 1.55)
    wobble = 0.5 + 0.5 * np.sin(phase(3.0 * (20.0 / 3.0) ** s))
    tone = 0.55 * sine(f) + 0.3 * sine(2.0 * f) + 0.14 * sine(4.0 * f)
    level = smoothstep(0.0, 0.045, s) * (1.0 - smoothstep(0.42, 0.88, s))
    level = level * (0.45 + 0.55 * np.exp(-t / (0.28 * duration)))
    if hold < 1.0:
        # Keep the peak, ease the sustain, so a long sink isn't louder than take A.
        level = level * (hold + (1.0 - hold) * np.exp(-t / 0.045))
    air = np.tanh(2.2 * unit(band(noise(rng, t), 2800.0, 9500.0)))
    air_env = smoothstep(0.0, 0.12, s) * (1.0 - smoothstep(0.4, 0.8, s))
    x = tone * (0.45 + 0.55 * wobble) * level + 0.1 * air * air_env * (0.65 + 0.35 * wobble)
    x = thin(x, 0.42)
    whole = seconds(duration + 0.2)
    out = np.zeros(whole.size)
    place(out, x, 0.0)
    peak = max(float(np.max(np.abs(out))), 1e-9)
    hit = sub_sweep(midi(38), midi(26), 0.4, 0.11, attack=0.003)
    hpeak = max(float(np.max(np.abs(hit))), 1e-9)
    place(out, hit * (thud * peak / hpeak), thud_at)
    return add_tick(rng, out, 0.16)


def _blast(rng: Rng, duration: float) -> np.ndarray:
    """The ship's death-blast: weight under 160 Hz, the mud band left out, a bright crack on top."""
    t = seconds(duration)
    src = noise(rng, t)
    x = np.zeros(t.size)
    for lo, hi, level, tau in ((40.0, 160.0, 1.0, 0.95), (750.0, 2400.0, 0.72, 0.28), (2400.0, 10000.0, 0.7, 0.07)):
        part = np.tanh(1.8 * unit(band(src, lo, hi)))
        x += level * part * decay(t, tau, 0.0008)
    x += 1.05 * sub_sweep(midi(45), midi(33), duration, 0.55, attack=0.0012)
    x += 0.62 * sub_sweep(midi(38), midi(26), duration, 0.7, attack=0.0012)
    peak = max(float(np.max(np.abs(x))), 1e-9)
    clicks = (rng.random(t.size) < 0.0011) * rng.choice((-1.0, 1.0), t.size)
    clicks = band(clicks, 2800.0, 9000.0) * decay(t, 0.18, 0.02)
    cmax = max(float(np.max(np.abs(clicks))), 1e-9)
    x = x + 0.22 * peak * clicks / cmax
    return x * tail(t, 0.05)


def _bands(n: int, stretch: float) -> list[tuple[np.ndarray, float, np.ndarray]]:
    """The room's bands for an impulse n samples long: (spectrum mask, level, how it dies away).
    Both sides of a room share them; only their noise differs."""
    octave = np.log2(np.maximum(np.fft.rfftfreq(n, 1.0 / SAMPLE_RATE), 1.0))
    tt = np.maximum(np.arange(n) / SAMPLE_RATE - PRE_DELAY, 0.0)
    bands = []
    for lo, hi, level, tau in ROOM:
        mask = smoothstep(np.log2(lo) - 0.16, np.log2(lo) + 0.16, octave)
        mask *= 1.0 - smoothstep(np.log2(hi) - 0.2, np.log2(hi) + 0.2, octave)
        bands.append((mask, level, np.exp(-tt / (tau * stretch))))
    return bands


def _impulse(rng: Rng, n: int, bands: list[tuple[np.ndarray, float, np.ndarray]]) -> np.ndarray:
    """One side of the room: decaying band-shaped noise, silent for a short pre-delay, zero at the end."""
    pre = min(n // 5, int(round(PRE_DELAY * SAMPLE_RATE)))
    hiss = rng.standard_normal(n)
    spec = np.fft.rfft(hiss)
    x = np.zeros(n)
    for mask, level, dying in bands:
        part = np.fft.irfft(spec * mask, n)
        rms = float(np.sqrt(np.mean(part * part)))
        if rms > 0.0:
            part /= rms
        x += level * part * dying
    x[:pre] = 0.0
    fade = min(n // 3, int(round(ROOM_FADE * SAMPLE_RATE)))
    if fade > 1:
        x[-fade:] *= 0.5 + 0.5 * np.cos(np.pi * np.linspace(0.0, 1.0, fade))
    x[-1] = 0.0
    return x


def fft_size(n: int) -> int:
    """The smallest 2^a 3^b 5^c of at least n samples. numpy's FFT is quick at these sizes, and
    padding to one is never more than a few percent, where a power of two can nearly double n."""
    best = 1 << (n - 1).bit_length()
    p5 = 1
    while p5 < best:
        p35 = p5
        while p35 < best:
            m = p35
            while m < n:
                m *= 2
            best = min(best, m)
            p35 *= 3
        p5 *= 5
    return best


CEILING_KNEE = 0.9            # share of the dry peak where the room's ceiling starts to bend the sum


def ceiling(x: np.ndarray, top: float) -> np.ndarray:
    """x with the samples above CEILING_KNEE * top bent smoothly toward top, never past it. Below
    the knee nothing changes, and the bend has no corner, so it adds no click the way a hard
    clip at top would."""
    knee = CEILING_KNEE * top
    over = np.abs(x) > knee
    if not np.any(over):
        return x
    x = np.array(x, dtype=float)
    give = top - knee
    x[over] = np.sign(x[over]) * (knee + give * np.tanh((np.abs(x[over]) - knee) / give))
    return x


def widen(rng: Rng, dry: np.ndarray, extra: float, stretch: float, wet: float = 0.34) -> np.ndarray:
    """Mono dry -> stereo (samples, 2). `extra` seconds of tail follow the dry sound.

    The sum stays under the dry peak (ceiling()), so finish() still scales from the dry attack.
    The two sides are different noise. The tail fades to zero."""
    dry = np.asarray(dry, dtype=float)
    n_dry = dry.size
    n_ir = int(round(extra * SAMPLE_RATE))
    n_out = n_dry + n_ir
    n_fft = fft_size(n_out)          # at least n_dry + n_ir - 1, so the convolution doesn't wrap
    spec = np.fft.rfft(dry, n_fft)
    bands = _bands(n_ir, stretch)
    wet_s = np.empty((n_out, 2))
    for side in range(2):
        ir = _impulse(rng, n_ir, bands)
        wet_s[:, side] = np.fft.irfft(spec * np.fft.rfft(ir, n_fft), n_fft)[:n_out]
    d_rms = float(np.sqrt(np.mean(dry * dry))) + 1e-12
    w_rms = float(np.sqrt(np.mean(wet_s[:n_dry] ** 2))) + 1e-12
    wet_s *= wet * d_rms / w_rms
    wet_s[:n_dry] += dry[:, None]
    # A linear scale would also sink the tail; bending only the loudest samples leaves the quiet
    # part of the tail where the mix level put it.
    return ceiling(wet_s, max(float(np.max(np.abs(dry))), 1e-12))


def _room(rng: Rng, dry: np.ndarray, name: str, wet: float, stretch: float | None = None) -> np.ndarray:
    stretch = EXTRA[name] / 2.2 if stretch is None else stretch
    return widen(rng, dry, EXTRA[name], stretch, wet)


def _chime(notes: tuple[int, ...], step: float, note: float, tau: float, total: float,
           falloff: float = 0.14) -> np.ndarray:
    """Rising notes, the first the loudest, so the attack stays at the start. Later notes ease in."""
    out = np.zeros(seconds(total).size)
    for i, n in enumerate(notes):
        attack = 0.0015 if i == 0 else 0.006
        place(out, struck(midi(n), note, tau, attack=attack), step * i, 1.0 - falloff * i)
    return out


# ------------------------------------------------------------ the sixteen cues
def swallow(rng: Rng, v: int) -> np.ndarray:
    """An enemy falling in: a sinking tone, a bright haze, a low D as the hole closes."""
    f0, f1 = SWALLOW[v]
    return _fall(rng, 1.22, midi(f0), midi(f1), 0.78, 0.72)


def spawn(rng: Rng, v: int) -> np.ndarray:
    """An enemy warping in: a rising waver, quicker to speak than take A, with air on top."""
    a, b = SPAWN[v]
    t = seconds(0.46)
    f = sweep(midi(a), midi(b), t, 0.32, power=0.65) * (1.0 + 0.01 * np.sin(2.0 * np.pi * 7.0 * t))
    tone = 0.52 * sine(f) + 0.3 * sine(2.0 * f) + 0.16 * sine(4.0 * f)
    air = 0.2 * unit(band(noise(rng, t), 4000.0, 10000.0))
    x = thin((tone + air) * swell(t, 0.16, 0.06, 0.16), 0.4)
    return add_tick(rng, x, 0.16) * tail(t, 0.03)


def enemy_shot(rng: Rng, v: int) -> np.ndarray:
    """An enemy slug: lower and buzzier than the player's gun, but tighter and less muddy.

    Every partial starts at its peak. A sine starts on a zero, and on these pitches that zero
    was enough to push the measured attack past take A."""
    a, b = ENEMY[v]
    t = seconds(0.16)
    f = glide(midi(a), midi(b), t, 0.026)
    ph = 2.0 * np.pi * np.cumsum(f) / SAMPLE_RATE
    buzz = np.tanh(2.4 * np.cos(ph)) / np.tanh(2.4)
    tone = (0.42 * buzz + 0.34 * np.cos(2.0 * ph) + 0.28 * np.cos(3.0 * ph)
            + 0.22 * np.cos(4.0 * ph) + 0.16 * np.cos(6.0 * ph))
    tone *= decay(t, 0.04, 0.0008)
    # finish() fades the first 3 ms, which was landing the 90% point a hair after take A.
    # Lift that part of the rise so the fade doesn't push it late, then ease the lift off over
    # 12 samples: dropping it in one was a step in the wave, and easing off by 4.5 ms made two
    # variants slower than A again. The very start stays put.
    tone *= 1.0 + 0.28 * (smoothstep(0.0016, 0.003, t) - smoothstep(0.003, 0.00325, t))
    # Cut the fall through 200-600 Hz. No crossfade: a join there was becoming the peak.
    x = press(lean(tone, hz=640.0, amount=0.82), 2.2)
    peaked = max(float(np.max(np.abs(x))), 1e-9)
    tick = snap(rng, t, 7000.0, 12000.0) * decay(t, 0.0022, 0.0009)
    tpeak = max(float(np.max(np.abs(tick))), 1e-9)
    return ceiling(x + 0.08 * peaked * tick / tpeak, peaked) * tail(t, 0.008)


def player_hit(rng: Rng, v: int) -> np.ndarray:
    """The ship is hit: a short crunch under a bright alarm that falls a fifth."""
    t = seconds(0.38)
    low = sine(glide(midi(50), midi(38), t, 0.09))
    grit = unit(band(noise(rng, t), 1200.0, 6000.0)) * decay(t, 0.04, 0.0012)
    crunch = np.tanh(2.0 * (0.65 * low + 0.5 * grit)) * decay(t, 0.07, 0.0012)
    f = glide(midi(81), midi(74), t, 0.04)
    alarm = (sine(f) + 0.55 * sine(2.0 * f) + 0.28 * sine(3.0 * f)) * decay(t, 0.085, 0.0008)
    x = 0.42 * crunch + alarm
    place(x, 0.35 * struck(midi(86), 0.12, 0.04, attack=0.0012, top=6400.0), 0.07)
    x = thin(x, 0.4)
    return press(add_tick(rng, x, 0.12), 1.6) * tail(t, 0.025)


def player_died(rng: Rng, v: int) -> np.ndarray:
    """The ship blows up, its power winding down from A4 to D2, then a long wide tail."""
    dry_n = seconds(2.35)
    x = _blast(rng, 2.35)
    f = sweep(midi(69), midi(38), dry_n, 1.25)
    env = decay(dry_n, 0.32, 0.008)
    down = (sine(f) + 0.35 * sine(2.0 * f) + 0.12 * sine(4.0 * f)) * env
    peak = max(float(np.max(np.abs(x))), 1e-9)
    dpeak = max(float(np.max(np.abs(down))), 1e-9)
    x = x + 0.28 * peak * down / dpeak
    body = press(thin(x, 0.28), 1.2)
    peak = max(float(np.max(np.abs(body))), 1e-9)
    crack = snap(rng, dry_n, 3400.0, 12000.0) * decay(dry_n, 0.0032, 0.0006)
    cpeak = max(float(np.max(np.abs(crack))), 1e-9)
    x = (body + 1.45 * peak * crack / cpeak) * tail(dry_n, 0.05)
    return _room(rng, x, "player_died", wet=0.24, stretch=1.4)


def player_swallowed(rng: Rng, v: int) -> np.ndarray:
    """The ship itself falls in: the long sink of swallow, then the room keeps it."""
    dry = _fall(rng, 2.5, midi(81), midi(26), 1.7, 0.38)
    i = int(np.argmax(np.abs(dry)))
    kept = dry[i]
    dry = dry * 0.96
    half = int(0.001 * SAMPLE_RATE)
    a = max(0, i - half)
    b = min(dry.size, i + half)
    # Put the peak back, smoothly, so the opening is a little quieter and there is no one-sample spike.
    bump = np.hanning(b - a)
    dry[a:b] += (kept - dry[i]) * bump / max(float(bump[i - a]), 1e-9)
    return _room(rng, dry * tail(np.arange(dry.size) / SAMPLE_RATE, 0.06), "player_swallowed", wet=0.14, stretch=1.45)


def respawn(rng: Rng, v: int) -> np.ndarray:
    """Back in: D minor, a fourth of bright notes, the first the strongest."""
    x = _chime(RESPAWN, 0.046, 0.42, 0.12, 0.66)
    return press(thin(x, 0.28), 1.4) * tail(seconds(0.66), 0.025)


def extra_life(rng: Rng, v: int) -> np.ndarray:
    """A life gained: the same pentatonic a register up, a high A, a short room."""
    x = _chime(LIFE[:4], 0.062, 0.4, 0.14, 0.78)
    place(x, 0.34 * struck(midi(93), 0.32, 0.09, attack=0.004, roll=0.5, top=7000.0), 0.2)
    x = press(thin(x, 0.25), 0.65) * tail(seconds(0.78), 0.03)
    return _room(rng, x, "extra_life", wet=0.34, stretch=0.7)


def wave_start(rng: Rng, v: int) -> np.ndarray:
    """A horn call, A up to D, with a low knock under each note and a long tail."""
    total = 1.02
    out = np.zeros(seconds(total).size)
    place(out, horn(midi(57), 0.3, rng), 0.0)
    place(out, horn(midi(62), 0.58, rng), 0.24)
    place(out, horn(midi(69), 0.5, rng), 0.24, 0.42)
    place(out, sub_sweep(midi(45), midi(33), 0.26, 0.07, attack=0.0015), 0.0, 0.8)
    place(out, sub_sweep(midi(45), midi(33), 0.26, 0.07, attack=0.005), 0.24, 0.7)
    out = press(thin(add_tick(rng, out, 0.2), 0.42), 0.75) * tail(seconds(total), 0.03)
    return _room(rng, out, "wave_start", wet=0.32, stretch=1.35)


def wave_clear(rng: Rng, v: int) -> np.ndarray:
    """The wave is clear: open fifths, D and A, in a short room. No B."""
    x = _chime(WAVE_CLEAR, 0.11, 1.15, 0.55, 1.55, falloff=0.04)
    x = press(thin(x, 0.28), 2.0) * tail(seconds(1.55), 0.05)
    return _room(rng, x, "wave_clear", wet=0.34, stretch=1.05)


def hole_grows(rng: Rng, v: int) -> np.ndarray:
    """The hole swells: a deep D and A sinking a step, air above, then a long dark tail."""
    t = seconds(2.85)
    sub = sine(sweep(midi(38), midi(36), t, 2.6)) + 0.58 * sine(sweep(midi(45), midi(43), t, 2.6))
    sheen = 0.16 * sine(sweep(midi(81), midi(79), t, 2.6)) + 0.09 * sine(sweep(midi(86), midi(81), t, 2.6))
    rumble = 0.55 * np.tanh(1.6 * unit(band(noise(rng, t), 32.0, 125.0)))
    air = 0.16 * np.tanh(1.6 * unit(band(noise(rng, t), 2800.0, 9000.0)))
    x = thin((sub + sheen + rumble + air) * swell(t, 0.7, 0.65, 1.15), 0.3) * tail(t, 0.08)
    return _room(rng, x, "hole_grows", wet=0.16, stretch=1.3)


def game_over(rng: Rng, v: int) -> np.ndarray:
    """Three notes fall into D minor over a low D. The line used to end on E; it ends on D."""
    total = 3.0
    out = np.zeros(seconds(total).size)
    for i, n in enumerate((69, 65, 62)):
        dur = total - 0.4 * i
        place(out, choir(midi(n), dur, rng), 0.4 * i, 0.85)
    # Open fifth under the choir, both sines inside 100-250 Hz, so the ending stays deep.
    place(out, sub_sweep(midi(50), midi(50), 2.2, 1.0, attack=0.03), 0.45, 0.9)
    place(out, sub_sweep(midi(45), midi(45), 2.2, 1.05, attack=0.03), 0.45, 0.55)
    out = thin(out, 0.28) * tail(seconds(total), 0.08)
    return _room(rng, out, "game_over", wet=0.16, stretch=1.3)


def start(rng: Rng, v: int) -> np.ndarray:
    """A run starts: open fifths, the title falling past, a D as it lands, then the room."""
    total = 1.5
    out = np.zeros(seconds(total).size)
    for n, g in ((62, 0.55), (69, 0.5), (74, 0.46), (81, 0.4)):
        place(out, struck(midi(n), 0.65, 0.15, attack=0.0014, roll=0.55, top=6400.0), 0.0, g)
    place(out, whoosh_down(rng, 1.1, top=7600.0, bottom=980.0, steps=7), 0.03, 0.26)
    place(out, sub_sweep(midi(38), midi(26), 0.42, 0.15, attack=0.006), 1.02, 0.95)
    out = press(thin(out, 0.38), 1.5) * tail(seconds(total), 0.04)
    return _room(rng, out, "start", wet=0.28, stretch=1.25)


def pause(rng: Rng, v: int) -> np.ndarray:
    """Paused: A5 down to F5. Take A fell to E; E doesn't sit on every bar."""
    return _blips(PAUSE, 0.05, 0.145)


def resume(rng: Rng, v: int) -> np.ndarray:
    """Running again: F5 up to A5."""
    return _blips(RESUME, 0.05, 0.145)


def select(rng: Rng, v: int) -> np.ndarray:
    """A menu choice: one short D6."""
    t = seconds(0.078)
    f = midi(86)
    x = np.sin(2.0 * np.pi * f * t)
    x += 0.48 * np.sin(2.0 * np.pi * 2.0 * f * t)
    x += 0.26 * np.sin(2.0 * np.pi * 4.0 * f * t + 0.6)
    x *= decay(t, 0.019, 0.001)
    return press(x, 1.7) * tail(t, 0.006)


def _blips(notes: tuple[int, ...], step: float, total: float) -> np.ndarray:
    out = np.zeros(seconds(total).size)
    for i, n in enumerate(notes):
        attack = 0.0004 if i == 0 else 0.0045
        place(out, struck(midi(n), 0.08, 0.032, attack=attack, roll=0.5, top=7200.0), step * i,
              1.0 if i == 0 else 0.88)
    return press(out, 2.5) * tail(seconds(total), 0.01)


VOICES = {
    "swallow": swallow,
    "spawn": spawn,
    "enemy_shot": enemy_shot,
    "player_hit": player_hit,
    "player_died": player_died,
    "player_swallowed": player_swallowed,
    "respawn": respawn,
    "extra_life": extra_life,
    "wave_start": wave_start,
    "wave_clear": wave_clear,
    "hole_grows": hole_grows,
    "game_over": game_over,
    "start": start,
    "pause": pause,
    "resume": resume,
    "select": select,
}


# ------------------------------------------------------------ phase 3's events
BLARE_INDEX = 6.0             # how far a fully open blare() note's phase is pushed: how high its harmonics reach


def blare(f: np.ndarray, bright: np.ndarray | float) -> np.ndarray:
    """A brass-like note, Chowning's way: a sine whose phase is pushed by a sine at its own pitch.
    As `bright` goes from 0 (a plain sine) to 1, the push spreads its harmonics up, the way brass
    opens as it gets louder. f: Hz, one value per sample. Two sines a sample keep a long note
    cheap, where _harmonics' one harmonic at a time would be much of the bank's build."""
    p = phase(f)
    return np.sin(p + BLARE_INDEX * np.asarray(bright, dtype=float) * np.sin(p))


def _peaked(x: np.ndarray) -> np.ndarray:
    """x scaled to a peak of 1, so parts can be mixed by their peaks."""
    return x / max(float(np.max(np.abs(x))), 1e-12)


def upgrade(rng: Rng, v: int) -> np.ndarray:
    """An upgrade taken: a quick buzzing zip up an octave, D5 to D6, that locks onto D6, A6 and D7
    struck together, in a short room. One bright move up, where the extra ship's chime is notes in
    turn, and quicker and brighter than an enemy's rising waver."""
    total = 0.56
    zt = seconds(0.12)
    zip_ = blare(sweep(midi(74), midi(86), zt, 0.07, power=0.75), 0.75) * decay(zt, 0.045, 0.0012) * tail(zt, 0.02)
    out = np.zeros(seconds(total).size)
    place(out, _peaked(zip_), 0.0)
    lock = np.zeros(seconds(total - 0.065).size)
    for n, g in ((86, 1.0), (93, 0.6), (98, 0.4)):
        place(lock, struck(midi(n), total - 0.065, 0.16, attack=0.002, roll=0.5, top=7600.0), 0.0, g)
    place(out, _peaked(lock), 0.065, 0.95)
    ft = seconds(0.09)
    place(out, snap(rng, ft, 3500.0, 11000.0) * decay(ft, 0.014, 0.001), 0.0, 0.3)     # the fizz of the zip
    x = press(thin(out, 0.3), 1.0) * tail(seconds(total), 0.03)
    return _room(rng, x, "upgrade", wet=0.34, stretch=0.7)


def boss_arrives(rng: Rng, v: int) -> np.ndarray:
    """A boss comes in: a knock, then a low call on D and its fifth that rises out of the hole's
    register, A1 up to D2 under D2 up to A2, opening as it swells, answered an octave higher by
    D3 and A3. A long, wide room; the music swells with it (cues.SWELL_CUES)."""
    total = 1.9
    t = seconds(total)
    out = np.zeros(t.size)
    lt = seconds(1.1)
    opens = smoothstep(0.0, 0.45, lt)
    low = (blare(sweep(midi(33), midi(38), lt, 0.36, power=0.7), 0.3 + 0.7 * opens)
           + 0.7 * blare(sweep(midi(38), midi(45), lt, 0.36, power=0.7), 0.25 + 0.6 * opens))
    place(out, low * swell(lt, 0.07, 0.5, 0.5), 0.0, 0.215)
    ht = seconds(1.3)
    opens = smoothstep(0.0, 0.3, ht)
    high = (blare(np.full(ht.size, midi(50)), 0.4 + 0.6 * opens)
            + 0.62 * blare(np.full(ht.size, midi(57) * 1.002), 0.35 + 0.55 * opens))   # a hair sharp: it beats
    place(out, high * swell(ht, 0.09, 0.65, 0.55), 0.58, 0.192)
    place(out, sub_sweep(midi(38), midi(26), 0.3, 0.09, attack=0.0015), 0.0, 1.0)
    out += 0.05 * np.tanh(1.5 * unit(band(noise(rng, t), 2200.0, 7000.0))) * swell(t, 0.3, 0.5, 0.8)
    out = press(thin(add_tick(rng, out, 0.18), 0.45), 0.3) * tail(t, 0.05)
    return _room(rng, out, "boss_arrives", wet=0.3, stretch=1.45)


def boss_falls(rng: Rng, v: int) -> np.ndarray:
    """A boss beaten: a bright figure falls down the scale, D7 to D6, and lands on an open D,
    D4 A4 D5 over a low D2, that rings on into a long room. The moment's music: its fall into the
    hole (swallow) or its explosion (kill_big) is already a sound of its own."""
    total = 1.8
    out = np.zeros(seconds(total).size)
    figure = VICTORY[:6]
    step = 0.068
    for i, n in enumerate(figure):
        last = i == len(figure) - 1
        note = struck(midi(n), 1.3 if last else 0.36, 0.5 if last else 0.1,
                      attack=0.0012 if i == 0 else 0.004, roll=0.5, top=7600.0)
        place(out, _peaked(note), step * i, 1.0 if i == 0 else 0.52)
    land = step * (len(figure) - 1)
    ct = seconds(total - land)
    opens = 0.4 + 0.25 * smoothstep(0.0, 0.2, ct)
    chord = (0.7 * blare(np.full(ct.size, midi(62)), opens) + 0.75 * blare(np.full(ct.size, midi(69) * 1.0015), opens)
             + 0.6 * blare(np.full(ct.size, midi(74)), opens))
    place(out, _peaked(chord * swell(ct, 0.03, 0.7, 0.65)), land, 0.17)
    # The room carries nothing under 150 Hz, so the low D dies away on its own before its array ends
    place(out, sub_sweep(midi(38), midi(38), 1.4, 0.5, attack=0.02), land, 0.17)
    out = press(thin(out, 0.45), 0.5) * tail(seconds(total), 0.06)
    return _room(rng, out, "boss_falls", wet=0.3, stretch=1.35)


def rock_break(rng: Rng, v: int) -> np.ndarray:
    """A rock of the belt breaks: a dry crack, a short stony knock (F5, G5 or A5, with a stone's
    uneven overtones) and a spray of grit, all over in a quarter of a second. No thump and no boom,
    so it is not an enemy's explosion. The variant picks the knock's note, not the rock's size: the
    cue layer chooses variants at random."""
    t = seconds(0.24)
    f = midi(ROCK[v])
    # Every part rises over about finish()'s 3 ms fade-in, so the fade doesn't swallow the crack.
    knock = sum(a * np.sin(2.0 * np.pi * k * f * t + ph) * decay(t, tau, 0.0025)
                for k, a, tau, ph in ((1.0, 1.0, 0.014, 0.0), (2.32, 0.55, 0.008, 0.9), (3.86, 0.3, 0.005, 2.1)))
    crack = snap(rng, t, 1800.0, 9000.0) * decay(t, 0.005, 0.0025)
    grains = (rng.random(t.size) < 0.03) * rng.uniform(-1.0, 1.0, t.size)
    grit = _peaked(band(grains, 1200.0, 7000.0)) * decay(t, 0.085, 0.003)     # under the crack's top: easy on the ear
    x = 0.7 * _peaked(knock) + crack + 0.95 * grit
    return press(x, 3.2) * tail(t, 0.02)


def beam_warn(rng: Rng, v: int) -> np.ndarray:
    """The pulsar's warning: even ticks that quicken, from 6 a second to about 20, and climb D6, F6,
    G6 and A6 as they go, so the sweep 2 s later is heard coming. Dry and mono, so every tick is
    clear, and over before the sweep begins."""
    total, last = 1.94, 1.84
    out = np.zeros(seconds(total).size)
    tt = seconds(0.075)
    ct = seconds(0.006)
    at, gap = 0.0, 0.165
    while at <= last:
        f = midi(TICKS[min(len(TICKS) - 1, int(at / last * len(TICKS)))])
        tone = (np.sin(2.0 * np.pi * f * tt) + 0.42 * np.sin(4.0 * np.pi * f * tt + 0.4)
                + 0.16 * np.sin(6.0 * np.pi * f * tt + 1.0)) * decay(tt, 0.03, 0.0007)
        place(out, tone * tail(tt, 0.01), at)
        place(out, snap(rng, ct, 3000.0, 10000.0) * decay(ct, 0.0012, 0.0003), at, 0.35)
        at += gap
        gap *= 0.935
    return press(out, 1.5) * tail(seconds(total), 0.01)


def beam_sweep(rng: Rng, v: int) -> np.ndarray:
    """The pulsar's beam sweeping the plane, 3 s: it flares as it lights, then a searing band of
    noise climbs and falls back as the band passes, under a high tone, A6 up to D7 and back. Wide:
    each side has noise of its own and the tone beats slowly between them. The body sits well under
    the flare, so it is heard without covering the fight."""
    total = 3.0
    t = seconds(total)
    s = t / total
    near = np.sin(np.pi * s)                                   # 0 -> 1 -> 0 as the band passes
    level = smoothstep(0.0, 0.04, t) * (0.245 + 0.245 * smoothstep(0.05, 0.45, s)) * (1.0 - smoothstep(0.62, 1.0, s))
    level = level + 0.9 * decay(t, 0.05, 0.004)               # the flare as it lights: the cue's peak
    f = midi(SEAR[0]) * (midi(SEAR[1]) / midi(SEAR[0])) ** near
    octave = np.log2(np.maximum(np.fft.rfftfreq(t.size, 1.0 / SAMPLE_RATE), 1.0))
    masks = [smoothstep(np.log2(lo) - 0.25, np.log2(lo) + 0.25, octave)
             * (1.0 - smoothstep(np.log2(hi) - 0.25, np.log2(hi) + 0.25, octave))
             for lo, hi in ((2600.0, 6000.0), (6000.0, 13000.0))]
    out = np.empty((t.size, 2))
    for side, beat in ((0, 0.0), (1, 1.3)):                    # Hz the right side's tone is above the left's
        # White noise made straight as a spectrum: one inverse FFT per band, and no forward one.
        spec = rng.standard_normal(octave.size) + 1j * rng.standard_normal(octave.size)
        low, high = (unit(np.fft.irfft(spec * m, t.size)) for m in masks)
        p = phase(f + beat)
        tone = np.sin(p) + 0.3 * np.sin(2.0 * p)
        out[:, side] = (0.6 * ((1.0 - near) * low + near * high) + 0.35 * tone) * level
    return out * tail(t, 0.05)[:, None]


def beam_burn(rng: Rng, v: int) -> np.ndarray:
    """The beam burns an enemy: a sizzle, dense crackle over a hiss, gone in a quarter of a second,
    with a trace of the beam's A6. No ring, so it is plainly not the gun's hit."""
    stretch = (1.0, 0.85, 1.18)[v]
    t = seconds(0.26)
    hiss = _peaked(band(noise(rng, t), 3500.0, 12500.0)) * decay(t, 0.06 * stretch, 0.0025)
    clicks = (rng.random(t.size) < 0.01) * rng.choice((-1.0, 1.0), t.size)
    crackle = _peaked(band(clicks, 2200.0, 11000.0)) * decay(t, 0.08 * stretch, 0.0025)
    tone = sine(np.full(t.size, midi(BURN[0]))) * decay(t, 0.05 * stretch, 0.003)
    return press(0.36 * hiss + crackle + 0.15 * tone, 0.8) * tail(t, 0.02)


def shield_down(rng: Rng, v: int) -> np.ndarray:
    """The light catches the Shade and the shield burns off: a bright searing crackle, the beam's
    A6 flicked up to D7 inside it. Dry, mono and placed, so it says where the Shade was caught.
    Harder and a little longer than one enemy's burn, and over before the sweep it cuts through
    has moved on. One variant: it is a few times in a fight, not dozens a minute."""
    del v
    t = seconds(0.52)
    clicks = (rng.random(t.size) < 0.016) * rng.choice((-1.0, 1.0), t.size)
    crackle = _peaked(band(clicks, 2400.0, 13000.0)) * decay(t, 0.065, 0.0012)
    hiss = _peaked(band(noise(rng, t), 5000.0, 14000.0)) * decay(t, 0.05, 0.001)
    flare = snap(rng, t, 5500.0, 14000.0) * decay(t, 0.011, 0.0007)
    flicked = sweep(midi(CATCH[0]), midi(CATCH[1]), t, 0.07, power=0.55)
    tone = (sine(flicked) + 0.22 * sine(2.0 * flicked)) * decay(t, 0.045, 0.001)
    x = 0.7 * crackle + 0.32 * hiss + 0.62 * flare + 0.16 * _peaked(tone)
    return press(thin(x, 0.5), 1.5) * tail(t, 0.018)


def shield_up(rng: Rng, v: int) -> np.ndarray:
    """The shield comes back and the window shuts: D3 falls to A2, fundamentals only, with a dull
    latch down to D2. Dry, mono and placed, where the Shade is. No noise and no harmonic in the
    mud, so it cannot be mistaken for the burn. The mix plays it quieter than the burn."""
    del rng, v
    t = seconds(0.42)
    f = glide(midi(CLOSE[0]), midi(CLOSE[1]), t, 0.07)
    body = sine(f) * decay(t, 0.05, 0.014)
    out = np.zeros(t.size)
    place(out, body, 0.0)
    place(out, sub_sweep(midi(CLOSE[0]), midi(CLOSE[2]), 0.2, 0.05, attack=0.006), 0.0, 0.55)
    return press(thin(out, 0.15), 0.8) * tail(t, 0.025)


def won(rng: Rng, v: int) -> np.ndarray:
    """The campaign is won: a short line rises D5, F5, A5, D6 and resolves on an open D, D5 A5 D6,
    in a short room. It rises and lands, where the lost game's sting falls A4 F4 D4. The resolve
    is the peak, and the first note eases in, so it does not sit on the snap of whatever just
    died. It plays in the same step as the wave-clear chime, a register above that chime. Centred."""
    del v
    total = 1.45
    out = np.zeros(seconds(total).size)
    step = 0.13
    for i, n in enumerate(WON_LINE):
        last = i == len(WON_LINE) - 1
        note = struck(midi(n), 0.72 if last else 0.48, 0.28 if last else 0.14,
                      attack=0.014 if i == 0 else 0.005, roll=0.5, top=7600.0)
        place(out, _peaked(note), step * i, 0.78 if last else 0.5 + 0.06 * i)
    land = 0.58
    rest = total - land
    lock = np.zeros(seconds(rest).size)
    for n, g in ((WON_LINE[0], 0.7), (WON_LINE[2], 0.85), (WON_LINE[3], 1.0)):
        place(lock, struck(midi(n), rest, 0.42, attack=0.01, roll=0.48, top=7600.0), 0.0, g)
    place(out, _peaked(lock), land, 1.0)
    x = press(thin(out, 0.3), 1.35) * tail(seconds(total), 0.04)
    # A short stretch: the line is a few pure tones, and a longer room kept the two sides
    # too alike (the tail's correlation sat just over 0.7).
    return _room(rng, x, "won", wet=0.34, stretch=0.45)


def kill_shade(rng: Rng, v: int) -> np.ndarray:
    """The Shade burns away. kill_big is a brute's low double blast, and under boss_falls that is
    the Giant's core exploding; a shade the light takes should not thump. The beam's A6 falls to
    D5 through a searing crackle that thins, one flare and no kick, as long as kill_big so the
    moment keeps its length. Dry and mono: boss_falls, centred, is the moment's music."""
    del v
    total = 1.9
    t = seconds(total)
    f = sweep(midi(BURN_AWAY[0]), midi(BURN_AWAY[3]), t, 1.2, power=1.2)
    tone = (sine(f) + 0.26 * sine(2.0 * f)) * decay(t, 0.55, 0.003)
    hiss = _peaked(band(noise(rng, t), 4200.0, 14000.0)) * decay(t, 0.48, 0.002)
    clicks = (rng.random(t.size) < 0.007) * rng.choice((-1.0, 1.0), t.size)
    crackle = _peaked(band(clicks, 2500.0, 12000.0)) * decay(t, 0.58, 0.002)
    flare = snap(rng, t, 5000.0, 14000.0) * decay(t, 0.016, 0.0008)
    x = 0.28 * _peaked(tone) + 0.34 * hiss + 0.38 * crackle + 0.85 * flare
    return press(thin(x, 0.6), 1.8) * tail(t, 0.05)


# ------------------------------------------------------------ phase 4's second weapon
def _rush(rng: Rng, t: np.ndarray) -> list[np.ndarray]:
    """The pulse's rush as three noises shaped alike (the middle, the left and the right): bands
    from PULSE_RUSH_FROM down to PULSE_RUSH_TO Hz that sound in turn from the top down over
    PULSE_RUSH_SPAN. Each noise is made straight as a spectrum, one inverse FFT a band."""
    octave = np.log2(np.maximum(np.fft.rfftfreq(t.size, 1.0 / SAMPLE_RATE), 1.0))
    edges = np.log2(np.geomspace(PULSE_RUSH_FROM, PULSE_RUSH_TO, PULSE_RUSH_BANDS + 1))
    reach = PULSE_RUSH_REACH * PULSE_RUSH_SPAN / PULSE_RUSH_BANDS
    soft = PULSE_RUSH_SOFT
    bands = []
    for i in range(PULSE_RUSH_BANDS):
        mask = smoothstep(edges[i + 1] - soft, edges[i + 1] + soft, octave)
        mask *= 1.0 - smoothstep(edges[i] - soft, edges[i] + soft, octave)
        centre = (i + 0.5) / PULSE_RUSH_BANDS * PULSE_RUSH_SPAN
        bands.append((mask, np.clip(1.0 - np.abs(t - centre) / reach, 0.0, 1.0) ** 2))
    out = []
    for _ in range(3):
        spec = rng.standard_normal(octave.size) + 1j * rng.standard_normal(octave.size)
        out.append(sum(unit(np.fft.irfft(spec * mask, t.size)) * when for mask, when in bands))
    return out


def weapon_pulse(rng: Rng, v: int) -> np.ndarray:
    """The shove pulse bursts from the ship: a deep push, D3 falling to A1, and a rush of air that
    falls from bright to dull as it goes and opens out from the middle to both sides, as the ring
    grows away from the ship. Heavier than the hit and nothing like the gun's chirp, and with no
    crack or debris, so it isn't a kill either. Wide from its own two sides, with no room; under
    the rush's lowest band both sides are the same push."""
    del v
    t = seconds(PULSE_LENGTH)
    f = glide(midi(SHOVE[0]), midi(SHOVE[1]), t, PULSE_PUSH_FALL)
    push = blare(f, PULSE_EDGE * np.exp(-t / PULSE_EDGE_TAU)) * decay(t, PULSE_PUSH_TAU, PULSE_PUSH_RISE)
    push = add_tick(rng, push, PULSE_TICK)
    middle, left, right = _rush(rng, t)
    shape = decay(t, PULSE_RUSH_TAU, PULSE_RUSH_RISE)
    level = PULSE_RUSH * float(np.max(np.abs(push))) / max(float(np.max(np.abs(middle * shape))), 1e-12)
    spread = 0.5 * np.pi * smoothstep(PULSE_OPEN[0], PULSE_OPEN[1], t)
    keep, wide = np.cos(spread), np.sin(spread)    # the middle gives way to the sides at the same power, smoothly
    out = np.empty((t.size, 2))
    for side, own in enumerate((left, right)):
        out[:, side] = push + level * shape * (keep * middle + wide * own)
    return out * tail(t, PULSE_FADE)[:, None]


def weapon_lance(rng: Rng, v: int) -> np.ndarray:
    """The light lance: a bright, clean beam for as long as the lance lasts. Glass struck on C7 as
    it leaves the nose, then a fifth and its octave held high, C7 G7 C8, each note beside a
    quieter twin a few hertz above it, so the light shimmers; it lets go smoothly as the lance
    ends, half gone at LANCE_HOLD. Pure tones: no noise, no crackle and none of the pulsar's
    notes, so it can't be taken for the beam. Mono and dry, like the gun it fires beside."""
    del rng, v
    t = seconds(LANCE_END)
    low, high = min(GLASS), max(GLASS)
    held = np.zeros(t.size)
    for note, level in zip(GLASS, LANCE_LEVELS):
        f = midi(note)
        beat = LANCE_BEATS[0] + (LANCE_BEATS[1] - LANCE_BEATS[0]) * (note - low) / (high - low)
        held += level * (np.sin(2.0 * np.pi * f * t) + LANCE_TWIN * np.sin(2.0 * np.pi * (f + beat) * t))
    shape = (smoothstep(0.0, LANCE_RISE, t) * (1.0 - LANCE_SAG * np.clip(t / LANCE_HOLD, 0.0, 1.0))
             * (1.0 - smoothstep(LANCE_HOLD - LANCE_LET_GO, LANCE_HOLD + LANCE_LET_GO, t)))
    f = midi(LANCE_STRUCK)
    strike = sum(level * np.sin(2.0 * np.pi * k * f * t) * decay(t, tau, LANCE_STRIKE_RISE)
                 for k, level, tau in LANCE_STRIKE)
    x = LANCE_BODY * _peaked(held * shape) + _peaked(strike)
    return x * tail(t, LANCE_FADE)


def weapon_charged(rng: Rng, v: int) -> np.ndarray:
    """A spent charge comes back, as the meter's pip flashes: a short, quiet tick that flicks up
    from G6 to C7 and is gone in a tenth of a second. Pure and sweet beside the hit's ring, whose
    partials are a metal's, and higher than the menu's D6. Mono and dry."""
    del v
    t = seconds(CHARGE_LENGTH)
    f = glide(midi(READY[0]), midi(READY[1]), t, CHARGE_FLICK)
    x = (sine(f) + CHARGE_OCTAVE * sine(2.0 * f)) * decay(t, CHARGE_TAU, CHARGE_RISE)
    x = add_tick(rng, x, CHARGE_TICK, *CHARGE_TICK_BAND)
    return press(x, CHARGE_PRESS) * tail(t, CHARGE_FADE)


def weapon_empty(rng: Rng, v: int) -> np.ndarray:
    """A press with no charge ready: a dry click, and the softer click of the catch coming back.
    Each is noise in a narrow band over a knock that dies in a millisecond and a half, so there is
    no note to hear and nothing rings. Toneless, mono and dry, and over in a few hundredths of a
    second."""
    del v
    t = seconds(CLICK_LENGTH)
    out = np.zeros(t.size)
    knock_f = midi(LATCH[0])
    for at, level, lo, hi, tau in CLICKS:
        ct = seconds(CLICK_LENGTH - at)
        click = snap(rng, ct, lo, hi) * decay(ct, tau, CLICK_RISE)
        knock = np.sin(2.0 * np.pi * knock_f * ct) * decay(ct, CLICK_KNOCK_TAU, CLICK_RISE)
        place(out, level * (click + CLICK_KNOCK * knock), at)
    return press(out, CLICK_PRESS) * tail(t, CLICK_FADE)


# ------------------------------------------------------------ phase 4's tear
def _level(x: np.ndarray, start: float, end: float) -> float:
    """x's RMS from `start` to `end` seconds in, so parts can be levelled where each is heard."""
    part = x[int(round(start * SAMPLE_RATE)):int(round(end * SAMPLE_RATE))]
    return max(float(np.sqrt(np.mean(part * part))), 1e-12)


def _fade_out(x: np.ndarray, length: float) -> np.ndarray:
    """tail()'s fade on the last `length` seconds of x, in place, worked out on those samples alone."""
    ft = seconds(length)
    x[-ft.size:] *= tail(ft, length)
    return x


def _rip(rng: Rng, size: int) -> np.ndarray:
    """The tear's grains, `size` samples: short bursts of noise whose rate falls from TORN_RIP_RATE[0] to [1] a
    second over TORN_RIP_SPAN, evenly in octaves, then holds; each is moved by up to TORN_RIP_JITTER of the
    spacing. Their times come straight from the rate's running total, so no curve of it is made. Rounded by
    tanh, so no one grain can set the cue's peak."""
    r0, r1 = TORN_RIP_RATE
    q = np.log(r1 / r0)
    falling = TORN_RIP_SPAN * (r1 - r0) / q              # how many come while the rate falls
    n = int(falling + r1 * max(size / SAMPLE_RATE - TORN_RIP_SPAN, 0.0))
    count = np.arange(n) + 0.5 + rng.uniform(-TORN_RIP_JITTER, TORN_RIP_JITTER, n)
    at = np.where(count <= falling,
                  TORN_RIP_SPAN * np.log(np.maximum(1.0 + count * q / (r0 * TORN_RIP_SPAN), 1e-9)) / q,
                  TORN_RIP_SPAN + (count - falling) / r1)
    k = int(round(TORN_GRAIN_SPAN * TORN_GRAIN * SAMPLE_RATE))
    grains = (rng.standard_normal((n, k)) * np.exp(-np.arange(k) / (TORN_GRAIN * SAMPLE_RATE))
              * rng.uniform(*TORN_GRAIN_LEVELS, (n, 1)))
    x = np.zeros(size + k)
    for i, a in enumerate(np.round(at * SAMPLE_RATE).astype(int)):
        x[a:a + k] += grains[i]
    return np.tanh(TORN_GRIT * unit(x[:size])) / np.tanh(TORN_GRIT)


def _winding(src: np.ndarray, low: int) -> np.ndarray:
    """The rip and its breath falling from bright to dull: bands from TORN_FALL[0] down to [1] Hz, sounding in
    turn from the top down over TORN_FALL_SPAN, all cut from one spectrum of src. Then a comb whose pitch winds
    down from MIDI `low` to FLARE's D2 over the same span, so the noise is heard turning as it falls."""
    t = np.arange(src.size) / SAMPLE_RATE
    octave = np.log2(np.maximum(np.fft.rfftfreq(src.size, 1.0 / SAMPLE_RATE), 1.0))
    edges = np.log2(np.geomspace(TORN_FALL[0], TORN_FALL[1], TORN_FALL_BANDS + 1))
    spec = np.fft.rfft(src)
    reach = TORN_FALL_REACH * TORN_FALL_SPAN / TORN_FALL_BANDS
    out = np.zeros(src.size)
    for i in range(TORN_FALL_BANDS):
        mask = smoothstep(edges[i + 1] - TORN_FALL_SOFT, edges[i + 1] + TORN_FALL_SOFT, octave)
        mask *= 1.0 - smoothstep(edges[i] - TORN_FALL_SOFT, edges[i] + TORN_FALL_SOFT, octave)
        centre = (i + 0.5) / TORN_FALL_BANDS * TORN_FALL_SPAN
        a, b = (min(max(int(round(s * SAMPLE_RATE)), 0), src.size) for s in (centre - reach, centre + reach))
        part = unit(np.fft.irfft(spec * mask, src.size))[a:b]
        out[a:b] += part * (1.0 - np.abs(t[a:b] - centre) / reach) ** 2
    n = np.arange(src.size, dtype=float)
    period = SAMPLE_RATE / sweep(midi(low), midi(FLARE[0]), t, TORN_FALL_SPAN)     # samples
    return (out + TORN_COMB * np.interp(n - period, n, out, left=0.0)
            + TORN_COMB ** 2 * np.interp(n - 2.0 * period, n, out, left=0.0))


def torn(rng: Rng, v: int) -> np.ndarray:
    """An enemy the tides tear apart (sim/tear.py), whichever hole tore it. Its note is pulled into two that part
    to an octave, as the body is stretched. A rip of noise tears through it, its grains coming slower and slower
    as the tear stretches out, and falls from bright to dull through a comb whose pitch winds down from the lower
    note to D2, as its stream winds into the hole. Then a low swell, D2 and A2 opening like brass, as its flare
    lights. Longer than the swallow, which it outranks; no thump at its start, as a kill has, and no knock, as a
    rock breaking has. Mono and dry, as the swallow is: it comes every few seconds with the tear on, placed
    where the enemy was torn, and a room's tail would pile up under the fight."""
    start, low, high = TORN[v]
    out = np.zeros(seconds(TORN_LENGTH).size)
    # the rip and its stream
    st = seconds(TORN_STREAM)
    src = _rip(rng, st.size) + TORN_BREATH * unit(rng.standard_normal(st.size))
    stream = _peaked(_fade_out(_winding(src, low) * decay(st, TORN_STREAM_TAU, TORN_STREAM_RISE), TORN_STREAM_FADE))
    rip = _level(stream, 0.0, TORN_LEAD)
    out[:st.size] += stream
    # the pull: both voices on one curve, the upper TORN_PULL_TURN on
    pt = seconds(TORN_PULL)
    s = np.minimum(pt / TORN_PULL_TIME, 1.0) ** TORN_PULL_POWER
    pull = np.zeros(pt.size)
    for note, tau, turn in ((low, TORN_PULL_TAUS[0], 0.0), (high, TORN_PULL_TAUS[1], TORN_PULL_TURN)):
        p = phase(midi(start) * (midi(note) / midi(start)) ** s) + 2.0 * np.pi * turn
        pull += (np.sin(p) + TORN_PULL_OCTAVE * np.sin(2.0 * p)) * decay(pt, tau, TORN_PULL_RISE)
    _fade_out(pull, TORN_PULL_FADE)
    out[:pt.size] += pull * (10.0 ** (TORN_PULL_DB / 20.0) * rip / _level(pull, 0.0, TORN_LEAD))
    # the swell
    wt = seconds(TORN_LENGTH - TORN_SWELL_AT)
    shape = smoothstep(0.0, TORN_SWELL_RISE, wt) * np.exp(-np.maximum(wt - TORN_SWELL_RISE, 0.0) / TORN_SWELL_TAU)
    bright = TORN_SWELL_BRIGHT[0] + (TORN_SWELL_BRIGHT[1] - TORN_SWELL_BRIGHT[0]) * shape
    bloom = sum(level * blare(np.full(wt.size, midi(note)), bright)
                for note, level in zip(FLARE, TORN_SWELL_LEVELS)) * shape
    bloom *= (10.0 ** (TORN_SWELL_DB / 20.0) * rip
              / _level(bloom, TORN_SWELL_RISE - TORN_SWELL_WINDOW / 2.0, TORN_SWELL_RISE + TORN_SWELL_WINDOW / 2.0))
    a = int(round(TORN_SWELL_AT * SAMPLE_RATE))
    out[a:] += bloom[:out.size - a]
    return _fade_out(press(out, TORN_PRESS), TORN_FADE)


# Merged into take B beside VOICES (takes.py). Each has no take A of its own: synth.CUES gives it the
# take A of the cue that stood in for it, or, for an event that was silent, of the cue nearest in job.
EVENT_VOICES = {
    "upgrade": upgrade,
    "boss_arrives": boss_arrives,
    "boss_falls": boss_falls,
    "rock_break": rock_break,
    "beam_warn": beam_warn,
    "beam_sweep": beam_sweep,
    "beam_burn": beam_burn,
    "shield_down": shield_down,
    "shield_up": shield_up,
    "won": won,
    "kill_shade": kill_shade,
    "weapon_pulse": weapon_pulse,
    "weapon_lance": weapon_lance,
    "weapon_charged": weapon_charged,
    "weapon_empty": weapon_empty,
    "torn": torn,
}
