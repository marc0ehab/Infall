"""The music, made from numbers like every other sound: a slow score for organ and choir over a
deep drone on D, with a few bells, in a very large room.

build(seed) returns stereo float32 arrays at SAMPLE_RATE, shaped (frames, 2):
- "title":  a seamless loop, the full arrangement, for the title screen
- "play":   a seamless loop as long as "title" and in step with it, thinner and darker: the base
            of the music under play, and all of it on wave 1
- "pulse", "motion", "height": three more loops in step with "play", the layers that the later
            waves add on top of it. "pulse" is a heartbeat on every beat: the pedal swelling, then
            a soft low flute note. "motion" is the title's arpeggio pattern, low (C3 to D4), in
            every bar. "height" is the organ's and the choir's notes above D4, in play's dark tone.
- "swell":  a one-shot that rises, blooms and fades, for a wave starting and the hole growing
The game reads every loop at one position and mixes them, so they must line up, sample for sample.

What the game plays is written as mixes, {loop: level}: TITLE_MIX, GAME_OVER_MIX and TIERS, the
mix for each stretch of waves. The music can't change key or speed (the loops are in step), so it
grows by what joins in: first the heartbeat, then the arpeggio, then the upper voices, held back
at first and then in full.

One scale: the stems are not each scaled to PEAK. They keep the levels their parts were mixed at,
and one gain for all of them is chosen at the end, the largest for which TITLE_MIX, and every
other mix with the swell at SWELL_LEVEL on top, stays at PEAK or under. So a level in a mix means
the same for every loop, and "play" alone peaks well under PEAK: the room above it is the layers'
and the swell's.

How it is made:
- The score is a table: eight bars of ten seconds, one chord each, over a D that never stops.
- A voice is one cycle of its wave, stored in a table and read at the note's pitch. A stem's tone
  is set by which harmonics its tables hold, so nothing needs a filter: "play" is the same players
  as "title", moving the same way, with the organ's bright stops pushed in, the choir singing "oh"
  instead of "ah", and the notes above D4, the arpeggio and the bells left out. That is why a
  crossfade between the two is smooth at any moment. The layers are made the same way and in the
  same pass, and all of them keep to play's band: next to nothing above 5 kHz.
- Every note is added into the loop with its end wrapped round to the start, and the room is a
  circular convolution over the whole loop, so the last sample runs into the first.
- Nothing in the music is above 9 kHz, so it is all made at half the sample rate and the samples in
  between are filled in at the end. That halves the time and the memory.
"""
from __future__ import annotations

import functools
import zlib

import numpy as np

from .synth import PEAK, SAMPLE_RATE, band, decay, midi, seconds, smoothstep, swell as held, unit

VERSION = 2                 # bump whenever the music changes, so a cached build is made again. That means the
                            # notes and the levels, and also the mixes and SWELL_LEVEL: they set the build's scale
LOOPS = ("title", "play", "pulse", "motion", "height")
STEMS = LOOPS + ("swell",)

# ------------------------------------------------------------ what the game plays (cues.py reads these)
# A mix is {loop: level}, on the scale build() returns. The game reads every loop at one position
# and slides each level toward its mix's at MIX_FADE seconds for a whole 0 to 1, so a change of
# mix is a crossfade, and a loop the mix leaves out fades to silence. build() puts every stem on
# one scale, chosen so that TITLE_MIX peaks at PEAK or under, and so does every other mix here
# with the swell at SWELL_LEVEL on top of it; the game sets the music's level beside the cues itself.
TITLE_MIX = {"title": 1.0}
# (first wave, mix): a tier plays from its first wave until the next tier's. A tier only adds a
# layer or raises one, and each step is one a player can hear under the gunfire: a new rhythm, or
# 2 dB and more in some band of the mix (tests/test_music.py measures both).
TIERS = (
    (1, {"play": 1.0}),                                                 # the pedal, the low organ and the choir
    (2, {"play": 1.0, "pulse": 1.0}),                                   # a heartbeat
    (4, {"play": 1.0, "pulse": 1.0, "motion": 1.0}),                    # the arpeggio starts to walk
    (6, {"play": 1.0, "pulse": 1.0, "motion": 1.0, "height": 0.6}),     # the upper voices, held back
    (9, {"play": 1.0, "pulse": 1.0, "motion": 1.0, "height": 1.0}),     # everything
)
GAME_OVER_MIX = {"play": 0.7}   # calm: no pulse, nothing moving
PAUSED_LEVEL = 0.4              # the share of the mix that goes on while the game is paused
MIX_FADE = 4.0                  # seconds
SWELL_LEVEL = 0.8               # the swell at a wave boundary, beside the loops


def tier(wave: int) -> dict[str, float]:
    """The mix for a wave: the last tier whose first wave has come (the first tier before that)."""
    mix = TIERS[0][1]
    for first, levels in TIERS:
        if wave >= first:
            mix = levels
    return mix

# ------------------------------------------------------------ the score
BAR_SECONDS = 10.0          # how long one chord lasts
BEATS = 8                   # beats in a bar (1.25 s each): where the bells fall
PLAY_TOP = 62               # "play" keeps the notes up to this one (D4); the higher ones are the title's, and "height"
# One row per bar: its chord, the organ's notes, the choir's notes (the top one is the tune) and the
# four notes the arpeggio walks through. MIDI numbers: 50 is D3, 62 is D4, 74 is D5. The pedal D is
# under all of them, and the last bar's C leads back to the first bar's D minor.
SCORE = (
    ("Dm",      (50, 57, 62, 65, 69),     (57, 62, 65, 69),         (62, 69, 74, 77)),
    ("Bb/D",    (50, 58, 62, 65, 70),     (58, 62, 65, 70),         (62, 70, 74, 77)),
    ("F/D",     (50, 57, 60, 65, 72),     (57, 60, 65, 72),         (60, 69, 72, 77)),
    ("C/D",     (50, 55, 60, 64, 67, 74), (55, 60, 64, 67, 74),     (60, 67, 72, 76)),
    ("Dm9",     (50, 57, 62, 65, 69, 76), (57, 62, 65, 69, 76),     (62, 69, 76, 77)),
    ("G/D",     (50, 55, 59, 62, 67, 74), (55, 59, 62, 67, 71, 74), (62, 71, 74, 79)),
    ("Bbadd9",  (50, 58, 62, 65, 72),     (58, 62, 65, 70, 72),     (62, 70, 72, 77)),
    ("C/D",     (50, 55, 60, 64, 67, 72), (55, 60, 64, 67, 72),     (64, 67, 72, 76)),
)
LOOP_SECONDS = BAR_SECONDS * len(SCORE)     # length of every loop
# The same chords for "motion", the arpeggio under play: four notes a bar from C3 to D4, walked
# through in the title's pattern (ARP_CELL).
MOTION = (
    (50, 57, 62, 53),       # Dm:     D3 A3 D4, and F3
    (50, 58, 62, 53),       # Bb/D:   D3 Bb3 D4, F3
    (48, 57, 60, 53),       # F/D:    C3 A3 C4, F3
    (48, 55, 60, 52),       # C/D:    C3 G3 C4, E3
    (50, 57, 62, 52),       # Dm9:    D3 A3 D4, and the ninth, E3
    (50, 59, 62, 55),       # G/D:    D3 B3 D4, G3
    (50, 58, 60, 53),       # Bbadd9: D3 Bb3 C4, F3
    (52, 55, 60, 48),       # C/D:    E3 G3 C4, C3
)
# How strongly each part plays in each bar: the loop grows to bars 5 and 6 and settles again.
ORGAN_BARS = (0.80, 0.86, 0.92, 0.96, 1.00, 1.00, 0.92, 0.85)
CHOIR_BARS = (0.60, 0.68, 0.80, 0.90, 1.00, 1.00, 0.82, 0.68)
ARP_BARS = (0.00, 0.00, 0.35, 0.60, 1.00, 1.00, 0.80, 0.45)     # each bar slides to the next one's level
MOTION_BARS = (0.70, 0.74, 0.82, 0.92, 1.00, 1.00, 0.88, 0.76)  # "motion" never stops: the game brings it in and out
PULSE_BARS = (0.80, 0.84, 0.90, 0.96, 1.00, 1.00, 0.92, 0.85)
# The bells: (bar, beat, note, level, pan from -1 left to 1 right). Notes of the bar's chord.
BELLS = (
    (0, 4.0, 81, 0.80, -0.5), (0, 6.0, 86, 1.00, 0.4),                              # A5 up to D6
    (2, 2.0, 84, 0.90, 0.5), (2, 3.0, 81, 0.70, -0.2), (2, 4.0, 77, 0.80, -0.6),    # C6 A5 F5, falling
    (4, 0.0, 88, 1.00, 0.3), (4, 2.0, 86, 0.70, -0.4), (4, 4.0, 81, 0.80, 0.6),     # E6 D6 A5: the top of the tune
    (5, 1.0, 83, 0.90, -0.5), (5, 3.0, 86, 0.80, 0.5),                              # B5 D6: the bright B of G major
    (7, 2.0, 79, 0.70, 0.6), (7, 4.0, 84, 0.80, -0.3), (7, 6.0, 88, 0.90, 0.2),     # G5 C6 E6, rising to the repeat
)

# ------------------------------------------------------------ the voices
RATE = SAMPLE_RATE // 2     # the music is made at this rate and doubled at the end
TABLE = 4096                # points in one stored cycle of a wave
TOP = 9000.0                # Hz: no partial above this (the doubling needs the room, and the ear doesn't miss it)
# Each stem's tone: partials fall away above this corner (Hz), 12 dB an octave. "play" and its
# layers stay under the gun and the hits (2 to 9 kHz); the swell is in between.
TONE = {"title": 6500.0, "play": 2000.0, "pulse": 900.0, "motion": 1800.0, "height": 2000.0, "swell": 3200.0}
MUD = (320.0, 0.8, 0.45)    # a dip in every stem's tone: centre Hz, width in octaves, depth (0.45: 5 dB down)

DRONE_NOTE = 38             # D2, 73.4 Hz: the pedal that never stops
# The drone's partials: (multiple of the pedal's pitch, level, beats per loop, how far apart its two
# halves sit, 0 centre to 1 hard left and right). Octaves and fifths only, so it fits every chord.
# Each partial is two sines a hair apart, which beat that many times a loop.
DRONE = (
    (0.5, 0.30, 5, 0.0),    # D1, 36.7 Hz: felt more than heard
    (1.0, 1.00, 7, 0.0),    # D2
    (1.5, 0.10, 11, 0.3),   # A2
    (2.0, 0.45, 9, 0.3),    # D3: what small speakers play of the drone
    (3.0, 0.14, 13, 0.6),   # A3
    (4.0, 0.12, 17, 0.6),   # D4
    (6.0, 0.04, 19, 0.8),   # A4
    (8.0, 0.025, 23, 0.8),  # D5
)
DRONE_BEAT = 0.35           # the second sine's level beside the first: how deep the beating is

# The organ's stops, drawbar style: (harmonic of the note an octave below the one played, level).
# 1 is the 16' stop, 2 the 8' (the note itself), 4 the 4', 8 the 2', 16 the 1'; 3, 6, 12 and 24 are
# fifths, 10 a third. The title's top stops are its shine.
ORGAN_STOPS = {
    "title": ((1, 0.10), (2, 1.00), (3, 0.08), (4, 0.60), (6, 0.25), (8, 0.40), (10, 0.06), (12, 0.16), (16, 0.20),
              (24, 0.07), (32, 0.06)),
    "play": ((1, 0.30), (2, 1.00), (4, 0.55), (6, 0.12), (8, 0.20)),
    "height": ((2, 1.00), (4, 0.55), (6, 0.12), (8, 0.20)),     # play's stops without the 16', which would sound below D4
    "swell": ((2, 1.00), (4, 0.60), (6, 0.25), (8, 0.35), (12, 0.12), (16, 0.12)),     # no 16': it would put an A3 beside play's Bb3
}
ORGAN_CHORUS = ((-3.0, -0.6), (0.0, 0.0), (3.0, 0.6))   # each note is three pipes: (cents off pitch, pan)
ORGAN_DRIFT = 0.5           # and no pipe is tuned exactly: cents (standard deviation)
ORGAN_ATTACK = 1.0          # seconds for a chord to speak
ORGAN_RELEASE = 1.8         # seconds it takes to go, under the next chord (longer, and the two chords rub)

CHOIR_SINGERS = 4           # voices on each note
CHOIR_SPREAD = 7.0          # how far apart they sing, cents (standard deviation)
CHOIR_WIDTH = 0.8           # they stand from -this to +this across the stereo picture
CHOIR_UNEVEN = 0.8          # the softest singer's level beside the loudest
CHOIR_TILT = 1.0            # the voice before the mouth shapes it: harmonic k at 1 / k**tilt
CHOIR_VIBRATO = (4.4, 5.6, 0.0015, 0.0040)   # each singer's vibrato: slowest and fastest Hz, least and most depth (share of pitch)
CHOIR_STEADY = (0.4, 2.5)   # a note starts straight: the vibrato comes in between these seconds
CHOIR_LATE = 0.6            # each singer comes in up to this many seconds after the bar line
CHOIR_ATTACK = 2.2          # seconds: the choir swells in under the organ
CHOIR_RELEASE = 2.8         # seconds
# The vowel each stem's choir sings: the mouth's resonances as (centre Hz, sharpness).
VOWELS = {
    "title": ((700.0, 5.0), (1200.0, 6.0), (2600.0, 8.0), (3400.0, 8.0)),   # "ah"
    "play": ((540.0, 4.0), (850.0, 5.0), (2500.0, 8.0)),                    # "oh": darker, and still heard on small speakers
    "height": ((540.0, 4.0), (850.0, 5.0), (2500.0, 8.0)),                  # the same "oh", higher up
    "swell": ((700.0, 5.0), (1200.0, 6.0), (2600.0, 8.0), (3400.0, 8.0)),
}

ARP_STEPS = 16              # arpeggio notes in a bar (0.625 s each)
ARP_CELL = (0, 1, 2, 1, 3, 1, 2, 1)     # which of the bar's four notes each step plays
ARP_STOPS = ((2, 1.00), (4, 0.35), (6, 0.10), (8, 0.06))    # a flute stop
ARP_SHAPE = (0.04, 0.9, 2.2, 0.5)       # each note: attack s, how fast it dies (tau, s), how long it rings (s), the fade at its end (s)
ARP_ACCENT = 0.75           # the steps between the first of each cell play this much softer
ARP_PAN = 0.35              # the steps alternate left and right by this much

# "motion": the same pattern and the same flute stop an octave and more lower, each note shorter
# and drier so the steps stay apart in the room.
MOTION_SHAPE = (0.03, 0.45, 1.3, 0.4)   # attack s, tau s, ring s, end fade s
MOTION_STOPS = ((2, 1.00), (4, 0.60), (6, 0.35), (8, 0.30), (12, 0.10))     # the flute with more of its upper stops: heard over the pedal
MOTION_PAN = 0.45

# "height": the organ's and the choir's notes above D4, the ones "play" leaves out, in play's tone.
# Not the B flat above it (Bb4): the swell's A4 would sit a semitone under it.
HEIGHT_SKIP = (70,)

# "pulse": a heartbeat on every beat. Its first sound is the pedal itself, swelling: the drone's
# own sines (so each beat adds to the drone in step, never against it) under a short envelope.
# Its second, softer and a little later, is a flute note on the bar's lowest chord note above the
# pedal (A3, Bb3 or G3), which the organ holds too.
PULSE_PEDAL = {1.0: 1.00, 2.0: 1.10, 3.0: 0.50, 4.0: 0.90, 6.0: 0.35}  # which of the drone's partials beat, and how strongly
PULSE_SHAPE = (0.035, 0.20, 1.0, 0.3)   # each beat: attack s, tau s, ring s, end fade s
PULSE_SECOND = (0.3125, 0.030, 0.16, 0.8, 0.3)      # the second sound: seconds after the beat, then its shape
PULSE_STOPS = ((2, 1.00), (4, 0.60), (6, 0.20))
PULSE_WEAK = 0.8            # the beats after a bar's first play this much softer
PULSE_PAN = 0.15            # the second sound sits this far right

BELL_PARTIALS = ((0.5, 0.20), (1.0, 1.00), (2.0, 0.40), (2.76, 0.25), (4.07, 0.10), (5.4, 0.06))   # (multiple of the note, level)
BELL_SHAPE = (0.006, 2.2, 0.8, 9.0, 1.0)    # attack s, the note's own tau s, how much sooner higher partials die (power), ring s, end fade s

# ------------------------------------------------------------ the mix and the room
# How loud each part is in each stem (its RMS over the loop, before the room). No entry: not in that stem.
# The stems share one scale, so these also set how loud the stems are beside each other. The
# title's column is its balance (drone 0.80, organ 1.00, choir 0.85, arpeggio 0.34, bells 0.26)
# times 1.65, which brings the title alone about as near PEAK as the last tier with the swell.
LEVELS = {
    "drone": {"title": 1.32, "play": 0.85, "pulse": 0.50},
    "organ": {"title": 1.65, "play": 0.80, "height": 0.60},
    "choir": {"title": 1.40, "play": 0.60, "height": 0.60},
    "arpeggio": {"title": 0.56},
    "bells": {"title": 0.43},
    "second": {"pulse": 0.30},
    "motion": {"motion": 0.90},
}
# How much of each stem goes into the room. The room answers the middle of the spectrum most, so
# for this music 0.5 comes out a little under the dry sound, and 0.9 well over it.
WET = {"title": 0.50, "play": 0.45, "pulse": 0.20, "motion": 0.30, "height": 0.50, "swell": 0.90}
SWELL_TRIM = 0.30           # the swell's level beside the loops: at this its peak is about that of "play" alone
REVERB_SECONDS = 7.0        # how long the room's answer is kept
# The room, band by band: (from Hz, to Hz, level, seconds to fall 60 dB). The lows stay out of it,
# so the drone stays firm, and the highs die first, so the tail darkens.
ROOM_BANDS = (
    (150.0, 300.0, 0.30, 6.0),
    (300.0, 600.0, 0.65, 6.5),
    (600.0, 1200.0, 1.00, 6.0),
    (1200.0, 2400.0, 1.00, 5.0),
    (2400.0, 4800.0, 0.90, 3.5),
    (4800.0, 9000.0, 0.70, 2.2),
)
ROOM_ONSET = 0.08           # seconds for the room to answer: no slap, a slow bloom
ROOM_FADE = 0.5             # the answer's last seconds are faded out, so it ends at zero

# ------------------------------------------------------------ the swell
SWELL_SECONDS = 8.0         # the whole one-shot
SWELL_RISE = 3.0            # seconds to the bloom
SWELL_FALL = 2.2            # seconds the players take to stop after it; the room carries the rest
SWELL_FADE = 2.5            # the last seconds are faded to exactly zero
SWELL_SURGE = 2.0           # the rise's power: 1 is even, 2 holds back and then comes fast
SWELL_LATE = (0.3, 3.0)     # the bright parts start this share of the way into the rise, and rise by this power
# Its parts: the notes and the level of each. D and A only, the pedal and its fifth, so it fits
# over every chord. No A sits right beside the Bb3 that "play" holds in bars 2 and 7; the A4 is a
# major seventh over it, a colour and not a clash (it measures level with that Bb's octave partial,
# and both are some 15 dB under the swell's D).
SWELL_PARTS = {
    "low": ((50, 62), 1.00),            # D3 D4 on the organ's dark stops, whose 16' adds D2
    "choir": ((62, 69, 74), 0.80),      # D4 A4 D5
    "bright": ((62, 69, 74), 0.45),     # the same on the full organ, opening late
    "shimmer": ((86, 93, 98), 0.14),    # D6 A6 D7: pure tones, beating
}
SWELL_SINGERS = 5           # voices on each of its sung notes
SHIMMER = ((-6.0, -0.7), (0.0, 0.0), (7.0, 0.7))    # each shimmer note is three sines: (cents off pitch, pan)

# ------------------------------------------------------------ the doubling
HALF_TAPS = 12              # samples each side of a gap that are weighed to fill it
KAISER = 9.0                # the weights' window: images of the music stay 90 dB down
CHUNK = 1 << 16             # samples worked on at a time where a whole loop at once would cost memory
EDGE = 0.003                # seconds of fade at each end of the swell

Tape = list[np.ndarray]     # a stereo sound at RATE: its left and its right side, float32


# ------------------------------------------------------------ building blocks
def _rng(seed: int, name: str) -> np.random.Generator:
    """Each part's own generator, so changing one part leaves the others' samples alone."""
    return np.random.default_rng([seed, zlib.crc32(name.encode())])


def _times(duration: float) -> np.ndarray:
    """The times of the samples of a sound this long, at RATE."""
    return np.arange(int(round(duration * RATE))) / RATE


def _tone(stem: str, freq: float) -> float:
    """How much of a partial at freq (Hz) a stem lets through."""
    if freq > TOP:
        return 0.0
    centre, width, depth = MUD
    dip = 1.0 - depth * np.exp(-0.5 * (np.log2(freq / centre) / width) ** 2)
    return float(dip / np.sqrt(1.0 + (freq / TONE[stem]) ** 4))


def _table(partials: list[tuple[int, float]]) -> np.ndarray:
    """One cycle of a wave with these (harmonic, level) partials, as two rows: its points, and the
    step from each point to the next, for reading between them."""
    turn = 2.0 * np.pi * np.arange(TABLE) / TABLE
    wave = np.zeros(TABLE)
    for harmonic, level in partials:
        wave += level * np.sin(harmonic * turn)
    return np.stack([wave, np.roll(wave, -1) - wave]).astype(np.float32)


@functools.lru_cache(maxsize=None)
def _pipe_table(stem: str, note: int, stops: tuple[tuple[int, float], ...]) -> np.ndarray:
    """An organ note in a stem's tone. The table's own pitch is an octave below the note, so the
    16' stop is harmonic 1."""
    low = midi(note - 12)
    return _table([(h, level * _tone(stem, h * low)) for h, level in stops])


@functools.lru_cache(maxsize=None)
def _choir_table(stem: str, note: int) -> np.ndarray:
    """A sung note: a voice's harmonics, shaped by the stem's vowel and tone. Every note is set to
    the same loudness, or the ones whose harmonics land on a resonance would stick out."""
    freq = midi(note)
    partials = []
    for k in range(1, int(TOP / freq) + 1):
        mouth = 1.0
        for centre, sharp in VOWELS[stem]:
            r = k * freq / centre
            mouth /= np.sqrt((1.0 - r * r) ** 2 + (r / sharp) ** 2)
        partials.append((k, k ** -CHOIR_TILT * mouth * _tone(stem, k * freq)))
    loud = np.sqrt(sum(level * level for _, level in partials))
    return _table([(k, level / loud) for k, level in partials])


def _tape(frames: int) -> Tape:
    return [np.zeros(frames, dtype=np.float32), np.zeros(frames, dtype=np.float32)]


def _add(tape: Tape, x: np.ndarray, at: float, pan: float = 0.0, gain: float = 1.0) -> None:
    """Add x into a tape, starting `at` seconds in. What runs past the end comes back in at the
    start: that is what makes a loop seamless."""
    n = tape[0].size
    i = int(round(at * RATE)) % n
    head = min(x.size, n - i)
    angle = (pan + 1.0) * np.pi / 4.0                   # equal power: the two gains' squares add to 1
    for row, g in ((tape[0], gain * np.cos(angle)), (tape[1], gain * np.sin(angle))):
        row[i:i + head] += g * x[:head]
        if head < x.size:
            row[:x.size - head] += g * x[head:]


def _voice(tapes: dict[str, Tape], tables: dict[str, np.ndarray], cycles: np.ndarray,
           shape: np.ndarray, at: float, pan: float, gain: float = 1.0) -> None:
    """One voice into every stem that has a table for it. `cycles` is its phase, in turns, sample
    by sample (it is used up); every stem reads its own table at the same phase, so the stems stay
    in step. Past the phase, the work is in single precision: this is where the build's time goes."""
    cycles -= np.floor(cycles)
    cycles *= TABLE
    i = cycles.astype(np.intp)
    cycles -= i
    between = cycles.astype(np.float32)
    for stem, (points, steps) in tables.items():
        x = steps[i]
        x *= between
        x += points[i]
        x *= shape
        _add(tapes[stem], x, at, pan, gain)


def _blend(mix: dict[str, Tape], part: dict[str, Tape], levels: dict[str, float]) -> None:
    """Add a finished part into each stem's mix at its level, measured as RMS over the whole tape."""
    for stem, tape in part.items():
        rms = np.sqrt(sum(float(np.vdot(side, side)) for side in tape) / (2 * tape[0].size))
        for into, side in zip(mix[stem], tape):
            side *= np.float32(levels[stem] / max(rms, 1e-12))
            into += side


# ------------------------------------------------------------ the parts
def _plays(stem: str, note: int) -> bool:
    """Whether a stem has this note of the organ's and the choir's chords: "title" has them all,
    "play" the ones up to PLAY_TOP, "height" the ones above it."""
    if stem == "height":
        return note > PLAY_TOP and note not in HEIGHT_SKIP
    return stem == "title" or note <= PLAY_TOP


def _struck(t: np.ndarray, attack: float, tau: float, ring: float, end: float) -> np.ndarray:
    """A struck note's loudness over t: a smooth rise, a fall by e every tau seconds, and a fade
    over the last `end` seconds before `ring`, so it stops at zero."""
    return smoothstep(0.0, attack, t) * np.exp(-np.maximum(t - attack, 0.0) / tau) * (1.0 - smoothstep(ring - end, ring, t))


def _beats(n: int) -> np.ndarray:
    """The pulse's envelope over the whole loop, n samples at RATE: one swell on every beat."""
    t = _times(PULSE_SHAPE[2])
    shape = _struck(t, *PULSE_SHAPE).astype(np.float32)
    out = np.zeros(n, dtype=np.float32)
    for bar in range(len(SCORE)):
        for beat in range(BEATS):
            i = int(round((bar + beat / BEATS) * BAR_SECONDS * RATE))
            out[i:i + shape.size] += shape * np.float32(PULSE_BARS[bar] * (1.0 if beat == 0 else PULSE_WEAK))
    return out      # the last beat's ring ends before the loop does, so nothing has to wrap


def _drone(tapes: dict[str, Tape], rng: np.random.Generator) -> None:
    """The pedal. Each sine turns a whole number of times in the loop, so it has no seam. "pulse"
    gets the same sines under its beats' envelope."""
    n = next(iter(tapes.values()))[0].size
    pedal = midi(DRONE_NOTE)
    beats = _beats(n) if "pulse" in tapes else None
    for multiple, level, wobble, apart in DRONE:
        turns = int(round(pedal * multiple * n / RATE))
        for k, gain, pan in ((turns, level, -apart), (turns + wobble, level * DRONE_BEAT, apart)):
            start = rng.uniform(0.0, 2.0 * np.pi)
            for a in range(0, n, CHUNK):
                x = np.sin(2.0 * np.pi * k / n * np.arange(a, min(a + CHUNK, n)) + start).astype(np.float32)
                for stem, tape in tapes.items():
                    if stem != "pulse":
                        _add(tape, x, a / RATE, pan, gain * _tone(stem, k * RATE / n))
                    elif multiple in PULSE_PEDAL:
                        _add(tape, x * beats[a:a + x.size], a / RATE, pan,
                             gain / level * PULSE_PEDAL[multiple] * _tone(stem, k * RATE / n))


def _second(tapes: dict[str, Tape], rng: np.random.Generator) -> None:
    """The heartbeat's second sound: a short flute note on the bar's lowest note above the pedal."""
    after, *shape = PULSE_SECOND
    t = _times(shape[2])
    shape = _struck(t, *shape).astype(np.float32)
    for bar, (_, notes, _, _) in enumerate(SCORE):
        tables = {stem: _pipe_table(stem, notes[1], PULSE_STOPS) for stem in tapes}
        for beat in range(BEATS):
            _voice(tapes, tables, midi(notes[1] - 12) * t, shape, (bar + beat / BEATS) * BAR_SECONDS + after,
                   PULSE_PAN, PULSE_BARS[bar] * (1.0 if beat == 0 else PULSE_WEAK))


def _organ(tapes: dict[str, Tape], rng: np.random.Generator) -> None:
    """The chords: each note three pipes a few cents apart, left, centre and right."""
    t = _times(BAR_SECONDS + ORGAN_RELEASE)
    shape = held(t, ORGAN_ATTACK, BAR_SECONDS - ORGAN_ATTACK, ORGAN_RELEASE).astype(np.float32)
    for bar, (_, notes, _, _) in enumerate(SCORE):
        for note in notes:
            tables = {stem: _pipe_table(stem, note, ORGAN_STOPS[stem]) for stem in tapes if _plays(stem, note)}
            for cents, pan in ORGAN_CHORUS:
                freq = midi(note - 12 + (cents + rng.normal(0.0, ORGAN_DRIFT)) / 100.0)
                _voice(tapes, tables, freq * t + rng.random(), shape, bar * BAR_SECONDS, pan, ORGAN_BARS[bar])


def _singer(tapes: dict[str, Tape], tables: dict[str, np.ndarray], note: int, t: np.ndarray, shape: np.ndarray,
            steady: np.ndarray, at: float, gain: float, rng: np.random.Generator) -> None:
    """One voice of the choir: a little off pitch, with its own vibrato, which is written as a
    wobble of the time the voice reads its wave at. `steady` brings the vibrato in."""
    slow, fast, least, most = CHOIR_VIBRATO
    rate, depth = 2.0 * np.pi * rng.uniform(slow, fast), rng.uniform(least, most)
    cycles = rate * t
    cycles += rng.uniform(0.0, 2.0 * np.pi)
    np.sin(cycles, out=cycles)
    cycles *= steady
    cycles *= depth / rate
    cycles += t
    cycles *= midi(note + rng.normal(0.0, CHOIR_SPREAD) / 100.0)
    cycles += rng.random()
    _voice(tapes, tables, cycles, shape, at, rng.uniform(-CHOIR_WIDTH, CHOIR_WIDTH), gain * rng.uniform(CHOIR_UNEVEN, 1.0))


def _choir(tapes: dict[str, Tape], rng: np.random.Generator) -> None:
    """The same chords, sung: a few singers on each note, each coming in a little after the bar line."""
    t = _times(BAR_SECONDS + CHOIR_RELEASE)
    shape = held(t, CHOIR_ATTACK, BAR_SECONDS - CHOIR_ATTACK, CHOIR_RELEASE).astype(np.float32)
    steady = smoothstep(*CHOIR_STEADY, t)
    for bar, (_, _, notes, _) in enumerate(SCORE):
        for note in notes:
            tables = {stem: _choir_table(stem, note) for stem in tapes if _plays(stem, note)}
            for _ in range(CHOIR_SINGERS):
                _singer(tapes, tables, note, t, shape, steady, bar * BAR_SECONDS + rng.uniform(0.0, CHOIR_LATE),
                        CHOIR_BARS[bar], rng)


def _broken(tapes: dict[str, Tape], rng: np.random.Generator, rows, bars, shape: np.ndarray, stops, pan: float) -> None:
    """A broken chord on flute stops: each bar's four notes (rows) walked through in ARP_CELL,
    each bar's level (bars) sliding to the next one's."""
    t = _times(shape.size / RATE)
    for bar, notes in enumerate(rows):
        for step in range(ARP_STEPS):
            along = step / ARP_STEPS
            gain = (1.0 - along) * bars[bar] + along * bars[(bar + 1) % len(rows)]
            if gain <= 0.0:
                continue
            note = notes[ARP_CELL[step % len(ARP_CELL)]]
            tables = {stem: _pipe_table(stem, note, stops) for stem in tapes}
            accent = 1.0 if step % len(ARP_CELL) == 0 else ARP_ACCENT
            _voice(tapes, tables, midi(note - 12) * t + rng.random(), shape, (bar + along) * BAR_SECONDS,
                   pan * (1.0 if step % 2 else -1.0), gain * accent)


def _arpeggio(tapes: dict[str, Tape], rng: np.random.Generator) -> None:
    """The title's: slow and high, coming in as the loop grows and gone before it repeats."""
    attack, tau, ring, end = ARP_SHAPE
    t = _times(ring)
    shape = (decay(t, tau, attack) * (1.0 - smoothstep(ring - end, ring, t))).astype(np.float32)
    _broken(tapes, rng, [row[3] for row in SCORE], ARP_BARS, shape, ARP_STOPS, ARP_PAN)


def _motion(tapes: dict[str, Tape], rng: np.random.Generator) -> None:
    """Play's: the same walk, low, in every bar."""
    shape = _struck(_times(MOTION_SHAPE[2]), *MOTION_SHAPE).astype(np.float32)
    _broken(tapes, rng, MOTION, MOTION_BARS, shape, MOTION_STOPS, MOTION_PAN)


def _bells(tapes: dict[str, Tape], rng: np.random.Generator) -> None:
    """A few struck bells: partials that are not whole multiples, the higher ones dying sooner."""
    attack, tau, sooner, ring, end = BELL_SHAPE
    t = _times(ring)
    fade = 1.0 - smoothstep(ring - end, ring, t)
    shapes = [decay(t, tau / multiple ** sooner, attack) * fade for multiple, _ in BELL_PARTIALS]
    for bar, beat, note, level, pan in BELLS:
        for stem, tape in tapes.items():
            x = np.zeros(t.size)
            for (multiple, part), shape in zip(BELL_PARTIALS, shapes):
                freq = midi(note) * multiple
                x += part * _tone(stem, freq) * np.sin(2.0 * np.pi * freq * t + rng.uniform(0.0, 2.0 * np.pi)) * shape
            _add(tape, x.astype(np.float32), (bar + beat / BEATS) * BAR_SECONDS, pan, level)


PARTS = {"drone": _drone, "organ": _organ, "choir": _choir, "arpeggio": _arpeggio, "bells": _bells,
         "second": _second, "motion": _motion}


# ------------------------------------------------------------ the room and the doubling
def _room(rng: np.random.Generator) -> np.ndarray:
    """The room's answer to a click, left and right, at RATE: noise that dies away, each band at
    its own speed. The two sides are different noise, which is what makes it wide."""
    t = seconds(REVERB_SECONDS)
    edges = smoothstep(0.0, ROOM_ONSET, t) * (1.0 - smoothstep(REVERB_SECONDS - ROOM_FADE, REVERB_SECONDS, t))
    sides = []
    for _ in range(2):
        hiss = rng.standard_normal(t.size)
        x = np.zeros(t.size)
        for lo, hi, level, fall in ROOM_BANDS:
            x += level * unit(band(hiss, lo, hi)) * np.exp(-6.91 * t / fall)      # e**-6.91 is 60 dB down
        x = (x * edges)[::SAMPLE_RATE // RATE]              # nothing in it above TOP, so every other sample will do
        sides.append(x / np.sqrt(np.sum(x * x)))            # as loud as what goes in, for a steady sound
    return np.stack(sides).astype(np.float32)


def _rfft(x: np.ndarray, n: int) -> np.ndarray:
    """x's spectrum over n samples, in single precision. numpy's default scaling sends float32
    through its double-precision path, at eight times the memory; norm="forward" doesn't, and the
    scale is put back here."""
    spectrum = np.fft.rfft(x, n, norm="forward")
    spectrum *= n
    return spectrum


def _reverb(tape: Tape, room: list[np.ndarray], wet: float) -> None:
    """Put a tape in the room, in place. `room` is the room's two spectra over the tape's length
    (_rfft of each side of _room), worked out once for all the loops. The convolution is circular
    (one FFT over the whole tape), so a loop's tail comes round to its start. A one-shot needs
    silence at its end for the tail."""
    n = tape[0].size
    middle = tape[0] + tape[1]
    middle *= np.float32(0.5 * wet)
    middle = _rfft(middle, n)
    for side in range(2):
        tape[side] += np.fft.irfft(room[side] * middle, n)


def _double(x: np.ndarray, out: np.ndarray) -> None:
    """Write x, taken as a loop at RATE, into out at twice the rate. The samples in between are a
    weighted sum of their neighbours: a windowed sinc, the smooth curve through the samples."""
    weights = np.sinc(np.arange(HALF_TAPS) + 0.5) * np.kaiser(2 * HALF_TAPS, KAISER)[HALF_TAPS:]
    weights = (weights / (2.0 * weights.sum())).astype(np.float32)
    out[0::2] = x
    between = out[1::2]
    for a in range(0, x.size, CHUNK):
        m = min(CHUNK, x.size - a)
        near = x.take(np.arange(a - HALF_TAPS + 1, a + m + HALF_TAPS), mode="wrap")    # near[HALF_TAPS - 1] is x[a]
        total = np.zeros(m, dtype=np.float32)
        for j, w in enumerate(weights):         # the gap after x[i]: x[i - j] to its left, x[i + 1 + j] to its right
            total += w * (near[HALF_TAPS - 1 - j:HALF_TAPS - 1 - j + m] + near[HALF_TAPS + j:HALF_TAPS + j + m])
        between[a:a + m] = total


def _finish(tape: Tape) -> np.ndarray:
    """A tape at RATE as a stem (frames, 2) at SAMPLE_RATE, still on the parts' scale (_scale sets
    the level). The tape is used up: each side is let go as soon as it is written, which keeps the
    build's memory down."""
    out = np.empty((2 * tape[0].size, 2), dtype=np.float32)
    for side in range(2):
        _double(tape[side], out[:, side])
        tape[side] = None
    return out


def _peak(stems: dict[str, np.ndarray], mix: dict[str, float]) -> float:
    """The largest sample of a mix of stems, summed a stretch at a time."""
    frames = stems[next(iter(mix))].shape[0]
    top = 0.0
    for a in range(0, frames, 4 * CHUNK):
        total = sum(np.float32(level) * stems[name][a:a + 4 * CHUNK] for name, level in mix.items())
        top = max(top, float(total.max()), -float(total.min()))
    return top


def _scale(stems: dict[str, np.ndarray]) -> None:
    """One gain for every stem, in place: the largest that keeps TITLE_MIX at PEAK or under, and
    every tier's mix and GAME_OVER_MIX at PEAK or under with the swell at SWELL_LEVEL on top. The
    swell counts at its own peak, because it can land anywhere in the loop."""
    over = SWELL_LEVEL * _peak(stems, {"swell": 1.0})
    most = max([_peak(stems, TITLE_MIX)] + [_peak(stems, mix) + over for mix in [GAME_OVER_MIX] + [m for _, m in TIERS]])
    gain = np.float32(PEAK * (1.0 - 1e-5) / max(most, 1e-12))       # a hair under, so rounding can't carry a sum past PEAK
    for x in stems.values():
        x *= gain


# ------------------------------------------------------------ the stems
def _swell(seed: int, room: np.ndarray) -> np.ndarray:
    """The one-shot: a surge on D and A that opens as it rises, and the room after it. Like
    _finish, it leaves the level to _scale."""
    rng = _rng(seed, "swell")
    t = _times(SWELL_RISE + SWELL_FALL)
    stop = 1.0 - smoothstep(SWELL_RISE, SWELL_RISE + SWELL_FALL, t)
    surge = (smoothstep(0.0, SWELL_RISE, t) ** SWELL_SURGE * stop).astype(np.float32)
    after, power = SWELL_LATE
    late = (smoothstep(after * SWELL_RISE, SWELL_RISE, t) ** power * stop).astype(np.float32)     # the bright parts come last
    steady = smoothstep(*CHOIR_STEADY, t)
    frames = int(round((SWELL_SECONDS + REVERB_SECONDS) * RATE))        # room after it for the tail
    mix = {"swell": _tape(frames)}
    for name, (notes, level) in SWELL_PARTS.items():
        part = {"swell": _tape(frames)}
        for note in notes:
            if name == "choir":
                for _ in range(SWELL_SINGERS):
                    _singer(part, {"swell": _choir_table("swell", note)}, note, t, surge, steady, 0.0, 1.0, rng)
            elif name == "shimmer":
                for cents, pan in SHIMMER:
                    x = np.sin(2.0 * np.pi * midi(note + cents / 100.0) * t + rng.uniform(0.0, 2.0 * np.pi))
                    _add(part["swell"], x.astype(np.float32) * late, 0.0, pan)
            else:
                stops = ORGAN_STOPS["play" if name == "low" else "swell"]
                for cents, pan in ORGAN_CHORUS:
                    _voice(part, {"swell": _pipe_table("swell", note, stops)}, midi(note - 12 + cents / 100.0) * t + rng.random(),
                           surge if name == "low" else late, 0.0, pan)
        _blend(mix, part, {"swell": level * SWELL_TRIM})
    _reverb(mix["swell"], [_rfft(side, frames) for side in room], WET["swell"])
    t = _times(SWELL_SECONDS)
    fade = (1.0 - smoothstep(SWELL_SECONDS - SWELL_FADE, SWELL_SECONDS, t)).astype(np.float32)
    out = _finish([side[:t.size] * fade for side in mix["swell"]])
    e = int(EDGE * SAMPLE_RATE)
    ramp = (0.5 - 0.5 * np.cos(np.pi * np.arange(e) / e)).astype(np.float32)[:, None]
    out[:e] *= ramp
    out[-e:] *= ramp[::-1]
    out[0] = out[-1] = 0.0      # the ramp's ends are 0, but a sample times 0 can be -0.0
    return out


def build(seed: int = 0, rate: int = SAMPLE_RATE) -> dict[str, np.ndarray]:
    """Every stem, the same for the same seed, all on one scale (see _scale)."""
    if rate != SAMPLE_RATE:
        raise ValueError(f"the music is built at {SAMPLE_RATE} Hz")
    room = _room(_rng(seed, "room"))
    stems = {"swell": _swell(seed, room)}
    frames = int(round(LOOP_SECONDS * RATE))
    mix = {stem: _tape(frames) for stem in LOOPS}
    for name, make in PARTS.items():
        part = {stem: _tape(frames) for stem in LOOPS if stem in LEVELS[name]}
        make(part, _rng(seed, name))
        _blend(mix, part, LEVELS[name])
        del part
    room = [_rfft(side, frames) for side in room]
    for stem in LOOPS:
        _reverb(mix[stem], room, WET[stem])
        stems[stem] = _finish(mix.pop(stem))
    del room
    stems = {stem: stems[stem] for stem in STEMS}
    _scale(stems)
    return stems
