"""Mixes the cues that are playing, the beds and the music into stereo blocks for a sound card
or a file.

The game's thread only queues commands: play, bed, stop and level. mix() takes them off the
queue and is the only code that touches the voices. A sound card's own thread calls mix() for
each block it needs, and a tool writing a file calls it in a loop; both run the same code.

- A voice is one cue playing: its samples, a left and a right gain (equal-power panning) and
  where it has got to. A delayed voice starts below zero and waits. A cue is mono, or stereo
  as (samples, 2), whose two sides get the same two gains.
- At most VOICES play at once, and each cue may set its own smaller limit. Past a limit the
  oldest voice is cut, with a CUT_FADE fade so the cut doesn't click. stop() fades everything
  out over the longer STOP_FADE, so the long tails of the big moments end softly.
- hold() holds every cue playing or waiting, where it is: one that is sounding fades out over
  HOLD_FADE, and none moves on, a delay included, until release() lets them go on from there,
  fading back in. The game holds them while it is paused, so its sounds stop and go with the
  world. A cue started while others are held plays as usual (the pause screen's own), and the
  music's one-shots are never held. stop() drops the held ones.
- A bed is a loop that always plays. Its level and speed follow targets the game sets every
  frame, and both slide across a block instead of jumping. A bed given a glide moves its speed
  no faster than an octave in that many seconds, so a change of note is a slide.
- The deck is the music: stereo loops of one length, read at one position so that they stay in
  step, each at a level that slides toward the one the game wants. The game hands the deck its
  loops and the levels it wants by swapping references, not through the queue, so nothing is
  lost however long nobody mixes. Its one-shots (the swell) play as voices, at the music's own
  scale: not panned, and not cut by stop().
- Two buses, each with a level the player sets with a slider: music (the deck's loops and its
  one-shots) and effects (the cues and the beds). A level slides across a block like a bed's,
  and at exactly 1 it leaves the sound as it was. The master level (M's mute, and the fade as
  a sound card closes) does the same to their sum, then a soft limiter keeps it below 1: below
  KNEE it changes nothing, and above it bends smoothly toward 1.
"""
from __future__ import annotations

from collections import Counter, deque
from dataclasses import dataclass

import numpy as np

from .synth import SAMPLE_RATE, Bank

VOICES = 32            # cues playing at once, at most
CUT_FADE = 0.005       # seconds of fade when a voice is cut to make room
STOP_FADE = 0.3        # seconds of fade when stop() cuts everything (a new run, back to the title)
HOLD_FADE = 0.005      # seconds a held cue takes to fade out, and to come back once released
KNEE = 0.8             # the limiter leaves the sum alone below this
QUEUE = 1024           # commands kept if nobody is mixing (the oldest go first)
CENTRE = 0.5 ** 0.5    # each side's gain for a sound in the middle (equal power)
LEVELS = ("music", "effects", "master")     # the levels set_level sets: the two buses, then their sum


def pan_gains(pan: float) -> tuple[float, float]:
    """Left and right gains for a pan from -1 (left) to 1 (right), with the same total power."""
    a = (min(1.0, max(-1.0, pan)) + 1.0) * np.pi / 4.0
    return float(np.cos(a)), float(np.sin(a))


@dataclass
class Voice:
    name: str
    samples: np.ndarray      # float32: mono (n,), or stereo (n, 2)
    left: float
    right: float
    pos: int                 # the next sample to play; below 0 while a delay runs
    end: int                 # where it stops (sooner than the samples' end once it is cut)
    cut: bool = False
    music: bool = False      # one of the deck's one-shots: stop() leaves it alone, and hold() too
    fade: int = 1            # once cut: the frames its fade lasts
    held: bool = False       # hold() has it: it fades to silence and waits where it is
    level: float = 1.0       # the hold's gain now: 1 playing, 0 silent while held, between while fading


class Bed:
    """A loop that plays all the time. Its level and speed follow targets, sliding across a block.
    glide: 0 lets the speed reach its target within a block; more, and it moves no faster than an
    octave in `glide` seconds."""

    def __init__(self, loop: np.ndarray):
        self.loop = loop
        self.pos = 0.0
        self.gain = 0.0
        self.target = 0.0
        self.rate = 1.0
        self.target_rate = 1.0
        self.glide = 0.0

    def render(self, frames: int) -> np.ndarray | None:
        if self.gain == 0.0 and self.target == 0.0:
            self.rate = self.target_rate
            return None
        rate = self.target_rate
        if self.glide > 0.0 and rate != self.rate:
            most = frames / SAMPLE_RATE / self.glide                        # octaves it may move in this block
            rate = self.rate * 2.0 ** max(-most, min(most, float(np.log2(rate / self.rate))))
        n = self.loop.size
        steps = np.linspace(self.rate, rate, frames, endpoint=False)
        at = self.pos + np.concatenate(([0.0], np.cumsum(steps[:-1])))
        i = np.floor(at).astype(np.int64)
        frac = at - i
        i %= n
        x = self.loop[i] * (1.0 - frac) + self.loop[(i + 1) % n] * frac
        x *= np.linspace(self.gain, self.target, frames, endpoint=False)
        self.pos = float((self.pos + steps.sum()) % n)
        self.gain, self.rate = self.target, rate
        return x


class Level:
    """A gain the game sets, which slides there across the next block instead of jumping, so a
    change never clicks."""

    def __init__(self):
        self.gain = 1.0          # where it is now (the mixing side only)
        self.target = 1.0        # where the game wants it

    def apply(self, x: np.ndarray | None) -> None:
        """Scale a block by this level, in place, sliding from where it was to its target; at
        exactly 1 it leaves the block alone. Either way it is at its target after the block,
        even with nothing to scale (x None)."""
        if x is not None:
            if self.gain != self.target:
                x *= np.linspace(self.gain, self.target, x.shape[0], endpoint=False, dtype=np.float32)[:, None]
            elif self.gain != 1.0:
                x *= self.gain
        self.gain = self.target


def _as_float(x: np.ndarray) -> np.ndarray:
    """A stretch of music as float32 from -1 to 1; the deck may hold its loops as int16."""
    if x.dtype == np.int16:
        return x.astype(np.float32) * np.float32(1.0 / 32767.0)
    return x.astype(np.float32, copy=False)


class Deck:
    """The music: stereo loops of one length, read at one position, each at its own level.

    The game's side: load(loops, shots) hands over the music (loops: name -> (frames, 2), int16
    or float32, all the same length; shots: name -> a stereo one-shot, such as the swell), and
    want(levels, fade) sets the levels it wants (name -> level; a loop left out goes to 0) and
    how many seconds a level takes to move by 1. Both swap a reference that render() picks up
    at its next block.
    The mixing side: render(frames) slides every level toward its target and returns the sum,
    or None while there is nothing to hear."""

    def __init__(self):
        self.loops: dict[str, np.ndarray] = {}
        self.shots: dict[str, np.ndarray] = {}
        self.level: dict[str, float] = {}       # where each loop's level is now (mixing side only)
        self.pos = 0                             # the next frame of every loop
        self.wanted: tuple[dict[str, float], float] = ({}, 1.0)
        self._pending: tuple[dict, dict] | None = None

    # ------------------------------------------------------------ the game's side
    def load(self, loops: dict[str, np.ndarray], shots: dict[str, np.ndarray] | None = None) -> None:
        lengths = {x.shape[0] for x in loops.values()}
        if len(lengths) > 1 or any(x.ndim != 2 or x.shape[1] != 2 for x in loops.values()):
            raise ValueError("the deck's loops must be stereo and all the same length")
        # The shots play as voices, which take float32: turned here, on the game's side, once
        self._pending = (dict(loops), {name: _as_float(x) for name, x in (shots or {}).items()})

    def want(self, levels: dict[str, float], fade: float) -> None:
        self.wanted = (dict(levels), max(float(fade), 1e-3))

    @property
    def loaded(self) -> bool:
        return bool(self.loops) or self._pending is not None

    # ------------------------------------------------------------ the mixing side
    def take(self) -> None:
        """Pick up loops the game has handed over. They start from their beginning, silent."""
        pending = self._pending
        if pending is not None:
            self._pending = None
            self.loops, self.shots = pending
            self.level = {name: 0.0 for name in self.loops}
            self.pos = 0

    def render(self, frames: int) -> np.ndarray | None:
        self.take()
        if not self.loops:
            return None
        levels, fade = self.wanted
        step = frames / SAMPLE_RATE / fade                  # the most a level moves in this block
        n = next(iter(self.loops.values())).shape[0]
        a, b = self.pos, self.pos + frames
        out = None
        for name, loop in self.loops.items():
            was = self.level.get(name, 0.0)
            now = was + max(-step, min(step, float(levels.get(name, 0.0)) - was))
            self.level[name] = now
            if was == 0.0 and now == 0.0:
                continue
            part = _as_float(loop[a:b] if b <= n else np.concatenate([loop[a:], loop[:b - n]]))
            if was == now:
                part = part * np.float32(now)
            else:
                part = part * np.linspace(was, now, frames, endpoint=False, dtype=np.float32)[:, None]
            out = part if out is None else out + part
        self.pos = b % n
        return out


class Mixer:
    def __init__(self, bank: Bank, voices: int = VOICES):
        self.cues = bank.cues
        self.beds = {name: Bed(loop) for name, loop in bank.beds.items()}
        self.deck = Deck()
        self.limit = voices
        self.commands: deque = deque(maxlen=QUEUE)
        self.voices: list[Voice] = []
        self.levels = {name: Level() for name in LEVELS}
        # What has happened, for the tools and tests. Only mix() writes these.
        self.started: Counter = Counter()   # cue name -> times started
        self.cuts = 0                       # voices cut to make room
        self.most_voices = 0                # the most playing at once (not counting cut ones fading out)
        self.peak = 0.0                     # the loudest sample before the limiter
        self.limited = 0                    # samples the limiter bent
        self.frames = 0                     # frames mixed

    # ------------------------------------------------------------ the game's side: queue only
    def play(self, name: str, variant: int = 0, gain: float = 1.0, pan: float = 0.0, delay: float = 0.0,
             limit: int | None = None) -> None:
        """Start a cue at the next block. limit: at most this many of this cue at once."""
        self.commands.append(("play", name, variant, gain, pan, delay, limit))

    def bed(self, name: str, gain: float, rate: float = 1.0, glide: float = 0.0) -> None:
        """Set where a bed's level and speed should be. The level slides there over the next block;
        so does the speed, or at an octave per `glide` seconds if glide is more than 0."""
        self.commands.append(("bed", name, gain, rate, glide))

    def stop(self) -> None:
        """Fade out every cue that is playing and drop those still waiting or held (the beds and
        the music go on)."""
        self.commands.append(("stop",))

    def hold(self) -> None:
        """Hold every cue playing or waiting now, where it is, until release(). Cues started
        after this play as usual."""
        self.commands.append(("hold", True))

    def release(self) -> None:
        """Let the held cues go on from where they were held."""
        self.commands.append(("hold", False))

    def set_level(self, name: str, gain: float) -> None:
        """Set where a level should be: "music" or "effects" (a bus), or "master" (their sum). It
        slides there over the next block."""
        if name not in self.levels:
            raise KeyError(f"no level called {name!r}; there are {LEVELS}")
        self.commands.append(("level", name, gain))

    def set_master(self, gain: float) -> None:
        self.set_level("master", gain)

    # ------------------------------------------------------------ the mixing side
    def mix(self, frames: int) -> np.ndarray:
        """The next `frames` frames as a (frames, 2) float32 array, from -1 to 1."""
        self.deck.take()                          # first, so a command can start a shot it just brought
        while self.commands:
            self._run(self.commands.popleft())
        out = np.zeros((max(frames, 0), 2), dtype=np.float32)     # the effects bus: the beds and the cues
        if frames <= 0:                           # a frame shorter than one sample: nothing to mix yet
            return out
        for bed in self.beds.values():
            x = bed.render(frames)
            if x is not None:
                out += (CENTRE * x)[:, None]
        music = self.deck.render(frames)          # the music bus: a new array (or None), so it can be added to
        playing = []
        hold_frames = max(1, int(HOLD_FADE * SAMPLE_RATE))
        for v in self.voices:
            if v.held and (v.level == 0.0 or v.pos < 0):     # held where it is: silent, and it doesn't move
                if not v.cut:                                # one cut while held just goes
                    playing.append(v)
                continue
            first = max(0, -v.pos)                    # where in this block it starts
            if first >= frames:
                v.pos += frames
                playing.append(v)
                continue
            a = max(v.pos, 0)
            n = min(frames - first, v.end - a)
            if v.held:                                # fading out to its hold: only the fade's frames play
                n = min(n, int(np.ceil(v.level * hold_frames)))
            part = v.samples[a:a + n]
            if v.cut:
                fade = np.clip((v.end - a - np.arange(n)) / v.fade, 0.0, 1.0).astype(np.float32)
                part = part * (fade if part.ndim == 1 else fade[:, None])
            if v.held or v.level != 1.0:              # fading out to its hold, or back in after it
                if v.held:
                    gain = v.level - np.arange(n) / hold_frames
                    v.level = max(0.0, v.level - n / hold_frames)
                else:
                    gain = v.level + (np.arange(n) + 1.0) / hold_frames
                    v.level = min(1.0, v.level + n / hold_frames)
                gain = np.clip(gain, 0.0, 1.0).astype(np.float32)
                part = part * (gain if part.ndim == 1 else gain[:, None])
            if v.music and music is None:
                music = np.zeros_like(out)
            bus = music if v.music else out           # the deck's one-shots are music, the cues effects
            if part.ndim == 1:
                bus[first:first + n, 0] += v.left * part
                bus[first:first + n, 1] += v.right * part
            else:
                bus[first:first + n, 0] += v.left * part[:, 0]
                bus[first:first + n, 1] += v.right * part[:, 1]
            v.pos = a + n
            if v.pos < v.end:
                playing.append(v)
        self.voices = playing
        self.levels["effects"].apply(out)
        self.levels["music"].apply(music)             # it moves even through a block with no music
        if music is not None:
            out += music
        self.levels["master"].apply(out)
        self.peak = max(self.peak, float(np.max(np.abs(out))))
        self._limit(out)
        self.frames += frames
        return out

    def _run(self, command: tuple) -> None:
        kind = command[0]
        if kind == "play":
            self._start(*command[1:])
        elif kind == "bed":
            _, name, gain, rate, glide = command
            bed = self.beds.get(name)
            if bed is not None:
                bed.target, bed.target_rate, bed.glide = float(gain), float(rate), float(glide)
        elif kind == "stop":
            for v in self.voices:
                if not v.music:
                    self._cut(v, STOP_FADE)
        elif kind == "hold":
            for v in self.voices:
                if not v.music:
                    v.held = command[1]
        elif kind == "level":
            self.levels[command[1]].target = float(command[2])

    def _start(self, name: str, variant: int, gain: float, pan: float, delay: float, limit: int | None) -> None:
        music = name not in self.cues and name in self.deck.shots
        variants = [self.deck.shots[name]] if music else self.cues.get(name)
        if not variants or gain <= 0.0:
            return
        live = [v for v in self.voices if not v.cut]
        if limit is not None:
            same = [v for v in live if v.name == name]
            if len(same) >= limit:
                oldest = max(same, key=lambda v: v.pos)
                self._cut(oldest)
                live.remove(oldest)
        if len(live) >= self.limit:
            self._cut(max(live, key=lambda v: v.pos))
            live = [v for v in self.voices if not v.cut]
        samples = variants[variant % len(variants)]
        left, right = (1.0, 1.0) if music else pan_gains(pan)       # the music's shots are at the loops' scale
        self.voices.append(Voice(name, samples, gain * left, gain * right, -int(round(delay * SAMPLE_RATE)),
                                 samples.shape[0], music=music))
        self.started[name] += 1
        self.most_voices = max(self.most_voices, len(live) + 1)

    def _cut(self, v: Voice, fade: float = CUT_FADE) -> None:
        if v.cut:
            return
        v.cut = True
        self.cuts += 1
        v.fade = max(1, int(fade * SAMPLE_RATE))
        if v.pos < 0:                      # still waiting: it just never starts
            v.pos = v.end = 0
        else:
            v.end = min(v.end, v.pos + v.fade)

    def _limit(self, out: np.ndarray) -> None:
        size = np.abs(out)
        over = size > KNEE
        if over.any():
            self.limited += int(over.sum())
            bent = KNEE + (1.0 - KNEE) * np.tanh((size[over] - KNEE) / (1.0 - KNEE))
            out[over] = np.sign(out[over]) * bent
