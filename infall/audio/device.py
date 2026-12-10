"""Plays the mixer through the sound card, with the miniaudio package.

miniaudio calls back from its own thread whenever the card needs more sound, and the generator
below answers each call with mixer.mix(frames) as raw float32 bytes. If the mixer raises, that
block is silent and the first error is printed, so the stream never stops without a word
(miniaudio would quietly drop a generator that raised).

BUFFER_MS is the block: how much sound each call asks for. The device keeps about four blocks
ready ahead of the card (tools/check_sound.py measures it), so a sound starts three to four
blocks after the game asks for it, before Windows adds its own delay: measured 65 to 85 ms at
20 ms blocks, 33 to 43 ms at 10 ms. Those blocks are also the slack. The callback needs
Python's GIL, which the game's thread holds much of the time, and a call that comes too late
leaves the card with nothing to play, which crackles. On this laptop, with the game running
flat out, every call came within 1.6 ms of its time at 10, 20 and 30 ms blocks. 20 ms is the
default, to leave room on a slower or busier machine; `python -m infall --sound-ms 10` answers
sooner, and a bigger block is safer if it ever crackles.

close() fades the mix out and lets the card play the silence before it stops the card, because
stopping in the middle of a sound clicks.

The device records when each call came (`gaps`), for check_sound.py.
"""
from __future__ import annotations

import time
from collections import deque

from .mixer import Mixer
from .synth import SAMPLE_RATE

PACKAGE = "miniaudio"
BUFFER_MS = 20
FADE_CALLS = 6          # after the fade starts: the faded block, the ~4 blocks ahead of it, one spare


class Device:
    def __init__(self, mixer: Mixer, buffer_ms: int = BUFFER_MS, backends: list[str] | None = None):
        """backends: miniaudio backend names to try, e.g. ["null"] for no sound card (tests, tools)."""
        import miniaudio

        self.mixer = mixer
        self.buffer_ms = buffer_ms
        self.errors = 0
        self.calls = 0
        self.frames = 0
        self.gaps: deque = deque(maxlen=100_000)     # seconds between one call and the next
        self._last = None
        options = dict(output_format=miniaudio.SampleFormat.FLOAT32, nchannels=2, sample_rate=SAMPLE_RATE,
                       buffersize_msec=buffer_ms, app_name="Infall")
        if backends:
            options["backends"] = [miniaudio.Backend[b.upper()] for b in backends]
        self._device = miniaudio.PlaybackDevice(**options)
        self.backend = self._device.backend          # e.g. "WASAPI", "PulseAudio", "Null"
        self._stream = self._blocks()
        next(self._stream)                       # run it to its first yield, as miniaudio expects
        self._device.start(self._stream)

    def _blocks(self):
        frames = yield b""
        while True:
            now = time.perf_counter()
            if self._last is not None:
                self.gaps.append(now - self._last)
            self._last = now
            self.calls += 1
            self.frames += frames
            try:
                block = self.mixer.mix(frames).tobytes()
            except Exception as e:               # never let the stream die quietly
                self.errors += 1
                if self.errors == 1:
                    print(f"sound: the mixer failed ({e!r}); those blocks play silence")
                block = bytes(4 * 2 * frames)    # float32, two channels
            frames = yield block

    def close(self) -> None:
        """Fade out, wait for the card to play the silence, then close. Safe to call twice."""
        if self._device is None:
            return
        self.mixer.set_master(0.0)
        until = self.calls + FADE_CALLS
        deadline = time.perf_counter() + 2 * FADE_CALLS * self.buffer_ms / 1000.0 + 0.1
        while self.calls < until and time.perf_counter() < deadline:
            time.sleep(self.buffer_ms / 4000.0)
        self._device.close()
        self._device = None


def open_device(mixer: Mixer, buffer_ms: int = BUFFER_MS, backends: list[str] | None = None) -> Device | None:
    try:
        device = Device(mixer, buffer_ms, backends)
    except Exception as e:
        print(f"sound: couldn't open the sound card ({e!r}); the game is silent")
        return None
    print(f"sound: {device.backend}, {SAMPLE_RATE} Hz, {buffer_ms} ms blocks")
    return device
