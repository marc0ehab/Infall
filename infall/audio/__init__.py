"""The game's sound, with no sound files: every cue is made from numbers at start-up.

- synth.py makes the cues and the beds (loops) with numpy; takes.py makes the crisper takes of
  the most heard cues, and the game plays take B (synth.TAKE).
- music.py makes the music; store.py keeps it on disk, and builds it in a process of its own.
- mixer.py mixes what is playing into stereo blocks: cues, beds and the music's deck.
- cues.py decides what plays when: from the world's events, and from the game's state for the
  beds and the music.
- device.py hands the mix to the sound card through the miniaudio package, if it is installed.

Importing this package imports none of them: Cues, Mixer, SAMPLE_RATE and bank load when first
used. That keeps a process that only builds the music free of the game's renderer and OpenGL,
which cues.py reaches through the screens.
"""
from __future__ import annotations

import importlib
import importlib.util

_LAZY = {"Cues": ".cues", "Mixer": ".mixer", "SAMPLE_RATE": ".synth", "bank": ".synth"}


def __getattr__(name: str):
    if name in _LAZY:
        return getattr(importlib.import_module(_LAZY[name], __name__), name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def open_sound(seed: int = 0, play: bool = True, buffer_ms: int | None = None, music: bool = False):
    """The game's sound (a Cues), or None if it can't play.

    play=False mixes with no sound card at all: the caller pulls the blocks itself (the smoke
    run, tests). Nothing here ever opens a sound card unless play is True.
    buffer_ms: the sound card's block size (device.BUFFER_MS if None).
    music: bring in the music (store.MusicLoader): loaded from cache\\ if it was built before,
    otherwise built by a process of its own while the game goes on."""
    from .cues import Cues
    from .device import BUFFER_MS, PACKAGE, open_device
    from .mixer import Mixer
    from .synth import bank

    if play and importlib.util.find_spec(PACKAGE) is None:
        print(f"sound: the {PACKAGE} package isn't installed, so the game is silent")
        return None
    cues = Cues(Mixer(bank(seed)), seed)
    if play:
        cues.device = open_device(cues.mixer, BUFFER_MS if buffer_ms is None else buffer_ms)
        if cues.device is None:
            return None
    if music:
        from .store import MusicLoader
        cues.music = MusicLoader(cues.mixer.deck, seed)
        cues.music.start()
    return cues


__all__ = ["Cues", "Mixer", "SAMPLE_RATE", "bank", "open_sound"]
