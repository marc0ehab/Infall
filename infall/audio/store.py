"""The music kept on disk, and the process that builds it.

Building the music takes several seconds of numpy. Python runs one thread at a time, so a build
inside the game would stall its frames and the sound card's thread (a crackle). The game starts
another process instead, `python -m infall.audio.store`, at a lower priority, and carries on: the
music is silent until the build is done, then fades in. The build is kept in cache\\ (ignored by
git), so from then on it only has to be loaded, which takes a moment.

- One file per seed, cache\\music-<seed>.npz: every stem as int16 (a loop is 15 MB), and a key made
  from the music's VERSION, the seed and a hash of the code that makes it (music.py and synth.py,
  whose building blocks it uses). A file whose key doesn't match is built again, so a change to
  the music is never missed and an old build is never played.
- The file is written under a temporary name and renamed once it is whole, so a half-written file
  is never read, and a build that is stopped leaves the last good file alone.
- MusicLoader does it all for the game: it loads the file on a thread of its own, or starts the
  build and loads the file once the build is done, then hands the music to the mixer's deck.
"""
from __future__ import annotations

import argparse
import hashlib
import os
import pathlib
import subprocess
import sys
import threading
import time
import zipfile

import numpy as np

from . import music

ROOT = pathlib.Path(__file__).resolve().parents[2]
CACHE = ROOT / "cache"
SOURCES = ("music.py", "synth.py")      # the code that makes the music: a change to either builds it again
FULL = 32767.0                          # int16 full scale: the deck reads a stored sample as x / FULL


def key(seed: int) -> str:
    """What a stored build must have been made from: the music's version, the seed and its code."""
    code = hashlib.sha256()
    for name in SOURCES:
        code.update(pathlib.Path(__file__).with_name(name).read_bytes())
    return f"version {music.VERSION}, seed {seed}, code {code.hexdigest()[:16]}"


def path(seed: int, folder: pathlib.Path = CACHE) -> pathlib.Path:
    return pathlib.Path(folder) / f"music-{seed}.npz"


def to_int16(x: np.ndarray) -> np.ndarray:
    return np.clip(np.round(x * FULL), -FULL, FULL).astype(np.int16)


def save(stems: dict[str, np.ndarray], seed: int, folder: pathlib.Path = CACHE) -> pathlib.Path:
    """Write a build (stem -> float32 (frames, 2)) as int16, whole or not at all."""
    target = path(seed, folder)
    target.parent.mkdir(parents=True, exist_ok=True)
    part = target.with_name(target.name + ".part")
    with open(part, "wb") as f:
        np.savez(f, key=np.array(key(seed)), **{name: to_int16(x) for name, x in stems.items()})
    os.replace(part, target)
    return target


def stored(seed: int, folder: pathlib.Path = CACHE) -> bool:
    """Whether a build made by today's code for this seed is on disk (reads only its key)."""
    try:
        with np.load(path(seed, folder), allow_pickle=False) as f:
            return str(f["key"]) == key(seed)
    except (OSError, KeyError, ValueError, EOFError, zipfile.BadZipFile):
        return False


def load(seed: int, folder: pathlib.Path = CACHE) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]] | None:
    """The stored build as the deck takes it, (loops, shots), int16. None if there is no file, if
    it was made by other code or for another seed, or if it isn't whole."""
    try:
        with np.load(path(seed, folder), allow_pickle=False) as f:
            if str(f["key"]) != key(seed):
                return None
            stems = {name: f[name] for name in music.STEMS}
    except (OSError, KeyError, ValueError, EOFError, zipfile.BadZipFile):
        return None
    if any(x.dtype != np.int16 or x.ndim != 2 or x.shape[1] != 2 for x in stems.values()):
        return None
    loops = {name: stems[name] for name in music.LOOPS}
    if len({x.shape[0] for x in loops.values()}) != 1:
        return None
    return loops, {name: x for name, x in stems.items() if name not in music.LOOPS}


class MusicLoader:
    """Gets the music to a deck without holding up the game.

    start() looks for a stored build. If there is one, a thread loads it; if not, a build starts
    in its own process. poll(), called every frame, starts the load once the build is done, and
    returns the state: "building", "loading", "ready" or "failed". close() stops a build that is
    still going (the game is closing); the state is then "closed"."""

    def __init__(self, deck, seed: int = 0, folder: pathlib.Path = CACHE):
        self.deck, self.seed, self.folder = deck, seed, pathlib.Path(folder)
        self.state = "idle"
        self.process: subprocess.Popen | None = None
        self.thread: threading.Thread | None = None
        self.seconds: dict[str, float] = {}          # how long the build and the load took
        self._loaded = False
        self._since = 0.0

    def start(self) -> str:
        if stored(self.seed, self.folder):
            self._load()
        else:
            self._build()
        return self.state

    def poll(self) -> str:
        if self.state == "building" and self.process.poll() is not None:
            code = self.process.returncode
            self.process = None
            self.seconds["build"] = time.perf_counter() - self._since
            if code == 0:
                self._load()
            else:
                self.state = "failed"
                print(f"sound: the music couldn't be built (exit code {code}); "
                      "run python -m infall.audio.store to see why")
        elif self.state == "loading" and not self.thread.is_alive():
            self.state = "ready" if self._loaded else "failed"
        return self.state

    def wait(self, timeout: float = 120.0) -> str:
        """Poll until the music is ready or has failed (for the tools and tests, not the game)."""
        end = time.perf_counter() + timeout
        while self.poll() in ("building", "loading") and time.perf_counter() < end:
            time.sleep(0.02)
        return self.state

    def close(self) -> None:
        if self.process is not None:
            if self.process.poll() is None:
                self.process.kill()
            self.process.wait()
            self.process = None
            self.state = "closed"

    def _build(self) -> None:
        threads = {name: "1" for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")}
        flags = subprocess.BELOW_NORMAL_PRIORITY_CLASS | subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0
        self._since = time.perf_counter()
        self.process = subprocess.Popen(
            [sys.executable, "-m", "infall.audio.store", "--seed", str(self.seed), "--folder", str(self.folder)],
            cwd=ROOT, env={**os.environ, **threads}, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL, creationflags=flags)
        self.state = "building"

    def _load(self) -> None:
        def work() -> None:
            since = time.perf_counter()
            stems = load(self.seed, self.folder)
            if stems is not None:
                self.deck.load(*stems)
                self._loaded = True
            self.seconds["load"] = time.perf_counter() - since

        self.thread = threading.Thread(target=work, name="music load", daemon=True)
        self.state = "loading"
        self.thread.start()


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m infall.audio.store",
                                 description="Build the music and keep it on disk for the game.")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--folder", type=pathlib.Path, default=CACHE)
    args = ap.parse_args(argv)
    if hasattr(os, "nice"):
        os.nice(10)             # on Windows the game starts this process at a lower priority itself
    since = time.perf_counter()
    target = save(music.build(args.seed), args.seed, args.folder)
    print(f"music version {music.VERSION}, seed {args.seed}: built in {time.perf_counter() - since:.1f} s, "
          f"kept in {target}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
