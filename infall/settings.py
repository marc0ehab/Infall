"""The player's settings, kept between games: the mode, the difficulty and the ship chosen on the
title, and the music and effects volumes. Only the real game (python -m infall, without --smoke) keeps
them, in settings.json in the project's top folder (PATH); the tools and tests never touch that
file. Delete it to start again from the defaults.

    choices = settings.of(hangar)        # what would be saved, as the file holds it
    settings.load(path, hangar)          # sets the hangar from the file; never raises
    settings.save(choices, path)         # False, with a line saying why, if it can't write

The file names the mode, the difficulty and the ship by their keys, which stay put however the
menus change, and each volume in percent:
    {"version": 1, "mode": "campaign", "difficulty": "pilot", "ship": "kestrel", "music": 70, "effects": 40}
The mode is "campaign" or "endless" (screens.MODES).

Loading never stops the game. No file gives the defaults. A file that can't be read gives the
defaults, with one line saying why. A wrong value (an unknown mode or ship, a volume that isn't
a number) gives that one setting's default, with a line, and keeps the rest. A setting the file
lacks keeps its default without a word, so a file written before the mode was kept loads as it
did, in the campaign. A volume past either
end stops at that end and goes to the nearest notch. A bad file stays as it is until the next
change replaces it. A save is written whole beside the file and then swapped in, so a crash
mid-write leaves the old file.

Not kept: M's mute (each game starts with sound), the menu's chosen row, the grey-box keys and
the best scores.
"""
from __future__ import annotations

import json
import math
import os
import pathlib

from . import screens
from .render import ships
from .sim import difficulty

ROOT = pathlib.Path(__file__).resolve().parents[1]
PATH = ROOT / "settings.json"
VERSION = 1                  # for a later change of format; reading doesn't need it yet. The mode's key (09-12-2026)
                             # didn't change it: a new key is no new format, and a file without it loads as before


def of(hangar: screens.Hangar) -> dict:
    """The hangar's choices, as the file holds them."""
    out = {"version": VERSION, "mode": hangar.chosen_mode.key, "difficulty": hangar.chosen_level.key,
           "ship": hangar.chosen_ship.key}
    for name, steps in zip(screens.VOLUMES, hangar.volumes):
        out[name] = round(100 * steps / screens.VOLUME_STEPS)
    return out


def load(path: pathlib.Path, hangar: screens.Hangar) -> None:
    """Set a fresh hangar's mode, difficulty, ship and volumes from the file at path. A setting the
    file lacks, or gets wrong, keeps the hangar's default. Never raises."""
    try:
        data = json.loads(pathlib.Path(path).read_text(encoding="utf-8-sig"))   # -sig: Notepad's BOM
    except FileNotFoundError:
        return
    except (OSError, ValueError, RecursionError) as e:    # a folder, no access, not UTF-8, not JSON
        print(f"settings: couldn't read {path} ({e}), so every setting starts at its default")
        return
    if not isinstance(data, dict):
        print(f"settings: {path} holds no settings, so every setting starts at its default")
        return
    mode = _key(data, "mode", [m.key for m in screens.MODES], path)
    if mode is not None:
        hangar.mode = [m.key for m in screens.MODES].index(mode)
    level = _key(data, "difficulty", [lv.key for lv in difficulty.LEVELS], path)
    if level is not None:
        hangar.level = [lv.key for lv in difficulty.LEVELS].index(level)
    ship = _key(data, "ship", [s.key for s in ships.STYLES], path)
    if ship is not None:
        hangar.ship = [s.key for s in ships.STYLES].index(ship)
    for i, name in enumerate(screens.VOLUMES):
        percent = _percent(data, name, path)
        if percent is not None:
            hangar.set_volume(i, round(percent * screens.VOLUME_STEPS / 100))


def save(choices: dict, path: pathlib.Path) -> bool:
    """Write choices (from of()) to path: whole, into a file beside it, which then takes its
    place. False, with a line saying why, if that fails; the game goes on either way."""
    path = pathlib.Path(path)
    spare = path.with_name(path.name + ".tmp")
    try:
        spare.write_text(json.dumps(choices, indent=2) + "\n", encoding="utf-8", newline="\n")
        os.replace(spare, path)          # fails too while another program holds the file (Windows)
        return True
    except OSError as e:
        print(f"settings: couldn't save {path} ({e})")
        try:
            spare.unlink(missing_ok=True)
        except OSError:
            pass
        return False


def _key(data: dict, name: str, keys: list[str], path) -> str | None:
    """data[name] if it is one of keys; None if it is missing or isn't (saying so)."""
    if name not in data:
        return None
    value = data[name]
    if isinstance(value, str) and value in keys:
        return value
    print(f"settings: {path}: {name} {value!r} isn't one of {', '.join(keys)}, so it starts at its default")
    return None


def _percent(data: dict, name: str, path) -> float | None:
    """data[name] as a percent from 0 to 100 (a number past either end stops there); None if it
    is missing or isn't a number (saying so)."""
    if name not in data:
        return None
    value = data[name]
    if isinstance(value, bool) or not isinstance(value, (int, float)) or \
            (isinstance(value, float) and not math.isfinite(value)):     # a whole number is always finite
        print(f"settings: {path}: {name} {value!r} isn't a number from 0 to 100, so it starts at its default")
        return None
    return min(max(value, 0), 100)
