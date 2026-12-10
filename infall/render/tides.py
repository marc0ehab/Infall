"""The tides' look: every body near a hole is drawn stretched along the tide's line and squeezed
across it, by how hard the tide pulls there. A look only: nothing here changes the game, and the
hit shapes stay circles (sim/collide.py).

gravity.tide gives the tide at a place, both holes added in sector 4: how hard a body there is
pulled apart (1/s^2) and along which line. strain() maps that to a share of the cap, 0 to 1:
nothing under TIDE_FROM, so far out a body is drawn exactly as it was, then up a curve that
flattens at the cap. The stretch goes in columns 12 to 14 of a sprite's row (scene.py), and
shaders/sprite.vert applies it. Every drawer of a body calls this module, so the look lives here:
- columns(): the three columns for bodies of one sprite each, or for sprites that share their
  body's centre (an enemy and its outline);
- stretch(): the same, written into rows from each row's own place (shots, slugs, rocks);
- stretch_body(): one body drawn from several sprites (the ship, the Orbiter, the Shade). Every
  part gets the body's stretch, and each part's place is stretched round the body's centre too,
  so the body stretches as one.

The Giant keeps its own drawing (render/bosses.py), and rings, the grid, strokes, text, the darts'
warning lines, particles, the beam, the lance's light and the effects carry no stretch.

Every number is a proposal the user judges in play (10-12-2026).
"""
from __future__ import annotations

import numpy as np

from ..sim import gravity

STRETCH = 0.5       # at the cap a body is drawn this much longer along the tide's line: 1.5 times...
SQUEEZE = 0.2       # ...and this much narrower across it: 0.8 times. The hit shapes stay circles, so the
                    # cap is what keeps a body from looking much bigger than what hits it
TIDE_FROM = 8.0     # 1/s^2: under this tide nothing shows at all. The title's ship (16 u from the first
                    # sector's hole) feels 2.4, and a body 6 r_s from sector 4's hole 10
TIDE_HALF = 60.0    # 1/s^2 past TIDE_FROM at which half the cap shows: about 3.6 r_s from sector 4's
                    # hole (9 u) and 5.9 r_s from sector 1's (5.9 u); nearly all of it at the disk's inner edge
FIRST = 12          # a sprite row's first stretch column (scene.py): the line's angle, then along, then across


def strain(tide) -> np.ndarray:
    """The share of the cap a tide (1/s^2) shows, 0 to 1: 0 up to TIDE_FROM, a half TIDE_HALF past
    it, and flattening toward 1."""
    x = np.maximum(np.asarray(tide, dtype=float) - TIDE_FROM, 0.0) / TIDE_HALF
    return x * x / (1.0 + x * x)


def columns(pos, rs: float, gm: float, second: gravity.Second | None = None) -> np.ndarray:
    """The stretch of a body at each place (x, z), shape (N, 3): the tide's line as an angle
    (radians), how much longer the body is drawn along it, and how much narrower across it. A
    place with no stretch has all three zero, the angle too."""
    pos = np.asarray(pos, dtype=float).reshape(-1, 2)
    out = np.zeros((len(pos), 3), dtype=np.float32)
    if not len(pos):
        return out
    tide, axis = gravity.tide(pos, rs, gm, second)
    k = strain(tide)
    out[:, 1] = STRETCH * k
    out[:, 2] = SQUEEZE * k
    shown = (out[:, 1] != 0.0) | (out[:, 2] != 0.0)
    out[shown, 0] = np.arctan2(axis[shown, 1], axis[shown, 0])
    return out


def stretch(rows: np.ndarray, rs: float, gm: float, second: gravity.Second | None = None) -> np.ndarray:
    """Give each row the stretch of the place it is at: bodies of one sprite each. Returns rows."""
    if len(rows):
        rows[:, FIRST:FIRST + 3] = columns(rows[:, 0:2], rs, gm, second)
    return rows


def stretch_body(rows: np.ndarray, centre, rs: float, gm: float, second: gravity.Second | None = None) -> np.ndarray:
    """One body drawn from several sprites, centred at centre (x, z): give every row the centre's
    stretch, and stretch each row's place round the centre the same way, as sprite.vert stretches
    a sprite's corners. Where there is no stretch the rows are left exactly as they were. Returns rows."""
    if not len(rows):
        return rows
    line, along, across = (float(v) for v in columns([centre], rs, gm, second)[0])
    if along == 0.0 and across == 0.0:
        return rows
    centre = np.asarray(centre, dtype=float)
    n = np.array([np.cos(line), np.sin(line)])
    t = np.array([-n[1], n[0]])
    off = rows[:, 0:2].astype(float) - centre
    rows[:, 0:2] = centre + off + along * (off @ n)[:, None] * n - across * (off @ t)[:, None] * t
    rows[:, FIRST:FIRST + 3] = (line, along, across)
    return rows


def of(world) -> tuple[float, float, gravity.Second | None]:
    """A world's holes as the functions above take them: (rs, gm, second)."""
    return world.rs, world.gm, world.second
