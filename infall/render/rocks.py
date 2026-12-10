"""The debris belt's rocks on the play plane (sim/debris.py; World.rocks).

Each rock is one ROCK sprite. Column 10 carries a shape seed (the shader's vGlow.x) and is not a
halo: the fragment shader drops the halo for this shape. Rocks are dark and opaque, so they read
on the bright disk, with a lit rim the shader adds so they read on the sky too. The plates the
tides tear off the Giant (rocks no herd holds) keep its plates' gold. A hit turns one white-hot
for a moment. A new big rock fades in; any rock fades as it crumbles. scene.build draws
these beneath the shots.
"""
from __future__ import annotations

import numpy as np

from ..sim import debris
from ..sim.kinds import ROCK_BIG
from ..sim.pool import Pool
from . import scene, tides
from .bosses import PLATE_COLOUR

ROCK_COLOUR = (0.40, 0.27, 0.17)    # linear umber: dark on the disk, still a body on the sky
PLATE_ROCK = tuple(0.75 * c for c in PLATE_COLOUR)  # a plate the tides tore off the Giant (a rock no
                                    # herd holds, debris.FREE): its plates' gold, as dark as a rock
FLASH_COLOUR = (2.6, 1.75, 0.8)     # a hit: hot enough to read, still the rock's outline
SPIN = 0.45                         # rad/s at most; each slot turns at its own rate
CRUMBLE = 0.3                       # s over which a crumbling rock fades out
FADE_IN = 0.4                       # s over which a new big rock fades in (a fragment shows at once)


def rows(pool: Pool, alpha: float, time: float, hole=None) -> np.ndarray:
    """One sprite per live rock. Column 10 is that rock's shape seed. hole: the holes whose tides
    stretch the rocks (tides.of(world)); None, no stretch."""
    idx = pool.live()
    out = scene.rows(idx.size)
    if idx.size == 0:
        return out
    pos, angle = scene.blended(pool, idx, alpha)
    radius = pool.radius[idx]
    seed = pool.aux[idx, 1]
    unset = np.abs(seed) < 1e-6
    if unset.any():
        seed = seed.copy()
        seed[unset] = (idx[unset] * 1.6180339887) % (2.0 * np.pi) + 0.2
    spin = ((idx * 0.618034) % 1.0 * 2.0 - 1.0) * SPIN
    left = pool.life[idx] - pool.age[idx]                   # endless until the sector's end, or a fragment's life
    f = np.clip(np.where(np.isfinite(left), left / CRUMBLE, 1.0), 0.0, 1.0)
    big = pool.kind[idx] == ROCK_BIG
    f[big] = np.minimum(f[big], np.clip(pool.age[idx][big] / FADE_IN, 0.0, 1.0))
    elong = 0.16 * np.sin(seed)
    fat = 0.10 * np.sin(seed * 1.9 + 1.1)
    out[:, 0:2] = pos
    out[:, 2] = radius * (1.06 + elong)
    out[:, 3] = radius * (0.90 + fat)
    out[:, 4] = angle + spin * time
    out[:, 5] = scene.ROCK
    warm = (0.78 + 0.32 * np.sin(seed + 0.4))[:, None]
    colour = np.array(ROCK_COLOUR) * warm
    colour[:, 0] *= 0.88 + 0.28 * np.sin(seed * 0.7)
    torn = ~debris.herded(pool, idx)
    colour[torn] = np.array(PLATE_ROCK) * warm[torn]
    flash = pool.flash[idx] > 0.0
    colour[flash] = FLASH_COLOUR
    out[:, 6:9] = colour * f[:, None]
    out[:, 9] = f
    out[:, 10] = seed                    # shape seed. The shader does not treat this as a halo.
    out[:, 11] = 0.06                    # the quad reaches past the edge for its smoothing
    out[flash, 2:4] *= 1.05
    if hole is not None:
        tides.stretch(out, *hole)
    return out
