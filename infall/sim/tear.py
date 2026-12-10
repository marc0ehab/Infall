"""The tides' tear, phase 4's first rule: an enemy that skims a hole is pulled apart.

Behind Tuning.tear, which stays off until the user turns it on, and only in the campaign (on()).

- Strain: each step, every live enemy of the waves' four kinds builds strain while the tide where
  it is (gravity.tide, both holes added) is past its kind's LIMIT, by how far past, as the Giant's
  plates do (bosses.TEAR_AT). Under the limit the strain eases off (EASE), so one close pass tears
  and many far ones don't.
- The tear: when the strain reaches the kind's HOLD the enemy is torn apart. World counts it as an
  enemy the hole swallowed, with a "torn" event in the swallow's place. A drone holds least and a
  brute most.
- Spared: the ship, which is only drawn stretched, and the bosses. The Giant's plates tear by
  their own rule, and the Orbiter and the Shade aren't torn.
- Which hole tore it: the one whose own tide is the larger there (by_companion). A swallow happens
  at a hole's edge, so the nearer hole took it (companion.took); a tear can happen wherever the
  tides are past the limit, so it has this rule of its own. World's flares, render/moments.py,
  render/fx.py and the screens all ask it for a "torn" event.

The strain is in Pool.strain (1/s), 0 at spawn. World.digest covers it only while the rule is on.

Every number here is a proposal the user judges in play. tools/check_tides.py prints where each
kind tears round each size of hole, and how long it takes there.
"""
from __future__ import annotations

import math

import numpy as np

from . import gravity
from .kinds import ALL_ENEMY_KINDS, BRUTE, DART, DRONE, ENEMY_KINDS, GUNNER
from .pool import Pool

# 1/s^2: the tide past which a kind builds strain. Round one hole the tide is 2 GM / (r - r_s)^3,
# so a limit is a distance from the hole: tear.reach(). The light kinds give way farthest out.
LIMIT = {DRONE: 50.0, DART: 60.0, GUNNER: 90.0, BRUTE: 150.0}
# 1/s: the strain (the tide above the limit, summed over time) at which a kind is torn apart
HOLD = {DRONE: 8.0, DART: 10.0, GUNNER: 20.0, BRUTE: 40.0}
EASE = 1.5                  # 1/s: under its limit, an enemy's strain falls away at this rate (to 1/e in 0.67 s)


def on(tuning) -> bool:
    """Whether the tear acts in a run with this Tuning: its switch is on, and it is the campaign."""
    return bool(tuning.tear and tuning.campaign)


def _per_kind(table: dict[int, float]) -> np.ndarray:
    """A table by enemy kind as an array, read now so live changes count; a boss's entry is infinite."""
    out = np.full(max(ALL_ENEMY_KINDS) + 1, np.inf)
    for kind in ENEMY_KINDS:
        out[kind] = table[kind]
    return out


def build(pool: Pool, rs: float, gm: float, second: gravity.Second | None, dt: float) -> np.ndarray:
    """One step of strain for every live enemy of the waves' kinds (Pool.strain), from the tides
    where each is. Returns the slots whose strain has reached their kind's hold: World tears them.
    Nothing but Pool.strain changes here."""
    idx = pool.live()
    if idx.size:
        idx = idx[np.isin(pool.kind[idx], ENEMY_KINDS)]
    if idx.size == 0:
        return idx
    kind = pool.kind[idx]
    stretch, _ = gravity.tide(pool.pos[idx], rs, gm, second)
    over = stretch - _per_kind(LIMIT)[kind]
    strain = np.where(over > 0.0, pool.strain[idx] + np.maximum(over, 0.0) * dt,
                      pool.strain[idx] * math.exp(-EASE * dt))
    pool.strain[idx] = strain
    return idx[strain >= _per_kind(HOLD)[kind]]


def own_tide(dist: float, rs: float, gm: float) -> float:
    """One hole's own tide (1/s^2) a distance dist from its centre: 2 GM / (r - r_s)^3, as
    gravity.tide gives it round one hole."""
    gap = max(dist - rs, 0.05 * rs)
    return 2.0 * gm / (gap * gap * gap)


def by_companion(second: gravity.Second | None, x: float, z: float, rs: float, gm: float) -> bool:
    """Whether a body torn at (x, z) was torn by the companion and not the main hole: the
    companion's own tide is the larger there. second: World.second, None while it is away; rs and
    gm: the main hole's."""
    if second is None:
        return False
    mine = own_tide(math.hypot(x - second.x, z - second.z), second.rs, gm * second.share)
    return mine > own_tide(math.hypot(x, z), rs, gm)


def reach(kind: int, rs: float, gm: float) -> float:
    """How far from a hole's centre (u) its own tide is at this kind's limit: inside it the kind
    builds strain. rs and gm: that hole's own (the companion's GM is its share of the main hole's)."""
    return rs + (2.0 * gm / LIMIT[kind]) ** (1.0 / 3.0)


def time_to_tear(kind: int, dist: float, rs: float, gm: float) -> float:
    """Seconds an enemy of this kind lasts at a steady distance from one hole (a circular orbit)
    before it is torn, starting unstrained; infinite at or outside its reach."""
    over = own_tide(dist, rs, gm) - LIMIT[kind]
    return HOLD[kind] / over if over > 0.0 else math.inf
