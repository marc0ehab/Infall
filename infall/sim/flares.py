"""The disk's flares as the simulation keeps them, and the heat, phase 4's second rule.

A flare lights at the disk's inner edge when the main hole takes something: an enemy it swallows
or tears apart (sim/tear.py), or the ship. What the companion swallows or tears lights none: it has
no disk. A flare has a strength, by what fell in, and a light that rises quickly and fades slowly
(life). The picture draws the same flares (render/moments.py), with the strengths and the curve
from here, so the look and the rule can't drift apart.

- A torn enemy's flare is the longest and brightest of its kind's: its stream feeds the disk over
  a second or so, where a swallowed body goes in at once. Its strength is its kind's times
  TORN_GAIN, and its light fades over TORN_FADE.
- World keeps the live flares in World.flares on the world's clock, as (born, strength, fade), and
  drops each once it has faded (lasts). Their light at a moment is the sum of each one's strength
  times its life then (light).
- The heat (behind Tuning.heat, which stays off until the user turns it on, and only in the
  campaign: heat_on): while that light is at least HEAT_FLOOR, each step it burns every enemy within
  HEAT_REACH r_s of the main hole, by HEAT_RATE hit points a second for each unit of light. The
  ship is spared, so feeding the hole always pays, and so are the bosses: the Orbiter's fight takes
  it down to the disk's inner edge, where every flare burns. What it kills is killed as a shot kills, and
  scores. World.digest covers the flares only while the rule is on.

Every number here is a proposal the user judges in play.
"""
from __future__ import annotations

import math

import numpy as np

from .kinds import BRUTE, DART, DRONE, ENEMY_KINDS, GIANT, GUNNER, ORBITER, SHADE
from .pool import Pool

RISE = 0.06                 # s for a flare to reach its brightest (the shader's flareGlow() uses the same)
FADE = 0.8                  # s for its light to fall to 1/e, for anything swallowed
LIFE = 4.0                  # s after which a swallow's flare is dropped; a longer flare is kept as many of its fades
STRENGTH = {DRONE: 1.0, DART: 0.8, GUNNER: 1.2, BRUTE: 1.8,    # by the kind of enemy that fell in
            ORBITER: 2.0, GIANT: 2.0, SHADE: 2.0}             # a boss: the biggest but the ship's own
SHIP_STRENGTH = 2.2         # the player's own ship
TORN_GAIN = 1.5             # a torn enemy's flare is this many times its kind's strength...
TORN_FADE = 1.6             # ...and takes this long (s) to fall to 1/e: twice a swallow's

HEAT_REACH = 8.0            # r_s from the main hole: the heat burns enemies nearer than this, so it grows with the hole
HEAT_RATE = 1.5             # hit points a second for each unit of the flares' light. One drone swallowed gives about
                            # 0.8 unit-seconds: 1.2 hit points, a dart's whole hull
HEAT_FLOOR = 0.1            # the flares' light under which the heat burns nothing: "while a flare is bright"
HEAT_FLASH = 0.08           # s an enemy shows the hit flash for while it burns (Pool.flash), as under the lance


def heat_on(tuning) -> bool:
    """Whether the heat acts in a run with this Tuning: its switch is on, and it is the campaign."""
    return bool(tuning.heat and tuning.campaign)


def life(age: float, fade: float = FADE) -> float:
    """How bright a flare is at an age (s), 0 to 1: a quick rise, then a slow fade over `fade`."""
    if age < 0.0:
        return 0.0
    x = min(age / RISE, 1.0)
    return x * x * (3.0 - 2.0 * x) * math.exp(-age / fade)


def lasts(fade: float = FADE) -> float:
    """Seconds after which a flare with this fade is dropped: LIFE for a swallow's, and as many
    fades for a longer one. Its light is under 1% of its strength by then."""
    return LIFE * fade / FADE


def of(kind: str, value: float = 0.0) -> tuple[float, float] | None:
    """The flare an event lights, as (strength, fade), or None for an event that lights none.
    kind: the event's (World.EVENT_KINDS); value: its value, the enemy's kind for a swallow or a
    tear (anything unknown counts as a drone)."""
    if kind == "player_swallowed":
        return SHIP_STRENGTH, FADE
    if kind in ("swallow", "torn"):
        try:
            strength = STRENGTH.get(int(value), 1.0)
        except (TypeError, ValueError):
            strength = 1.0
        return (strength * TORN_GAIN, TORN_FADE) if kind == "torn" else (strength, FADE)
    return None


def light(flares, now: float) -> float:
    """The flares' light at now: the sum of each one's strength times its life then. flares:
    (born, strength, fade) for each."""
    return sum(strength * life(now - born, fade) for born, strength, fade in flares)


def heated(pool: Pool, rs: float) -> np.ndarray:
    """The slots of the enemies the heat reaches: live, of the waves' kinds (no boss), and within
    HEAT_REACH r_s of the main hole's centre."""
    idx = pool.live()
    if idx.size == 0:
        return idx
    pos = pool.pos[idx]
    near = (pos[:, 0] * pos[:, 0] + pos[:, 1] * pos[:, 1]) < (HEAT_REACH * rs) ** 2
    return idx[near & np.isin(pool.kind[idx], ENEMY_KINDS)]
