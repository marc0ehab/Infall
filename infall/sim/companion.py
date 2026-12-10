"""The companion, sector 4's hazard: a smaller second hole on a fixed circle around the first.

It is the plan's "approximate" companion (docs/plans/phase-3.md; the user picked it on 09-12-2026):
- It moves on a fixed prograde circle and isn't integrated. The main hole stays at the origin, as
  if much heavier.
- Bodies feel both holes' pulls added together, and either hole swallows them (gravity.move with a
  gravity.Second). The picture shows its lens. It has no disk of its own.

Its size and its circle follow the main hole's r_s: MASS and ORBIT times it, the spike's 0.4 and 18
(spikes/companion). On Pilot and the harder levels, sector 4 is fought at the hole's cap, r_s 2.5,
so its r_s is 1.0 u on a circle of 45 u, which it goes round at the main hole's circular speed
there: a lap in about 18 s. (On Cadet the hole is still growing, r_s 1.90-2.14, and the companion
grows with it.)

It comes in when its sector starts, on the far side of the hole from the ship, and eases to full
strength over FADE_IN seconds, so nothing is yanked by a hole that appears from nowhere. When the
sector is cleared it eases out over FADE_OUT. While its strength is 0 it pulls and swallows nothing,
and World moves bodies exactly as it did before there was a companion.

World keeps its state in World.companion. How World uses this module:
    companion.start(state, angle)          # its sector opens; angle: where on its circle it comes in
    companion.stop(state)                  # its sector is cleared
    companion.update(state, dt, rs, gm)    # each step: ease in or out, and go round
    companion.second(state, rs, tuning)    # the gravity.Second for this step, or None while it is away
    companion.place(state, rs)             # where it is, (x, z)
The screens and the effects ask companion.took(second, x, z) which hole a swallow at (x, z) was.

Every number here is a proposal the user judges in play.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from . import gravity

MASS = 0.4          # its r_s as a share of the main hole's (the spike's --mass)
ORBIT = 18.0        # the radius of its circle in the main hole's r_s (the spike's --orbit): 45 u at the cap
FADE_IN = 3.0       # s from its sector opening to full strength
FADE_OUT = 2.0      # s from its sector being cleared to gone


@dataclass
class Companion:
    """The companion's state. on: its sector is being fought. strength: how much of its mass is
    in, 0 to 1. angle: where it is on its circle (radians, from +x toward +z)."""
    on: bool = False
    strength: float = 0.0
    angle: float = 0.0

    def numbers(self) -> np.ndarray:
        """Everything that changes play, for World.digest."""
        return np.array([float(self.on), self.strength, self.angle])


def start(state: Companion, angle: float) -> None:
    """Its sector opens: it comes in at angle on its circle and starts to ease in."""
    state.on = True
    state.angle = float(angle)


def stop(state: Companion) -> None:
    """Its sector is cleared: it starts to ease out."""
    state.on = False


def active(state: Companion) -> bool:
    """Whether it pulls and swallows anything this step."""
    return state.strength > 0.0


def update(state: Companion, dt: float, rs: float, gm: float) -> None:
    """One step: ease toward full strength while its sector is on and toward none after, and go
    round the circle at the main hole's circular speed there."""
    if state.on:
        state.strength = min(1.0, state.strength + dt / FADE_IN)
    elif state.strength > 0.0:
        state.strength = max(0.0, state.strength - dt / FADE_OUT)
    if state.strength > 0.0 and gm > 0.0:
        r = ORBIT * rs
        state.angle = (state.angle + float(gravity.circular_speed(r, rs, gm)) / r * dt) % (2.0 * math.pi)


def place(state: Companion, rs: float) -> np.ndarray:
    """Where it is on its circle, (x, z)."""
    r = ORBIT * rs
    return np.array([r * math.cos(state.angle), r * math.sin(state.angle)])


def velocity(state: Companion, rs: float, gm: float) -> np.ndarray:
    """How fast it is going round its circle, (vx, vz): prograde, at the main hole's circular speed."""
    if gm <= 0.0:
        return np.zeros(2)
    speed = float(gravity.circular_speed(ORBIT * rs, rs, gm))
    return np.array([-math.sin(state.angle), math.cos(state.angle)]) * speed


def size(state: Companion, rs: float) -> float:
    """Its r_s now: MASS x the main hole's, times how far it has eased in."""
    return MASS * rs * state.strength


def took(second: gravity.Second | None, x: float, z: float) -> bool:
    """Whether a body that fell in at (x, z) went into the companion rather than the main hole: it
    is nearer to it. Each hole swallows only within a few of its own r_s, and they are ORBIT main
    r_s apart, so the nearer one is the one. second: World.second, None while it is away."""
    return second is not None and math.hypot(x - second.x, z - second.z) < math.hypot(x, z)


def second(state: Companion, rs: float, tuning) -> gravity.Second | None:
    """It as a second hole for gravity's functions, or None while its strength is 0. Its near and
    swallow radii are the same multiples of its own r_s as the main hole's are of the main r_s."""
    if state.strength <= 0.0:
        return None
    x, z = place(state, rs)
    rs_c = size(state, rs)
    return gravity.Second(x=float(x), z=float(z), rs=rs_c, share=MASS * state.strength,
                          near=tuning.near_factor * rs_c, swallow=tuning.swallow_factor * rs_c)
