"""The hole's gravity: the Paczyński–Wiita potential, and moving bodies under it.

    Phi(r) = -GM / (r - r_s)

Far from the hole this is Newton's -GM/r. Close in it copies the radii that make a black hole
what it is (Paczyński & Wiita 1980), exactly as in general relativity:

- No circular orbit is stable inside r = 3 r_s, the innermost stable circular orbit. The
  drawn accretion disk starts there too.
- A body falling in from far away (energy 0) is swallowed when its angular momentum L has
  L^2 < 8 GM r_s. With exactly that much it ends up circling at r = 2 r_s.

Circular speed is v = sqrt(GM r) / (r - r_s). The game sets GM = c^2 r_s / 2 with its own
"speed of light" c (Tuning.light_speed), so the hole pulls harder as it grows.

Bodies move by velocity Verlet with the game's fixed step. Close to the hole the pull changes
fast, so there they take several smaller steps; a body that comes inside the swallow radius
stops moving at once, so no body can be flung back out through the singularity at r = r_s.

Everything works on (N, 2) arrays of plane positions (x, z).

Sector 4 adds a second, smaller hole, the companion (companion.py), passed as a Second. Its pull has
the same form around its own centre, and its GM is a share of the main hole's, so a body that feels
less gravity (shots) feels less of both. Bodies near either hole take the smaller steps, and either
hole swallows. With no Second (None, everywhere else) every function here does exactly what it did
before there was one, number for number.
"""
from __future__ import annotations

from typing import NamedTuple

import numpy as np

ISCO = 3.0                 # innermost stable circular orbit, in r_s
MARGINALLY_BOUND = 2.0     # where a body falling from far with L^2 = 8 GM r_s ends up, in r_s


class Second(NamedTuple):
    """A second hole (the companion): where it is, its r_s, its GM as a share of the main hole's,
    and the radii inside which bodies take smaller steps (near) and are swallowed (swallow)."""
    x: float
    z: float
    rs: float
    share: float
    near: float
    swallow: float


def gm_of(rs: float, light_speed: float, scale: float = 1.0) -> float:
    return 0.5 * light_speed * light_speed * rs * scale


def radius(pos: np.ndarray) -> np.ndarray:
    return np.sqrt(np.einsum("ij,ij->i", pos, pos))


def acceleration(pos: np.ndarray, rs: float, gm, second: Second | None = None) -> np.ndarray:
    """Pull toward the hole at each position, shape (N, 2). gm: one value, or one per body.
    second: a second hole whose pull is added, or None."""
    r = np.maximum(radius(pos), 1e-9)
    gap = np.maximum(r - rs, 0.05 * rs)    # finite even at r_s (bodies are swallowed at 1.5 r_s)
    a = pos * (-gm / (gap * gap * r))[:, None]
    if second is None:
        return a
    d = pos - (second.x, second.z)
    rc = np.maximum(radius(d), 1e-9)
    gap_c = np.maximum(rc - second.rs, 0.05 * second.rs)
    return a + d * (-(gm * second.share) / (gap_c * gap_c * rc))[:, None]


def distance_to(pos: np.ndarray, second: Second) -> np.ndarray:
    """Each position's distance from the second hole's centre."""
    return radius(pos - (second.x, second.z))


def _tidal(d: np.ndarray, rs: float, gm) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The tidal tensor round one hole at offsets d from its centre, as its (xx, xz, zz) entries."""
    r = np.maximum(radius(d), 1e-9)
    gap = np.maximum(r - rs, 0.05 * rs)
    along = 2.0 * gm / (gap * gap * gap)        # the stretch along the line to the hole
    across = -gm / (r * gap * gap)              # the squeeze across it
    nx, nz = d[:, 0] / r, d[:, 1] / r
    k = along - across
    return across + k * nx * nx, k * nx * nz, across + k * nz * nz


def tide(pos: np.ndarray, rs: float, gm, second: Second | None = None) -> tuple[np.ndarray, np.ndarray]:
    """The tides at each position: how hard a body there is pulled apart, and along which line.

    The tidal tensor is minus the second derivative of the potential. Round a hole a distance r
    away it stretches a body along the line to the hole by 2 GM / (r - r_s)^3 and squeezes it
    across that line by GM / (r (r - r_s)^2): Newton's 2 GM / r^3 and GM / r^3 far out, stronger
    close in. With a second hole, the two tensors add. Returns (stretch, axis): the tensor's
    larger eigenvalue in 1/s^2 (the ends of a body of size R are pulled apart at about
    stretch x R), and its unit eigenvector, shape (N, 2), whose sign means nothing."""
    pos = np.asarray(pos, dtype=float)
    xx, xz, zz = _tidal(pos, rs, gm)
    if second is not None:
        cx, cxz, cz = _tidal(pos - (second.x, second.z), second.rs, np.asarray(gm) * second.share)
        xx, xz, zz = xx + cx, xz + cxz, zz + cz
    stretch = 0.5 * (xx + zz) + np.sqrt((0.5 * (xx - zz)) ** 2 + xz * xz)
    v1 = np.stack([xz, stretch - xx], axis=1)    # either row of (T - stretch I) turned a quarter
    v2 = np.stack([stretch - zz, xz], axis=1)    # gives the eigenvector; take the longer
    v = np.where((radius(v2) > radius(v1))[:, None], v2, v1)
    n = radius(v)
    axis = np.where((n > 0.0)[:, None], v / np.maximum(n, 1e-300)[:, None], (1.0, 0.0))
    return stretch, axis


def potential(r, rs: float, gm: float):
    return -gm / (np.asarray(r, dtype=float) - rs)


def circular_speed(r, rs: float, gm: float):
    r = np.asarray(r, dtype=float)
    return np.sqrt(gm * r) / (r - rs)


def escape_speed(r, rs: float, gm: float):
    return np.sqrt(2.0 * gm / (np.asarray(r, dtype=float) - rs))


def specific_energy(pos: np.ndarray, vel: np.ndarray, rs: float, gm: float) -> np.ndarray:
    return 0.5 * np.einsum("ij,ij->i", vel, vel) + potential(radius(pos), rs, gm)


def angular_momentum(pos: np.ndarray, vel: np.ndarray) -> np.ndarray:
    """L = x vz - z vx; positive for prograde motion, the way the disk turns."""
    return pos[:, 0] * vel[:, 1] - pos[:, 1] * vel[:, 0]


def prograde(pos: np.ndarray) -> np.ndarray:
    """Unit vectors along a prograde circular orbit (the disk's direction of turning)."""
    r = np.maximum(radius(pos), 1e-9)[:, None]
    return np.stack([-pos[:, 1], pos[:, 0]], axis=1) / r


def verlet(pos, vel, push, dt: float, rs: float, gm, second: Second | None = None):
    """One velocity-Verlet step under gravity plus a push (thrust, wall) held for the step."""
    vh = vel + 0.5 * dt * (acceleration(pos, rs, gm, second) + push)
    p1 = pos + dt * vh
    return p1, vh + 0.5 * dt * (acceleration(p1, rs, gm, second) + push)


def move(pos, vel, push, dt: float, rs: float, gm, near_radius: float, substeps: int,
         swallow_radius: float, second: Second | None = None):
    """Move bodies one step; returns (pos, vel, swallowed), the last a bool array.

    gm is one value or one per body (shots can feel less gravity than ships). Bodies
    starting inside near_radius take `substeps` smaller steps and stop as soon as they are
    inside swallow_radius. The others take one step: they can't reach the swallow radius
    within a step unless they move faster than (near_radius - swallow_radius) / dt.
    Moving everything in one call matters in Python: each numpy call has a fixed cost.

    second: a second hole (the companion), held where it is for the step, or None. Bodies near
    it take the smaller steps too, and it swallows inside its own swallow radius.
    """
    pos = np.array(pos, dtype=float)
    vel = np.array(vel, dtype=float)
    push = np.broadcast_to(np.asarray(push, dtype=float), pos.shape)
    gm = np.broadcast_to(np.asarray(gm, dtype=float), pos.shape[:1])
    near = radius(pos) < near_radius
    if second is not None:
        near |= distance_to(pos, second) < second.near
    far = ~near
    if far.any():
        pos[far], vel[far] = verlet(pos[far], vel[far], push[far], dt, rs, gm[far], second)
    if near.any():
        idx = np.flatnonzero(near)
        h = dt / substeps
        for _ in range(substeps):
            p, v = verlet(pos[idx], vel[idx], push[idx], h, rs, gm[idx], second)
            pos[idx], vel[idx] = p, v
            outside = radius(p) >= swallow_radius
            if second is not None:
                outside &= distance_to(p, second) >= second.swallow
            idx = idx[outside]
            if idx.size == 0:
                break
    swallowed = radius(pos) < swallow_radius
    if second is not None:
        swallowed |= distance_to(pos, second) < second.swallow
    return pos, vel, swallowed
