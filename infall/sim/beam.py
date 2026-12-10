"""The pulsar's beam, sector 3's hazard: a band of light from beyond the wall that sweeps part of
the plane every few seconds, after a warning, burning the ship and the enemies it crosses.

The hole bends the beam the way it bends any other light. The paths are traced with the same
acceleration, step size and bound sphere as infall.render.lens (copied below: the simulation
must not import the renderer). In r_s units the paths do not depend on how big the hole is, so
they are traced once, when this module loads, and scaled by the hole's current r_s.

A ray is a particle under a = -1.5 h^2 x / |x|^5, stepped with velocity Verlet, started parallel
on the bound sphere. Rays that pass within about 2.598 r_s of the hole fall in. This band is
narrow (6 u: under 3 r_s through the sector on Pilot and the harder levels, 3.3-3.75 r_s on
Cadet, against the 5.2 r_s of aim the hole swallows), so the light that bends in
behind the hole comes from one side at a time and is spread thin. Strength at a point is the
density of that light against the unbent beam, |db / dv|: how much of the band's impact-parameter
width lands on a unit of the across-beam coordinate. It is 1 in the unbent band and 0 where none
of the band's light arrives. The beam burns where that density is at least THRESHOLD.

Light that has wrapped more than half a turn around the hole (the photon-ring windings) is
dropped. It is a thin smear; the field and the drawn rays both stop when the heading has turned
by half a turn.

So the hole casts a shadow in the band. Its safe core, where no sweep from either side reaches
THRESHOLD, reaches about 1.1 r_s either side of the axis 1 r_s behind the hole, 1.5 r_s at 2,
1.7 at 3, 1.85 at 4, 1.9-2.0 from 8 to 20 and 1.85-1.9 at 25-30. It is the same at r_s 2.2
and 2.5. From about 12 r_s back, the light 1.5-2 r_s off the axis is within 0.02 of
THRESHOLD, so the core's edge there is delicate; the axis itself stays at 0.40-0.44. A binned
estimate of 08-12-2026 put that far edge at 1.5-1.7 r_s, but it was biased inward. A fine-grid
check on 09-12-2026 agrees with this table.

Every number here is a proposal the user judges in play.

World keeps one Beam (World.beam) and uses this module so:
    beam.start(state, rng)                       # the pulsar's sector opens (World._run_director)
    beam.stop(state)                             # it is cleared
    beam.update(state, dt, rng, arena)           # each step: the cycle; returns events to raise
    beam.strength(state, pos, rs, radius)        # the beam's strength at circles it touches, else 0
    beam.direction(state)                        # the way its light travels (a unit vector)
The renderer also reads beam.rays and beam.path, and beam.safe_lane: the ground behind the hole
where a whole ship, not just a point, is never burned. Anything that changes play draws from
the world's play generator (rng), so runs repeat.
"""
from __future__ import annotations

import math
import time

import numpy as np

from .kinds import BEAM_SWEEPS, BEAM_WARNS

OFF, WAIT, WARN, SWEEP = 0, 1, 2, 3     # Beam.phase

FIRST_WAIT = 4.0            # s from the sector opening to the first warning
GAP = (7.0, 10.0)           # s from the end of a sweep to the next warning
WARN_TIME = 2.0             # s of warning before a sweep
SWEEP_TIME = 3.0            # s a sweep takes
WIDTH = 6.0                 # u across the band
PAST_HOLE = (10.0, 25.0)    # u: a sweep comes in from beyond the wall on one side and stops this far past the hole
THRESHOLD = 0.5             # the beam hurts where it is at least this strong (1: the unbent beam)
# Light passing closer than this to the hole falls in (3√3/2, the photon sphere's capture
# impact parameter). The traced table measures the same edge; the shadow the band actually
# casts is the softer contour where the bent light drops below THRESHOLD, not this cylinder.
B_CRIT = 1.5 * math.sqrt(3.0)
SHIP_DAMAGE = 1             # hull a sweep takes from the ship it burns
ENEMY_DAMAGE = 1.0          # hit points a sweep takes from each enemy it burns
SHOVE = 12.0                # u/s an enemy it burns is pushed along the beam (the ship gets World's hit push)
RAY_POINTS = 36             # points along each ray the renderer draws
LANE_STEP = 0.4             # r_s between the points of safe_lane's edge

# The black-hole shader's ray step (render/lens.py). Copied so the simulation does not import it.
BOUND_RADIUS = 200.0
STEP_SCALE = 0.02
MIN_STEP = 0.01
MAX_STEP_FRAC = 0.15
MAX_STEPS = 300

# The traced table, in r_s units. The arena is about 30 r_s at the start of the sector.
_B0 = -40.0
_B1 = 40.0
_DB = 0.05
_U0 = -40.0
_U1 = 42.0
_DU = 0.1
_HALF_TURN = math.pi       # drop the rest of a ray once its heading has turned this far
_SPAN_MAX = 6.0            # a wider jump between neighbours is a broken branch, not a bundle

TABLE_BUILD_S = 0.0        # seconds the table took to trace and its hot edge to find, set at import


class Beam:
    """The beam's state. burned marks the enemy slots this sweep has already burned."""

    def __init__(self, capacity: int):
        self.phase = OFF
        self.timer = 0.0
        self.angle = 0.0            # the way its light travels (radians; 0 = +x, pi/2 = +z)
        self.offset = 0.0           # u: the band's middle now, across the beam from the hole
        self.start = 0.0            # u: the offset a sweep starts from (beyond the wall)...
        self.end = 0.0              # ...and the one it stops at (past the hole)
        self.burned = np.zeros(capacity, dtype=bool)

    def numbers(self) -> np.ndarray:
        """Its state as numbers, for World.digest."""
        return np.array([self.phase, self.timer, self.angle, self.offset, self.start, self.end])


def start(state: Beam, rng: np.random.Generator) -> None:
    """The pulsar's sector opens: the first warning comes FIRST_WAIT seconds later."""
    state.phase, state.timer = WAIT, FIRST_WAIT
    state.burned[:] = False


def stop(state: Beam) -> None:
    """The sector is cleared: the beam goes out, mid-sweep or not."""
    state.phase, state.timer = OFF, 0.0


def direction(state: Beam) -> np.ndarray:
    return np.array([math.cos(state.angle), math.sin(state.angle)])


def across(state: Beam) -> np.ndarray:
    """The unit vector across the beam that offsets are measured along."""
    return np.array([-math.sin(state.angle), math.cos(state.angle)])


def update(state: Beam, dt: float, rng: np.random.Generator, arena: float) -> list[tuple[str, float, float, float]]:
    """One step of the cycle: wait, warn, sweep, wait again. Returns the events to raise, as
    (EVENT_KINDS entry, x, z, value), at the edge of the arena where the beam comes in."""
    if state.phase == OFF:
        return []
    state.timer -= dt
    if state.phase == SWEEP:
        f = min(1.0, 1.0 - state.timer / SWEEP_TIME)
        state.offset = state.start + (state.end - state.start) * f
    if state.timer > 0.0:
        return []
    if state.phase == WAIT:
        state.angle = float(rng.uniform(0.0, 2.0 * math.pi))
        side = 1.0 if rng.random() < 0.5 else -1.0
        state.start = side * (arena + WIDTH)
        state.end = -side * float(rng.uniform(*PAST_HOLE))
        state.offset = state.start
        state.phase, state.timer = WARN, WARN_TIME
        return [("beam", *_coming_in(state, state.start, arena), float(BEAM_WARNS))]
    if state.phase == WARN:
        state.phase, state.timer = SWEEP, SWEEP_TIME
        state.burned[:] = False
        return [("beam", *_coming_in(state, state.start, arena), float(BEAM_SWEEPS))]
    state.offset = state.end
    state.phase, state.timer = WAIT, float(rng.uniform(*GAP))
    return []


def step_size(r: float) -> float:
    """The shader's step: STEP_SCALE * r^2, but at least MIN_STEP and at most 15% of r."""
    return min(max(STEP_SCALE * r * r, MIN_STEP), MAX_STEP_FRAC * r)


def accel(pos: np.ndarray, h2: float) -> np.ndarray:
    """a = -1.5 h^2 x / |x|^5, the pull under which a particle follows a light ray (lens.py)."""
    r2 = float(pos @ pos)
    return -1.5 * h2 * pos / (r2 * r2 * math.sqrt(r2))


def trace_ray(pos, vel, max_steps: int = MAX_STEPS):
    """Follow one ray from inside BOUND_RADIUS, exactly as render.lens.trace_ray does.

    Returns (status, pos, vel, steps). status is "captured", "escaped" or "unfinished".
    pos and vel are 3D when the start was 3D, which is how lens.trace_ray is called.
    """
    pos = np.asarray(pos, dtype=float).copy()
    vel = np.asarray(vel, dtype=float).copy()
    h = np.cross(pos, vel)
    h2 = float(h @ h)
    acc = accel(pos, h2)
    for i in range(max_steps):
        r = math.sqrt(float(pos @ pos))
        if r < 1.0:
            return "captured", pos, vel, i
        if r > BOUND_RADIUS and float(pos @ vel) > 0.0:
            return "escaped", pos, vel, i
        dt = step_size(r)
        nxt = pos + vel * dt + 0.5 * acc * dt * dt
        nacc = accel(nxt, h2)
        vel = vel + 0.5 * (acc + nacc) * dt
        pos, acc = nxt, nacc
    return "unfinished", pos, vel, max_steps


def strength(state: Beam, pos, rs: float, radius=0.0) -> np.ndarray:
    """For each circle (pos, radius): the strongest the band's light is anywhere on it during a
    sweep, else 0. A circle is in the light when any part of it is. This is a lookup in the
    traced table, never a fresh tracing."""
    pos = np.asarray(pos, dtype=float).reshape(-1, 2)
    out = np.zeros(len(pos))
    if state.phase != SWEEP or len(pos) == 0 or rs <= 0.0:
        return out
    d, n = direction(state), across(state)
    u = (pos @ d) / rs
    v = (pos @ n) / rs
    b_lo = (state.offset - 0.5 * WIDTH) / rs
    b_hi = (state.offset + 0.5 * WIDTH) / rs
    # A point (the renderer asks this, hundreds of times a frame) is one lookup. A circle also
    # samples eight points on its rim, so a ship that only clips the band still counts.
    rad_in = np.asarray(radius, dtype=float)
    if rad_in.ndim == 0 and float(rad_in) == 0.0:
        return _lookup(u, v, b_lo, b_hi)
    rad = np.broadcast_to(rad_in, (len(pos),)) / rs
    ang = _RIM_ANG
    rim_u = u[:, None] + rad[:, None] * np.cos(ang)
    rim_v = v[:, None] + rad[:, None] * np.sin(ang)
    us = np.concatenate([u[None, :], rim_u.T], axis=0)
    vs = np.concatenate([v[None, :], rim_v.T], axis=0)
    got = _lookup(us.ravel(), vs.ravel(), b_lo, b_hi).reshape(9, len(pos))
    return got.max(axis=0)


def direction_of(state: Beam) -> np.ndarray:
    return direction(state)


def chord(state: Beam, offset: float, reach: float) -> np.ndarray | None:
    """The straight line along the beam at this offset, from where it enters a circle of radius
    reach around the hole to where it leaves, as two points; None if it misses the circle.

    Events are raised on this line, at the arena wall. The light itself is path(), which bends.
    """
    if abs(offset) >= reach:
        return None
    u = math.sqrt(reach * reach - offset * offset)
    d, n = direction(state), across(state)
    return np.array([n * offset - d * u, n * offset + d * u])


def path(state: Beam, offset: float, rs: float, reach: float) -> np.ndarray | None:
    """Where the light at this offset goes inside a circle of radius reach around the hole: a
    polyline of up to RAY_POINTS points, bent as lens.py bends it, ending where it falls in or
    where it leaves the circle. None if it misses the circle."""
    if rs <= 0.0 or abs(offset) >= reach:
        return None
    return _world_ray(offset / rs, state.angle, rs, reach)


def paths(state: Beam, offsets, rs: float, reach: float) -> tuple[np.ndarray, np.ndarray]:
    """path() for many offsets at once, traced together: the warning draws a line at each.

    Returns (points, count). Row i of points holds path(state, offsets[i], rs, reach), the same
    numbers, in its first count[i] places, then that line's last point again to the row's end,
    so its later steps have no length. count[i] is 0, and the row zeros, where path() gives None.
    A row is RAY_POINTS + 2 long: the stored points inside the circle, and the points where the
    ray comes into it and goes out. This is _batch_rays and _clip_ray's arithmetic, done for
    every ray at once."""
    offsets = np.asarray(offsets, dtype=float).reshape(-1)
    m = len(offsets)
    if rs <= 0.0 or m == 0:
        return np.zeros((m, RAY_POINTS + 2, 2)), np.zeros(m, dtype=np.intp)
    # The stored rays nearest these impact parameters, scaled and turned (_batch_rays; minimum
    # and maximum clip whole numbers as np.clip does, for less).
    ks = np.minimum(np.maximum(np.rint((offsets / rs - _B0) / _DB).astype(np.int32), 0), len(_B) - 1)
    pts = _PATH_A[ks]
    c, s = math.cos(state.angle), math.sin(state.angle)
    uu = pts[:, :, 0] * np.float32(rs)
    vv = pts[:, :, 1] * np.float32(rs)
    world = np.empty((m, RAY_POINTS + 2, 2), dtype=np.float64)      # the stored points, then the two cuts
    world[:, :RAY_POINTS, 0] = uu * c - vv * s
    world[:, :RAY_POINTS, 1] = uu * s + vv * c
    radius = np.hypot(world[:, :RAY_POINTS, 0], world[:, :RAY_POINTS, 1])
    # Each from its first point inside the circle to its last, cut where it crosses (_clip_ray):
    # coming in between points a - 1 and a, going out between b and b + 1.
    inside = radius <= reach
    hit = ((np.abs(offsets) < reach) & inside.any(axis=1)
           & ~(np.abs(pts[:, 0, 0]) + np.abs(pts[:, 0, 1]) < 1e-3))
    a = inside.argmax(axis=1)
    b = RAY_POINTS - 1 - inside[:, ::-1].argmax(axis=1)
    rows = np.arange(m)[:, None]
    near = np.array((np.maximum(a - 1, 0), b)).T
    far = np.array((a, np.minimum(b + 1, RAY_POINTS - 1))).T
    r0, r1 = radius[rows, near], radius[rows, far]
    t = (reach - r0) / (r1 - r0 + 1e-12)
    t = np.where(t < 0.0, 0.0, np.where(t > 1.0, 1.0, t))             # _clamp01
    w0 = world[rows, near]
    world[:, RAY_POINTS:] = w0 + (world[rows, far] - w0) * t[:, :, None]
    ends = (b < RAY_POINTS - 1) & (r1[:, 1] > reach)
    # Each row: where it comes in (its first point, when that is inside), its stored points
    # inside, where it goes out if it does, and its last point again to the row's end.
    inner = b - a + 1
    col = np.arange(RAY_POINTS + 2)
    take = np.where(col > inner[:, None], np.where(ends, RAY_POINTS + 1, b)[:, None], a[:, None] + col - 1)
    take[:, 0] = np.where(a > 0, RAY_POINTS, 0)
    out = world[rows, take]
    if not hit.all():
        out[~hit] = 0.0
    return out, np.where(hit, 1 + inner + ends, 0)


def rays(state: Beam, rs: float, arena: float, count: int = 7, resample: bool = True) -> list[np.ndarray]:
    """The band's rays now, across its width: each a polyline in world units from beyond the wall,
    bent as lens.py bends it, ending where it falls in if it does. Resampled, each is RAY_POINTS
    long; the renderer skips that second resample and draws the clipped points as they are."""
    if state.phase != SWEEP or rs <= 0.0 or count < 1:
        return []
    impacts = (state.offset + np.linspace(-0.5, 0.5, count) * WIDTH) / rs
    return _batch_rays(impacts, state.angle, rs, arena + 2.0 * WIDTH, resample)


def shadow_curves(state: Beam, rs: float, reach: float) -> list[np.ndarray]:
    """The two edges of the safe core behind the hole, in world units: where a narrow band's
    light, however the band is placed, stays under THRESHOLD. Empty if this hole casts none
    inside the reach circle."""
    if rs <= 0.0:
        return []
    u_all = _U
    v_edge = _SHADOW_V
    keep = np.isfinite(v_edge) & (v_edge > 0.15) & (u_all > 1.2) & (u_all * rs < reach)
    if not np.any(keep):
        return []
    # A handful of points is enough: the edge moves slowly with u.
    idx = np.flatnonzero(keep)[::4]
    if idx[-1] != np.flatnonzero(keep)[-1]:
        idx = np.append(idx, np.flatnonzero(keep)[-1])
    u = u_all[idx]
    v = v_edge[idx]
    c, s = math.cos(state.angle), math.sin(state.angle)
    curves = []
    for sign in (1.0, -1.0):
        uu, vv = u * rs, sign * v * rs
        x = uu * c + vv * (-s)
        z = uu * s + vv * c
        curves.append(np.stack([x, z], axis=1).astype(np.float64))
    return curves


def safe_lane(rs: float, radius: float, start: float, reach: float) -> tuple[np.ndarray, np.ndarray]:
    """The lane on the axis behind the hole where a circle of this radius is never burned, from
    start to reach (u behind the hole, along the beam). Returns (along, half): points along the
    axis, at most LANE_STEP r_s apart, and the lane's half width at each, all in world units.

    A circle whose centre is inside it (between start and reach, and nearer the axis than half,
    read as straight lines between the points) stays under THRESHOLD wherever the band is, in a
    sweep from either side. It is worked out from the samples strength() takes of a circle (its
    centre and eight points on its rim) and from _HOT_V, the nearest light at each station that
    a band reaches THRESHOLD with. strength() reads the table at the nearest station, so each
    point takes the least room of every station a sample can land on between its neighbours:
    no line between two points passes over a dip at a station between them.

    half is 0 where a circle has no such room. Both are empty where this promises nothing: a
    band at least 2 B_CRIT r_s wide (a hole smaller than about 1.16 r_s, at WIDTH 6) can carry
    the light bending in round both sides of the hole at once, and _HOT_V does not add the two.
    """
    none = (np.zeros(0), np.zeros(0))
    if rs <= 0.0 or reach <= start or WIDTH / rs >= 2.0 * B_CRIT:
        return none
    count = max(1, math.ceil((reach - start) / (LANE_STEP * rs) - 1e-9))
    u = np.linspace(start, reach, count + 1) / rs
    rad = radius / rs
    du = np.concatenate(([0.0], rad * np.cos(_RIM_ANG)))[:, None]
    dv = np.concatenate(([0.0], rad * np.abs(np.sin(_RIM_ANG))))[:, None]
    # The stations each sample can land on while the centre is between one point and the next.
    slack = 1e-6
    lo = np.clip(np.rint((u[None, :-1] + du - slack - _U0) / _DU), 0, _NU - 1).astype(np.int32)
    hi = np.clip(np.rint((u[None, 1:] + du + slack - _U0) / _DU), 0, _NU - 1).astype(np.int32)
    k = np.arange(int((hi - lo).max()) + 1)
    stations = np.minimum(lo[:, :, None] + k, hi[:, :, None])
    room = (_HOT_V[stations].min(axis=2) - dv).min(axis=0)           # between each point and the next
    half = np.minimum(np.concatenate((room[:1], room)), np.concatenate((room, room[-1:])))
    return u * rs, np.clip(half, 0.0, _HOT_FAR) * rs


def peak_strength(u, v, band_width: float) -> np.ndarray:
    """The most light a band of this width (in r_s) ever puts at these points as it sweeps,
    in r_s units. The game's band is WIDTH / r_s wide. Both arguments broadcast."""
    u = np.asarray(u, dtype=float).reshape(-1)
    v = np.asarray(v, dtype=float).reshape(-1)
    # Every bundle that covers the point, then the richest window of `band_width`.
    iu = np.clip(np.rint((u - _U0) / _DU).astype(np.int32), 0, _NU - 1)
    vs = _V[iu]                                          # (m, nray)
    left, right = vs[:, :-1], vs[:, 1:]
    span = right - left
    good = np.isfinite(span) & (np.abs(span) > 1e-8) & (np.abs(span) < _SPAN_MAX)
    dv = v[:, None]
    cover = good & ((left - dv) * (right - dv) <= 0.0)
    inten = np.where(cover, _DB / np.abs(span), 0.0)
    bmid = _BMID
    out = np.zeros(len(u))
    for i in range(len(u)):
        sel = cover[i]
        if not np.any(sel):
            continue
        bb = bmid[sel]
        ii = inten[i, sel]
        order = np.argsort(bb)
        bb, ii = bb[order], ii[order]
        best = 0.0
        j = 0
        run = 0.0
        for k in range(len(bb)):
            run += ii[k]
            while bb[k] - bb[j] > band_width:
                run -= ii[j]
                j += 1
            if run > best:
                best = run
        out[i] = best
    return out


# ---------------------------------------------------------------- the table

_RIM_ANG = np.linspace(0.0, 2.0 * math.pi, 8, endpoint=False)
_B = np.arange(_B0, _B1 + _DB * 0.5, _DB)
_BMID = 0.5 * (_B[:-1] + _B[1:])
_U = np.arange(_U0, _U1 + _DU * 0.5, _DU)
_NU = len(_U)
_V = np.full((_NU, len(_B)), np.nan, dtype=np.float32)     # across-beam coordinate of each ray at each u
_SHADOW_V = np.full(_NU, np.nan, dtype=np.float32)         # +v where a narrow band first reaches THRESHOLD
_PATHS: list[np.ndarray] = []                              # each ray's (u, v) polyline, r_s units
_PATH_A = np.zeros((1, RAY_POINTS, 2), dtype=np.float32)   # the same polylines, packed for drawing
_HOT_FAR = 4.5                                             # r_s: light further from the axis than this is not looked for
_HOT_V = np.full(_NU, _HOT_FAR)                            # |v| of the nearest light a band reaches THRESHOLD with, either side


def _accel_rows(pos: np.ndarray, h2: np.ndarray) -> np.ndarray:
    r2 = np.sum(pos * pos, axis=1)
    r = np.sqrt(r2)
    return -1.5 * h2[:, None] * pos / (r2 * r2 * r)[:, None]


def _trace_family(bs: np.ndarray) -> list[np.ndarray]:
    """Parallel rays on the bound sphere. Each returned polyline is the part of the ray inside
    the play region, stopped at capture, at half a turn, or once it has left heading outward."""
    n = len(bs)
    x0 = -np.sqrt(np.maximum(BOUND_RADIUS * BOUND_RADIUS - bs * bs, 0.0))
    pos = np.stack([x0, bs.astype(float)], axis=1)
    vel = np.zeros((n, 2))
    vel[:, 0] = 1.0
    h2 = bs * bs
    acc = _accel_rows(pos, h2)
    alive = np.ones(n, dtype=bool)
    turned = np.zeros(n)
    last_h = np.zeros(n)
    store = [[] for _ in range(n)]
    play = 48.0
    for i in range(420):
        if not alive.any():
            break
        r = np.sqrt(np.sum(pos * pos, axis=1))
        inside = r < play
        for k in np.flatnonzero(alive & inside):
            store[k].append((float(pos[k, 0]), float(pos[k, 1])))
        dead = alive & ((r < 1.0) | ((r > BOUND_RADIUS) & (np.sum(pos * vel, axis=1) > 0.0)))
        out = alive & (r > play) & (pos[:, 0] > 36.0) & (np.sum(pos * vel, axis=1) > 0.0)
        alive[dead | out] = False
        dt = np.minimum(np.maximum(STEP_SCALE * r * r, MIN_STEP), MAX_STEP_FRAC * r)
        dt = np.where(alive, dt, 0.0)
        nxt = pos + vel * dt[:, None] + 0.5 * acc * (dt * dt)[:, None]
        nacc = _accel_rows(nxt, h2)
        vel = vel + 0.5 * (acc + nacc) * dt[:, None]
        pos = np.where(alive[:, None], nxt, pos)
        acc = np.where(alive[:, None], nacc, acc)
        hd = np.arctan2(vel[:, 1], vel[:, 0])
        if i == 0:
            last_h = hd.copy()
        else:
            delta = (hd - last_h + math.pi) % (2.0 * math.pi) - math.pi
            turned = np.where(alive, turned + delta, turned)
            last_h = hd
        alive[alive & (np.abs(turned) > _HALF_TURN)] = False
    paths = []
    for pts in store:
        paths.append(np.asarray(pts, dtype=np.float64) if len(pts) > 1 else np.zeros((0, 2)))
    return paths


def _fill_crossings(paths: list[np.ndarray]) -> None:
    """The first time each ray's u increases through a table line: its across-beam coordinate.

    One pass per ray. Walking every table line over every ray is the same answer and far slower,
    and the table has to be ready in under half a second.
    """
    grid = _U
    for i, pts in enumerate(paths):
        if len(pts) < 2:
            continue
        x = pts[:, 0]
        y = pts[:, 1]
        dx = np.diff(x)
        filled = np.zeros(_NU, dtype=bool)
        k = 0
        nseg = len(dx)
        while k < nseg:
            if dx[k] <= 1e-8:
                k += 1
                continue
            k0 = k
            while k < nseg and dx[k] > 1e-8:
                k += 1
            xs = x[k0:k + 1]
            ys = y[k0:k + 1]
            sel = (~filled) & (grid > xs[0]) & (grid <= xs[-1])
            if np.any(sel):
                _V[sel, i] = np.interp(grid[sel], xs, ys)
                filled[sel] = True
            if filled.all():
                break


def _resample(pts: np.ndarray, n: int) -> np.ndarray:
    d = np.hypot(np.diff(pts[:, 0]), np.diff(pts[:, 1]))
    s = np.concatenate(([0.0], np.cumsum(d)))
    if s[-1] < 1e-6:
        return np.repeat(pts[:1], n, axis=0)
    t = np.linspace(0.0, s[-1], n)
    return np.stack([np.interp(t, s, pts[:, 0]), np.interp(t, s, pts[:, 1])], axis=1)


def _resample_bend(pts: np.ndarray, n: int) -> np.ndarray:
    """The same curve, with the samples spent where it bends.

    Arc length alone puts almost every point on the long straight run and leaves the turn
    around the hole as two chords. Weighting by 1/r keeps that turn a curve, at the same
    point count the renderer can afford."""
    r = np.hypot(pts[:, 0], pts[:, 1])
    d = np.hypot(np.diff(pts[:, 0]), np.diff(pts[:, 1]))
    mid_r = np.maximum(0.5 * (r[:-1] + r[1:]), 0.7)
    weight = d * (1.0 + 8.0 / mid_r)
    s = np.concatenate(([0.0], np.cumsum(weight)))
    if s[-1] < 1e-6:
        return np.repeat(pts[:1], n, axis=0)
    t = np.linspace(0.0, float(s[-1]), n)
    return np.stack([np.interp(t, s, pts[:, 0]), np.interp(t, s, pts[:, 1])], axis=1)


def _build_table() -> None:
    global TABLE_BUILD_S
    t0 = time.perf_counter()
    paths = _trace_family(_B)
    drawn = []
    for pts in paths:
        drawn.append(_resample_bend(pts, RAY_POINTS) if len(pts) > 1 else np.zeros((0, 2)))
    _fill_crossings(paths)
    left, right = _V[:, :-1], _V[:, 1:]
    span = np.abs(right - left)
    good = np.isfinite(left) & np.isfinite(right) & (span > 1e-6) & (span < _SPAN_MAX)
    inten = np.where(good, _DB / np.maximum(span, 1e-6), 0.0)
    hot = inten >= THRESHOLD
    lo = np.minimum(left, right)
    hi = np.maximum(left, right)
    covers_axis = hot & (lo <= 0.0) & (hi >= 0.0)
    pos = hot & (lo > 0.0)
    edge = np.where(pos, lo, np.inf).min(axis=1)
    edge = np.where(covers_axis.any(axis=1), 0.0, edge)
    _SHADOW_V[:] = np.where(np.isfinite(edge) & (edge < 4.5), edge, np.nan)
    _PATHS[:] = drawn
    packed = np.zeros((len(_B), RAY_POINTS, 2), dtype=np.float32)
    for i, pts in enumerate(drawn):
        if len(pts) == RAY_POINTS:
            packed[i] = pts
    global _PATH_A
    _PATH_A = packed
    TABLE_BUILD_S = time.perf_counter() - t0


def _build_hot_edge() -> None:
    """_HOT_V, for safe_lane: at each station, how far from the axis the nearest light lies that
    some band position brings to THRESHOLD or more, on either side.

    This is _lookup's own arithmetic. A bundle (two neighbouring rays) lights the points between
    its rays' crossings, with the part of its width in b that the band covers over the gap
    between the crossings. That is most when the band covers it whole, as a sweep does on its
    way past. A band under 2 B_CRIT r_s wide holds one such bundle at a point at a time.
    _SHADOW_V is the same edge on the +v side alone, and it leaves out the bundles narrower
    than 1e-6 that _lookup counts."""
    global TABLE_BUILD_S
    t0 = time.perf_counter()
    left, right = _V[:, :-1], _V[:, 1:]
    span = np.abs(right - left)
    good = np.isfinite(span) & (span > 1e-8) & (span < _SPAN_MAX)
    with np.errstate(divide="ignore", invalid="ignore"):
        hot = good & (np.diff(_B)[None, :] / span >= THRESHOLD)
    near = np.maximum(np.maximum(np.minimum(left, right), -np.maximum(left, right)), 0.0)
    _HOT_V[:] = np.minimum(np.where(hot, near, np.inf).min(axis=1), _HOT_FAR)
    TABLE_BUILD_S += time.perf_counter() - t0


def _lookup(u: np.ndarray, v: np.ndarray, b_lo: float, b_hi: float) -> np.ndarray:
    """Density of the light whose impact parameters lie in [b_lo, b_hi], at points (u, v) in r_s."""
    m = len(u)
    iu = np.clip(np.rint((u - _U0) / _DU).astype(np.int32), 0, _NU - 1)
    i0 = max(0, int(math.floor((b_lo - _B0) / _DB)) - 1)
    i1 = min(len(_B) - 1, int(math.ceil((b_hi - _B0) / _DB)) + 1)
    if i1 <= i0:
        return np.zeros(m)
    cols = np.arange(i0, i1 + 1)
    vs = _V[iu[:, None], cols[None, :]]
    left, right = vs[:, :-1], vs[:, 1:]
    span = right - left
    good = np.isfinite(span) & (np.abs(span) > 1e-8) & (np.abs(span) < _SPAN_MAX)
    dv = v[:, None]
    cover = good & ((left - dv) * (right - dv) <= 0.0)
    b_left = _B[i0:i1]
    b_right = _B[i0 + 1:i1 + 1]
    lo = np.minimum(b_left, b_right)
    hi = np.maximum(b_left, b_right)
    overlap = np.maximum(0.0, np.minimum(hi, b_hi) - np.maximum(lo, b_lo))
    inten = np.where(cover, overlap / np.abs(span), 0.0)
    return inten.sum(axis=1)


def _batch_rays(impacts: np.ndarray, angle: float, rs: float, reach: float,
                resample: bool = True) -> list[np.ndarray]:
    """Several stored rays, rotated together and each clipped to a circle around the hole."""
    impacts = np.asarray(impacts, dtype=float)
    ks = np.clip(np.rint((impacts - _B0) / _DB).astype(np.int32), 0, len(_B) - 1)
    pts = _PATH_A[ks]
    c, s = math.cos(angle), math.sin(angle)
    uu = pts[:, :, 0] * np.float32(rs)
    vv = pts[:, :, 1] * np.float32(rs)
    world = np.empty((len(impacts), RAY_POINTS, 2), dtype=np.float64)
    world[:, :, 0] = uu * c - vv * s
    world[:, :, 1] = uu * s + vv * c
    radius = np.hypot(world[:, :, 0], world[:, :, 1])
    out = []
    origin = np.abs(pts[:, 0, 0]) + np.abs(pts[:, 0, 1]) < 1e-3
    for i in range(len(impacts)):
        if origin[i]:
            continue
        line = _clip_ray(world[i], radius[i], reach, resample)
        if line is not None:
            out.append(line)
    return out


def _clamp01(t: float) -> float:
    if t < 0.0:
        return 0.0
    if t > 1.0:
        return 1.0
    return t


def _clip_ray(world: np.ndarray, radius: np.ndarray, reach: float, resample: bool = True) -> np.ndarray | None:
    """The part of one rotated ray inside the circle, resampled to RAY_POINTS.

    The inside run is one span: a ray is dropped once it has turned half a circle, so it does
    not leave the disc and come back. argmax avoids building an index array per ray."""
    inside = radius <= reach
    if not inside.any():
        return None
    a = int(inside.argmax())
    b = int(len(inside) - 1 - inside[::-1].argmax())
    if a > 0:
        t = _clamp01((reach - radius[a - 1]) / (radius[a] - radius[a - 1] + 1e-12))
        start = world[a - 1] + (world[a] - world[a - 1]) * t
    else:
        start = world[0]
    if b < len(world) - 1 and radius[b + 1] > reach:
        t = _clamp01((reach - radius[b]) / (radius[b + 1] - radius[b] + 1e-12))
        end = world[b] + (world[b + 1] - world[b]) * t
        piece = np.concatenate((start.reshape(1, 2), world[a:b + 1], end.reshape(1, 2)), axis=0)
    else:
        piece = np.concatenate((start.reshape(1, 2), world[a:b + 1]), axis=0)
    if len(piece) < 2:
        return None
    return _resample(piece, RAY_POINTS) if resample else piece


def _world_ray(b_impact: float, angle: float, rs: float, reach: float) -> np.ndarray | None:
    """The stored ray nearest this impact parameter, scaled and turned into world units, and
    clipped to a circle of radius reach around the hole. Always RAY_POINTS long when it hits."""
    got = _batch_rays(np.array([b_impact]), angle, rs, reach, resample=False)
    return got[0] if got else None


def _coming_in(state: Beam, offset: float, arena: float) -> tuple[float, float]:
    """Where the line at this offset comes into the arena, or the nearest point of the arena's
    edge if it passes outside. The straight chord: at the wall the bending has barely begun,
    and the event is what the rest of the game listens for."""
    line = chord(state, offset, arena)
    p = line[0] if line is not None else across(state) * math.copysign(arena, offset)
    return float(p[0]), float(p[1])


_build_table()
_build_hot_edge()
