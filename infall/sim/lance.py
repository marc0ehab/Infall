"""The light-path lance, a second weapon (weapons.LANCE): a beam of light from the ship's nose
along the aim, which lasts TIME seconds, follows the aim while it lasts, and burns everything it
crosses. It follows the path light takes round the hole: aimed wide it barely bends, aimed just
past the dark disc it curves round to strike what is behind, and aimed inside the disc's edge it
falls in. (docs/plans/phase-4.md, "The light-path lance")

The path is the lens's own. A ray is a particle under a = -1.5 h^2 x / |x|^5 in r_s units, stepped
with velocity Verlet and the black-hole shader's step (render/lens.py; the numbers are sim/beam.py's
copy, since the simulation imports no drawing code). trace_one() is that step in plain floats along
the plane, every point kept: beam.trace_ray's steps exactly, and about ten times quicker (the
spike, spikes/lance/main.py: 11-58 microseconds a trace). With the companion in (sector 4),
trace_two() adds its bend at every step, each hole with the ray's angular momentum about it, worked
out again after each step: lens.follow_companion's loop without y, copied here for the same reason.

The edge comes out of the trace, not from a rule. Far out it is where the straight aim line passes
B_CRIT (2.598) r_s from the centre; from a ship close in it is tighter, B_CRIT / sqrt(1 + B_CRIT^2
/ r0^3) of the line's distance (2.47 r_s from 4 r_s out).

While a lance is live, World traces it again every step with trace() and takes DAMAGE x DT hit
points off each enemy whose circle the path crosses (a boss through bosses.lanced). Over its
whole TIME that kills a drone and takes about half a brute.

wanted() is the autopilot's test of when to press. It traces with the same trace() as World, so
the two can't drift apart.

    points, status = lance.path(nose, aim, world.rs, lance.REACH)    # (n, 2) points, "ends" or "falls"
    hit = lance.crossed(points, pool.pos[idx], pool.radius[idx])     # which circles the path touches
    lance.wanted(world, act)                                         # the autopilot: press now?
"""
from __future__ import annotations

import math

import numpy as np

from . import bosses
from .beam import B_CRIT, MAX_STEP_FRAC, MIN_STEP, STEP_SCALE
from .kinds import BOSS_KINDS, GIANT, SHADE
from .tuning import DT

# Every number is a proposal the user judges in play.
TIME = 0.4           # s a lance lasts
REACH = 60.0         # u from the hole: the path ends where it leaves this circle (the arena's radius)
DAMAGE = 20.0        # hit points a second to what it crosses, before the upgrades' Boons.lance_power:
                     # 8 over its whole TIME, so a drone (2) dies and a brute (16) loses half
NOSE = 1.3           # u ahead of the ship's centre, where the path starts (the gun's muzzle, World._control_ship)
EDGE = B_CRIT        # r_s: where a far aim's straight line must pass the hole's centre to get by; nearer, it falls in
STEPS = 200          # the most steps a path is followed for (the lens takes 300): only an aim within about
                     # 0.001 r_s of the edge, which circles the hole, needs more, and it ends there (ENDS)
LENGTH = 150.0       # u: the most path a lance has (2.5 arena radii), so one that winds round the hole ends
ENDS = "ends"        # path()'s status: it ran out, at the reach or at LENGTH or STEPS
FALLS = "falls"      # path()'s status: it fell into a hole, the main one or the companion (its last point says which)
# The autopilot's use of it (wanted)
CROSS = 2            # enemies on the path that are worth a charge
GIANT_OPEN = 0.5     # the share of the lance a Giant's core must take (bosses.giant_share) to be worth one:
                     # about eight of its ten plates gone

_CAPTURED, _ESCAPED, _LENGTH, _UNFINISHED = "captured", "escaped", "length", "unfinished"   # the tracers' ends


def trace_one(px: float, pz: float, vx: float, vz: float, reach: float, max_len: float = math.inf,
              max_steps: int = STEPS, clip: bool = True):
    """One ray of light along the plane round the hole, in r_s units (the hole's r_s is 1), from
    (px, pz) heading (vx, vz), with the lens's step: (points, status, steps, (vx, vz)).

    points is a list of (x, z), the start first. status: "captured" (inside r = 1), "escaped"
    (outside `reach` and heading out), "length" (max_len of path used up) or "unfinished"
    (max_steps taken). The checks come in the lens's order, before each step, so with reach
    beam.BOUND_RADIUS, 300 steps and clip off it takes beam.trace_ray's steps exactly. With clip
    on, an escaped ray's last point is cut back to the reach's circle."""
    n = math.hypot(vx, vz)
    vx, vz = vx / n, vz / n
    h = px * vz - pz * vx
    k = -1.5 * h * h
    r2 = px * px + pz * pz
    f = k / (r2 * r2 * math.sqrt(r2))
    ax, az = f * px, f * pz
    pts = [(px, pz)]
    length = 0.0
    sqrt = math.sqrt
    for i in range(max_steps):
        r = sqrt(r2)
        if r < 1.0:
            return pts, _CAPTURED, i, (vx, vz)
        if r > reach and px * vx + pz * vz > 0.0:
            if clip and len(pts) > 1:
                pts[-1] = _cut_at_circle(pts[-2], pts[-1], reach)
            return pts, _ESCAPED, i, (vx, vz)
        dt = STEP_SCALE * r2
        if dt < MIN_STEP:
            dt = MIN_STEP
        if dt > MAX_STEP_FRAC * r:
            dt = MAX_STEP_FRAC * r
        half = 0.5 * dt * dt
        sx, sz = vx * dt + ax * half, vz * dt + az * half
        seg = sqrt(sx * sx + sz * sz)
        if length + seg > max_len:
            t = (max_len - length) / seg
            pts.append((px + sx * t, pz + sz * t))
            return pts, _LENGTH, i + 1, (vx, vz)
        length += seg
        nx, nz = px + sx, pz + sz
        r2 = nx * nx + nz * nz
        f = k / (r2 * r2 * sqrt(r2))
        bx, bz = f * nx, f * nz
        vx, vz = vx + 0.5 * (ax + bx) * dt, vz + 0.5 * (az + bz) * dt
        px, pz, ax, az = nx, nz, bx, bz
        pts.append((px, pz))
    return pts, _UNFINISHED, max_steps, (vx, vz)


def trace_two(px: float, pz: float, vx: float, vz: float, reach: float, cx: float, cz: float, cm: float,
              max_len: float = math.inf, max_steps: int = STEPS, clip: bool = True):
    """trace_one() with the companion in: a second hole at (cx, cz) of r_s cm, in the main hole's
    r_s (cm > 0). (points, status, steps, (vx, vz), by): by is "main" or "companion" for a
    captured ray, else None.

    Each step feels both bends added, a = -1.5 h^2 x / |x|^5 - 1.5 cm h_c^2 x_c / |x_c|^5, with h
    and h_c the ray's angular momentum about each hole, worked out again after every step (the pull
    at a step's new point uses the values from its start). The step is the smaller of the two
    holes' rules, the companion's being the main hole's scaled to its size. This is
    render/lens.py's follow_companion for a ray that stays in the plane, step for step."""
    n = math.hypot(vx, vz)
    vx, vz = vx / n, vz / n
    scale_c, min_c, frac_c = STEP_SCALE / cm, MIN_STEP * cm, MAX_STEP_FRAC / math.sqrt(cm)
    sqrt = math.sqrt
    h = px * vz - pz * vx
    qx, qz = px - cx, pz - cz
    g = qx * vz - qz * vx
    h2, hc2 = h * h, g * g
    r2, c2 = px * px + pz * pz, qx * qx + qz * qz
    f = -1.5 * h2 / (r2 * r2 * sqrt(r2))
    e = -1.5 * cm * hc2 / (c2 * c2 * sqrt(c2))
    ax, az = f * px + e * qx, f * pz + e * qz
    pts = [(px, pz)]
    length = 0.0
    for i in range(max_steps):
        r, rc = sqrt(r2), sqrt(c2)
        if r < 1.0 or rc < cm:
            return pts, _CAPTURED, i, (vx, vz), ("main" if r < 1.0 else "companion")
        if r > reach and px * vx + pz * vz > 0.0:
            if clip and len(pts) > 1:
                pts[-1] = _cut_at_circle(pts[-2], pts[-1], reach)
            return pts, _ESCAPED, i, (vx, vz), None
        dt = STEP_SCALE * r2
        if dt < MIN_STEP:
            dt = MIN_STEP
        if dt > MAX_STEP_FRAC * r:
            dt = MAX_STEP_FRAC * r
        dc = scale_c * c2
        if dc < min_c:
            dc = min_c
        if dc > frac_c * rc:
            dc = frac_c * rc
        if dc < dt:
            dt = dc
        half = 0.5 * dt * dt
        sx, sz = vx * dt + ax * half, vz * dt + az * half
        seg = sqrt(sx * sx + sz * sz)
        if length + seg > max_len:
            t = (max_len - length) / seg
            pts.append((px + sx * t, pz + sz * t))
            return pts, _LENGTH, i + 1, (vx, vz), None
        length += seg
        nx, nz = px + sx, pz + sz
        qx, qz = nx - cx, nz - cz
        r2, c2 = nx * nx + nz * nz, qx * qx + qz * qz
        f = -1.5 * h2 / (r2 * r2 * sqrt(r2))
        e = -1.5 * cm * hc2 / (c2 * c2 * sqrt(c2))
        bx, bz = f * nx + e * qx, f * nz + e * qz
        vx, vz = vx + 0.5 * (ax + bx) * dt, vz + 0.5 * (az + bz) * dt
        px, pz, ax, az = nx, nz, bx, bz
        h = px * vz - pz * vx
        g = qx * vz - qz * vx
        h2, hc2 = h * h, g * g
        pts.append((px, pz))
    return pts, _UNFINISHED, max_steps, (vx, vz), None


def _cut_at_circle(a, b, reach: float):
    """Where the piece a -> b crosses the circle of radius reach round the hole (a inside, b
    outside); b itself when a is outside too."""
    ax, az = a
    dx, dz = b[0] - ax, b[1] - az
    if ax * ax + az * az > reach * reach:
        return b
    dd = dx * dx + dz * dz
    pd = ax * dx + az * dz
    disc = pd * pd - dd * (ax * ax + az * az - reach * reach)
    t = (-pd + math.sqrt(max(disc, 0.0))) / dd if dd > 0.0 else 1.0
    return (ax + dx * t, az + dz * t)


def path(pos, aim, rs: float, reach: float, companion=None) -> tuple[np.ndarray, str]:
    """The lance's path from pos (the ship's nose) along aim, in world units: (points, status).
    points is an (n, 2) array from pos to where it ends, two points at least; status is FALLS
    where it falls into a hole (its last point is inside that hole's r_s), else ENDS: where it
    leaves the circle of radius `reach` round the hole, or after LENGTH of path or STEPS steps
    for one that winds round the hole. companion: None, or the second hole as (x, z, r_s), which
    bends it too and can take it.

    A start beyond `reach` (the soft wall lets the ship sit out there) ends where the path next
    passes back out through its own distance from the hole, so an aim away from the hole from
    out there gives no length."""
    x, z = float(pos[0]), float(pos[1])
    ax, az = float(aim[0]), float(aim[1])
    if math.hypot(ax, az) < 1e-9 or rs <= 0.0:
        return np.array([[x, z], [x, z]]), ENDS
    out = max(float(reach), math.hypot(x, z)) / rs
    if companion is None or companion[2] <= 0.0:
        pts, status, _, _ = trace_one(x / rs, z / rs, ax, az, out, LENGTH / rs)
    else:
        pts, status, _, _, _ = trace_two(x / rs, z / rs, ax, az, out, float(companion[0]) / rs,
                                         float(companion[1]) / rs, float(companion[2]) / rs, LENGTH / rs)
    if len(pts) == 1:
        pts.append(pts[0])
    points = np.array(pts) * rs
    points[0] = (x, z)                             # the nose itself, not its round trip through r_s units
    return points, FALLS if status == _CAPTURED else ENDS


def crossed(points: np.ndarray, centres: np.ndarray, radii: np.ndarray) -> np.ndarray:
    """Which circles the path's segments touch: a bool for each centre (m, 2) and radius (m,).
    Circles clear of the box round the whole path are settled first; only the rest are measured
    against every segment."""
    centres = np.asarray(centres, dtype=float).reshape(-1, 2)
    radii = np.asarray(radii, dtype=float).reshape(-1)
    points = np.asarray(points, dtype=float).reshape(-1, 2)
    out = np.zeros(len(centres), dtype=bool)
    if len(centres) == 0 or len(points) < 2:
        return out
    lo, hi = points.min(axis=0), points.max(axis=0)
    near = np.flatnonzero(((centres > lo - radii[:, None]) & (centres < hi + radii[:, None])).all(axis=1))
    if near.size == 0:
        return out
    c, rad = centres[near], radii[near]
    a, d = points[:-1], points[1:] - points[:-1]
    dd = np.maximum(np.einsum("ij,ij->i", d, d), 1e-300)
    w = c[:, None, :] - a[None, :, :]
    t = np.clip(np.einsum("mnj,nj->mn", w, d) / dd, 0.0, 1.0)
    gap = w - t[:, :, None] * d[None, :, :]
    out[near] = np.einsum("mnj,mnj->mn", gap, gap).min(axis=1) < rad * rad
    return out


def trace(world, aim=None) -> tuple[np.ndarray, str]:
    """This step's path for the world's ship: from its nose along aim (World.aim when None), out
    to REACH, round the companion while it is in. World's hits and wanted() both trace with this."""
    a = world.aim if aim is None else np.asarray(aim, dtype=float)
    n = math.hypot(float(a[0]), float(a[1]))
    a = np.asarray(a, dtype=float) / n if n > 1e-6 else world.aim
    second = world.second
    companion = None if second is None else (second.x, second.z, second.rs)
    return path(world.ship.pos[0] + a * NOSE, a, world.rs, REACH, companion)


def step_damage(boons) -> float:
    """The hit points one simulation step of the lance takes off what it crosses, in a run with
    these Boons (upgrades.Boons)."""
    return DAMAGE * boons.lance_power * DT


def wanted(world, act) -> bool:
    """The autopilot's test: is a lance worth a charge this step? act is the Actions it is about
    to fly: the lance would go along act.aim. Yes when the path World would trace crosses CROSS
    or more of the waves' enemies, or a bared boss: a Shade while its shield is off, or a Giant
    with enough armour gone that its core takes GIANT_OPEN of the lance or more. Never the
    Orbiter, which no damage beats, and never while a lance is still live. Nothing is traced
    when no such crowd or boss is alive to cross."""
    if world.lance_left > 0.0:
        return False
    pool = world.enemies
    ei = pool.live()
    if ei.size == 0:
        return False
    kind = pool.kind[ei]
    plain = ei[~np.isin(kind, BOSS_KINDS)]
    shades = ei[kind == SHADE]
    shades = shades[bosses.shade_bared(pool, shades)] if shades.size else shades
    giants = ei[kind == GIANT]
    giants = giants[bosses.giant_share(pool, giants) >= GIANT_OPEN] if giants.size else giants
    open_bosses = np.concatenate([shades, giants])
    if plain.size < CROSS and open_bosses.size == 0:
        return False
    points, _ = trace(world, act.aim)
    if open_bosses.size and crossed(points, pool.pos[open_bosses], pool.radius[open_bosses]).any():
        return True
    return plain.size >= CROSS and int(crossed(points, pool.pos[plain], pool.radius[plain]).sum()) >= CROSS
