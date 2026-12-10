"""The light-bending maths of the black-hole shader, in plain Python and NumPy.

shaders/blackhole.frag uses the same rules and the same numbers (the renderer passes these
constants to it as uniforms). tests/test_blackhole_physics.py checks them against textbook
values, and first_plane_hit() follows a single ray exactly as the shader does, so the mouse
can aim at what the player sees.

Units: the Schwarzschild radius r_s = 1. The event horizon is the sphere r = 1, light can
circle the hole at r = 1.5 (the photon sphere), and the innermost stable orbit for gas is
r = 3, which is where the accretion disk starts. The game works in its own world units and
divides by the hole's current r_s before using anything here.

How light bends
---------------
For light passing a non-spinning black hole, u = 1/r along the path obeys

    d^2u/dphi^2 + u = 1.5 u^2                      (r_s = 1)

A particle in ordinary flat space pulled toward the centre by a force F (per unit mass)
obeys Binet's equation

    d^2u/dphi^2 + u = -F / (h^2 u^2),     h = |x cross v| (angular momentum per unit mass)

The two match when F = -1.5 h^2 u^4, which is the acceleration

    a = -1.5 h^2 x / |x|^5

So each ray is moved like a particle under that pull, and its path is exactly the light's
path. (The step parameter is not real time, which doesn't matter for a path.)
Steps are small near the hole and grow with distance. Positions and velocities are
updated with velocity Verlet, which keeps near-circular paths stable.

Outside BOUND_RADIUS the bending is ignored. Bending falls off only slowly (about 2/b
radians for a ray passing at distance b), so the sphere must hold the camera and the whole
play plane: at 200 r_s the bending left out is under 0.6 degrees and only shifts the sky.
With 50 r_s the play plane showed a kink along the sphere's edge, because a ray just
missing the sphere got no bending while one just inside it got a sudden share.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

# Ray stepping (the shader receives the same values)
BOUND_RADIUS = 200.0  # bending is followed only inside this sphere
STEP_SCALE = 0.02     # step = STEP_SCALE * r^2 ...
MIN_STEP = 0.01       # ... but at least this ...
MAX_STEP_FRAC = 0.15  # ... and at most 15% of the current distance
MAX_STEPS = 300       # a ray still going after this many steps is drawn black

# Accretion disk, in the plane y = 0
DISK_INNER = 3.0      # innermost stable orbit
DISK_OUTER = 15.0

# Largest value of the raw temperature profile below, reached at r = 49/36 * DISK_INNER
T_PEAK = (6.0 / 7.0) ** 1.5 * (1.0 / 7.0) ** 0.25


@dataclass
class Ray:
    status: str          # "captured", "escaped" or "unfinished"
    pos: np.ndarray
    vel: np.ndarray
    steps: int


def step_size(r: float) -> float:
    return min(max(STEP_SCALE * r * r, MIN_STEP), MAX_STEP_FRAC * r)


def accel(pos: np.ndarray, h2: float) -> np.ndarray:
    r2 = float(pos @ pos)
    return -1.5 * h2 * pos / (r2 * r2 * math.sqrt(r2))


def trace_ray(pos, vel, max_steps: int = MAX_STEPS) -> Ray:
    """Follow one ray from a point inside BOUND_RADIUS, exactly as the shader does."""
    pos = np.asarray(pos, dtype=float)
    vel = np.asarray(vel, dtype=float)
    h = np.cross(pos, vel)
    h2 = float(h @ h)
    acc = accel(pos, h2)
    for i in range(max_steps):
        r = math.sqrt(float(pos @ pos))
        if r < 1.0:
            return Ray("captured", pos, vel, i)
        if r > BOUND_RADIUS and float(pos @ vel) > 0.0:
            return Ray("escaped", pos, vel, i)
        dt = step_size(r)
        nxt = pos + vel * dt + 0.5 * acc * dt * dt
        nacc = accel(nxt, h2)
        vel = vel + 0.5 * (acc + nacc) * dt
        pos, acc = nxt, nacc
    return Ray("unfinished", pos, vel, max_steps)


def first_plane_hit(origin, direction, max_steps: int = MAX_STEPS) -> tuple[str, float, float]:
    """Where a camera ray first crosses the plane y = 0, bent exactly as the shader bends it.

    origin and direction are in r_s units; direction needn't be unit length. Returns
    ("hit", x, z), or (status, nan, nan) when the ray never crosses the plane: "captured"
    (fell in), "escaped" (left for the sky) or "unfinished" (out of steps; the shader draws
    those black, like captured ones). Plain floats rather than NumPy: for one ray a frame
    that is about ten times faster.
    """
    px, py, pz = (float(c) for c in origin)
    dx, dy, dz = (float(c) for c in direction)
    n = math.sqrt(dx * dx + dy * dy + dz * dz)
    vx, vy, vz = dx / n, dy / n, dz / n
    nan = math.nan

    def plane_t(y: float, vy_: float) -> float:
        return -y / vy_ if abs(vy_) > 1e-7 else -1.0

    # Outside the bound sphere the ray is straight; it may cross the plane before entering.
    r2 = px * px + py * py + pz * pz
    bound2 = BOUND_RADIUS * BOUND_RADIUS
    if r2 > bound2:
        b = px * vx + py * vy + pz * vz
        disc = b * b - (r2 - bound2)
        enters = b < 0.0 and disc > 0.0
        t_enter = -b - math.sqrt(disc) if enters else math.inf
        t = plane_t(py, vy)
        if 0.0 < t < t_enter:
            return "hit", px + vx * t, pz + vz * t
        if not enters:
            return "escaped", nan, nan
        px, py, pz = px + vx * t_enter, py + vy * t_enter, pz + vz * t_enter

    hx, hy, hz = py * vz - pz * vy, pz * vx - px * vz, px * vy - py * vx
    k = -1.5 * (hx * hx + hy * hy + hz * hz)
    r2 = px * px + py * py + pz * pz
    f = k / (r2 * r2 * math.sqrt(r2))
    ax, ay, az = f * px, f * py, f * pz
    for _ in range(max_steps):
        r = math.sqrt(px * px + py * py + pz * pz)
        if r < 1.0:
            return "captured", nan, nan
        if r > BOUND_RADIUS and px * vx + py * vy + pz * vz > 0.0:
            t = plane_t(py, vy)   # straight on from here, as in the shader
            if t > 0.0:
                return "hit", px + vx * t, pz + vz * t
            return "escaped", nan, nan
        dt = min(max(STEP_SCALE * r * r, MIN_STEP), MAX_STEP_FRAC * r)
        half = 0.5 * dt * dt
        nx, ny, nz = px + vx * dt + ax * half, py + vy * dt + ay * half, pz + vz * dt + az * half
        n2 = nx * nx + ny * ny + nz * nz
        f = k / (n2 * n2 * math.sqrt(n2))
        bx, by, bz = f * nx, f * ny, f * nz
        vx, vy, vz = vx + 0.5 * (ax + bx) * dt, vy + 0.5 * (ay + by) * dt, vz + 0.5 * (az + bz) * dt
        if py * ny < 0.0:
            s = py / (py - ny)
            return "hit", px + (nx - px) * s, pz + (nz - pz) * s
        px, py, pz, ax, ay, az = nx, ny, nz, bx, by, bz
    return "unfinished", nan, nan


# The companion (sector 4)
# ------------------------
# A second, smaller hole of r_s `size` (in the main hole's r_s) circles the first, and each ray
# feels both bends added together: the companion pulls by the same rule, with its own size and
# the ray's angular momentum h_c about it, a = -1.5 size h_c^2 x_c / |x_c|^5. Neither h nor h_c
# stays the same along the ray now, so both are worked out again after each step. That isn't
# exact relativity for two holes, but each hole's shadow and ring come out where they should
# (tests/test_companion_lens.py; spikes/companion measured the rest). The step is the smaller of
# the two holes' rules: near the companion its rule is the main hole's scaled to its size, and
# far out it takes companion_step_frac(size) of the distance to it. follow_companion() steps a
# ray exactly as the shader's companion loop does.

def companion_step_frac(size: float) -> float:
    """The companion's longest step, as a share of the distance to it (the shader's
    uCompanionFrac). Its pull is size times the main hole's at the same distance, and a step's
    error goes as the pull times the step's share squared, so MAX_STEP_FRAC / sqrt(size) keeps
    the main hole's error."""
    return MAX_STEP_FRAC / math.sqrt(size)


def peri_impact(r: float, size: float) -> float:
    """A ray's impact parameter about a hole of r_s size, from its closest approach r: for one hole
    b = r / sqrt(1 - size / r), least (the critical 3 sqrt(3) / 2 size) at the photon sphere. The
    shader's periImpact(), for the rings of rays that got away."""
    return r / math.sqrt(max(1.0 - size / r, 1e-6))


def ring_impact(h2: float, v2: float, r: float, size: float) -> float:
    """A ray's impact parameter b = h / v_inf about a hole of r_s size, from h^2 and v^2 at r: v_inf^2
    is v^2 less the hole's own share, size h^2 / r^3. The shader's ringImpact(), for the rings of
    rays that fell in."""
    return math.sqrt(h2 / max(v2 - size * h2 / (r * r * r), 1e-6))


@dataclass
class CompanionRay:
    status: str          # "hit" (it crossed the plane), "captured", "escaped" or "unfinished"
    x: float             # where it first crossed the plane, in r_s; nan when it didn't
    z: float
    vel: tuple           # its velocity when it stopped: for a ray that got away, the way it left
    by: str | None       # the hole that swallowed it, "main" or "companion"; None when neither did
    ring: float          # its impact parameter about the main hole and about the companion, as the
    ring_c: float        # shader works them out for the rings once the ray is done; nan for a ray
                         # stopped where it crossed the plane in the sphere, as the shader goes on


def follow_companion(origin, direction, companion, max_steps: int = MAX_STEPS) -> CompanionRay:
    """Follow one camera ray with the companion in, exactly as the shader's companion loop does,
    to where it first crosses the plane y = 0. origin and direction as for first_plane_hit().
    companion: (x, y, z, size), its centre and r_s in the main hole's r_s, size > 0 (the shader's
    uCompanion). Plain floats, as in first_plane_hit()."""
    cx, cy, cz, cm = (float(c) for c in companion)
    px, py, pz = (float(c) for c in origin)
    dx, dy, dz = (float(c) for c in direction)
    n = math.sqrt(dx * dx + dy * dy + dz * dz)
    vx, vy, vz = dx / n, dy / n, dz / n
    nan = math.nan

    def plane_t(y: float, vy_: float) -> float:
        return -y / vy_ if abs(vy_) > 1e-7 else -1.0

    # Outside the bound sphere the ray is straight; it may cross the plane before entering.
    r2 = px * px + py * py + pz * pz
    bound2 = BOUND_RADIUS * BOUND_RADIUS
    if r2 > bound2:
        b = px * vx + py * vy + pz * vz
        disc = b * b - (r2 - bound2)
        enters = b < 0.0 and disc > 0.0
        t_enter = -b - math.sqrt(disc) if enters else math.inf
        t = plane_t(py, vy)
        if 0.0 < t < t_enter:
            return CompanionRay("hit", px + vx * t, pz + vz * t, (vx, vy, vz), None, nan, nan)
        if not enters:
            return CompanionRay("escaped", nan, nan, (vx, vy, vz), None, nan, nan)
        px, py, pz = px + vx * t_enter, py + vy * t_enter, pz + vz * t_enter

    def pull(x: float, y: float, z: float, h2: float, hc2: float) -> tuple[float, float, float]:
        q2 = x * x + y * y + z * z
        f = -1.5 * h2 / (q2 * q2 * math.sqrt(q2))
        qx, qy, qz = x - cx, y - cy, z - cz
        c2 = qx * qx + qy * qy + qz * qz
        g = -1.5 * cm * hc2 / (c2 * c2 * math.sqrt(c2))
        return f * x + g * qx, f * y + g * qy, f * z + g * qz

    def momenta(x: float, y: float, z: float, ux: float, uy: float, uz: float) -> tuple[float, float]:
        hx, hy, hz = y * uz - z * uy, z * ux - x * uz, x * uy - y * ux
        qx, qy, qz = x - cx, y - cy, z - cz
        gx, gy, gz = qy * uz - qz * uy, qz * ux - qx * uz, qx * uy - qy * ux
        return hx * hx + hy * hy + hz * hz, gx * gx + gy * gy + gz * gz

    def done(status: str, x: float, z: float, r: float, rc: float, by: str | None) -> CompanionRay:
        """How the shader ends a ray: each ring's impact parameter from where it fell in, or from
        its closest approach to that hole if it got away."""
        v2 = vx * vx + vy * vy + vz * vz
        ring = ring_impact(h2, v2, r, 1.0) if r < 1.0 else peri_impact(near_r, 1.0)
        ring_c = ring_impact(hc2, v2, rc, cm) if rc < cm else peri_impact(near_c, cm)
        return CompanionRay(status, x, z, (vx, vy, vz), by, ring, ring_c)

    scale_c, min_c, frac_c = STEP_SCALE / cm, MIN_STEP * cm, companion_step_frac(cm)
    near_r = near_c = 1e9
    h2, hc2 = momenta(px, py, pz, vx, vy, vz)
    ax, ay, az = pull(px, py, pz, h2, hc2)
    for _ in range(max_steps):
        r = math.sqrt(px * px + py * py + pz * pz)
        rc = math.sqrt((px - cx) ** 2 + (py - cy) ** 2 + (pz - cz) ** 2)
        if r < 1.0 or rc < cm:
            return done("captured", nan, nan, r, rc, "main" if r < 1.0 else "companion")
        near_r, near_c = min(near_r, r), min(near_c, rc)
        if r > BOUND_RADIUS and px * vx + py * vy + pz * vz > 0.0:
            t = plane_t(py, vy)   # straight on from here, as in the shader
            if t > 0.0:
                return done("hit", px + vx * t, pz + vz * t, r, rc, None)
            return done("escaped", nan, nan, r, rc, None)
        dt = min(min(max(STEP_SCALE * r * r, MIN_STEP), MAX_STEP_FRAC * r),
                 min(max(scale_c * rc * rc, min_c), frac_c * rc))
        half = 0.5 * dt * dt
        nx, ny, nz = px + vx * dt + ax * half, py + vy * dt + ay * half, pz + vz * dt + az * half
        nax, nay, naz = pull(nx, ny, nz, h2, hc2)        # with h^2 and h_c^2 from the step's start
        vx, vy, vz = vx + 0.5 * (ax + nax) * dt, vy + 0.5 * (ay + nay) * dt, vz + 0.5 * (az + naz) * dt
        if py * ny < 0.0:
            s = py / (py - ny)
            return CompanionRay("hit", px + (nx - px) * s, pz + (nz - pz) * s, (vx, vy, vz), None, nan, nan)
        px, py, pz, ax, ay, az = nx, ny, nz, nax, nay, naz
        h2, hc2 = momenta(px, py, pz, vx, vy, vz)
    r = math.sqrt(px * px + py * py + pz * pz)
    rc = math.sqrt((px - cx) ** 2 + (py - cy) ** 2 + (pz - cz) ** 2)
    return done("unfinished", nan, nan, r, rc, None)


def first_plane_hit_companion(origin, direction, companion,
                              max_steps: int = MAX_STEPS) -> tuple[str, float, float]:
    """first_plane_hit() with the companion in (follow_companion()): ("hit", x, z), or (status,
    nan, nan)."""
    ray = follow_companion(origin, direction, companion, max_steps)
    return ray.status, ray.x, ray.z


def disk_temperature(r):
    """Thin-disk temperature, T proportional to r^-3/4 (1 - sqrt(r_in/r))^1/4, scaled so the peak is 1."""
    x = DISK_INNER / np.asarray(r, dtype=float)
    return x ** 0.75 * np.clip(1.0 - np.sqrt(x), 0.0, None) ** 0.25 / T_PEAK


def blackbody_rgb(kelvin: float) -> tuple[float, float, float]:
    """Colour of a glowing body (Tanner Helland's fit), linear RGB, brightest channel 1.

    Same constants as blackbody() in the shader.
    """
    t = min(max(kelvin, 1000.0), 40000.0) / 100.0
    if t <= 66.0:
        r = 1.0
        g = 0.39008157876901960784 * math.log(t) - 0.63184144378862745098
    else:
        r = 1.29293618606274509804 * (t - 60.0) ** -0.1332047592
        g = 1.12989086089529411765 * (t - 60.0) ** -0.0755148492
    if t >= 66.0:
        b = 1.0
    elif t <= 19.0:
        b = 0.0
    else:
        b = 0.54320678911019607843 * math.log(t - 10.0) - 1.19625408914
    clamp = lambda v: min(max(v, 0.0), 1.0)  # noqa: E731
    return tuple(clamp(c) ** 2.2 for c in (r, g, b))
