"""Turns the world's object arrays into sprite instances for the play plane.

Each instance is one row of 15 float32 values (plane.INSTANCE_FLOATS), which shaders/sprite.vert reads:

    0-1  position x, z (world units)       6-8  colour, linear RGB (above 1 glows)
    2-3  half length, half width            9    opacity (0 = additive light only)
    4    heading (radians; 0 = +x, pi/2 = +z)  10  halo strength (grid: half line width)
    5    shape id                           11   halo radius (world units)
    12   the tide's line (radians)          13   how much more than 1 it is drawn along that line
                                            14   how much less than 1 it is drawn across it

Columns 12 to 14 are the tide's stretch (tides.py). All zero is no stretch, which is what rows()
and one() give: rings, the grid, strokes, text and the effects are drawn as they are. Only the
bodies near a hole get one: the ship, the enemies, shots and slugs, the belt's rocks, and the
Orbiter's and the Shade's bodies.

Rows are drawn in order, so later rows sit on top. Positions are blended between the last
two simulation steps (alpha), so motion is smooth at any frame rate.
"""
from __future__ import annotations

import math

import numpy as np

from ..sim import world as w
from ..sim.gravity import ISCO, MARGINALLY_BOUND, radius
from ..sim.kinds import BRUTE, DART, DART_WINDUP, DRONE, GIANT, GUNNER, ORBITER, SHADE
from ..sim.pool import Pool
from . import font, ships, tides
from .plane import INSTANCE_FLOATS

# Shape ids, the same as shaders/sprite.frag's. STROKE: a flat-ended piece of a ribbon; ROCK: a lumpy
# ellipse with a lit rim (the debris belt's rocks, rocks.py)
CIRCLE, SHIP, DIAMOND, RING, CAPSULE, GRID, STROKE, ROCK = range(8)

SHIP_COLOUR = (1.3, 1.75, 2.2)          # the dart's arrowhead uses SHIP; the player's ship is in ships.py
EXHAUST_COLOUR = (0.45, 1.3, 3.0)       # the default; each ship style has its own trail colour
SHOT_COLOUR = (0.8, 2.4, 3.4)
BULLET_COLOUR = (3.6, 0.55, 1.6)
FLASH_COLOUR = (4.0, 4.0, 4.0)
# Each enemy kind's look: shape, half length, half width, colour, halo strength, halo radius
ENEMY_LOOK = {
    DRONE: (DIAMOND, 1.15, 0.85, (3.0, 0.75, 0.22), 0.35, 0.8),
    DART: (SHIP, 1.05, 0.62, (2.8, 0.45, 2.6), 0.4, 0.8),
    GUNNER: (DIAMOND, 1.0, 1.0, (1.5, 2.7, 0.45), 0.35, 0.9),
    BRUTE: (CIRCLE, 2.2, 2.2, (2.6, 0.3, 0.25), 0.3, 1.4),
    ORBITER: (RING, 2.45, 0.70, (0.012, 0.010, 0.008), 0.0, 0.0),  # dark band; bosses.py lays the gold rim and engines on it
    GIANT: (CIRCLE, 3.4, 3.4, (0.020, 0.018, 0.016), 0.0, 0.0),  # a dark disk; bosses.py draws its hull over it
    SHADE: (CIRCLE, 1.62, 1.62, (0.012, 0.008, 0.024), 0.0, 0.0),  # a black body, a breath of violet in it (its
                                                                 # death's ring takes the hue); bosses.py draws the rest
}
WARNING_COLOUR = (1.6, 0.2, 0.35)       # a dart's line before it dashes. Its touch of blue is what sets it
                                        # apart on the orange disk: a purer red measured worse there
WARNING_BACKING = 0.9                   # opacity of the dark stroke under it: added red alone is lost on the bright disk
GRID_COLOUR = (0.035, 0.1, 0.16)        # half the grey-box grid's brightness


def rows(n: int) -> np.ndarray:
    return np.zeros((n, INSTANCE_FLOATS), dtype=np.float32)


def one(x, z, hl, hw, angle, shape, rgb, opacity, glow=0.0, glow_r=0.0, tide=(0.0, 0.0, 0.0)) -> np.ndarray:
    """One sprite's row. tide: its stretch (the line's angle, along, across); none by default."""
    return np.array([[x, z, hl, hw, angle, shape, *rgb, opacity, glow, glow_r, *tide]], dtype=np.float32)


def blended(pool: Pool, idx: np.ndarray, alpha: float) -> tuple[np.ndarray, np.ndarray]:
    """Positions and headings between the previous step (alpha 0) and the last one (alpha 1)."""
    pos = pool.prev_pos[idx] + (pool.pos[idx] - pool.prev_pos[idx]) * alpha
    turn = (pool.angle[idx] - pool.prev_angle[idx] + math.pi) % (2.0 * math.pi) - math.pi
    return pos, pool.prev_angle[idx] + turn * alpha


def segments(segs: np.ndarray, radius: float, rgb, opacity: float = 1.0, glow: float = 0.0,
             glow_r: float = 0.0) -> np.ndarray:
    """Line segments (x0, z0, x1, z1) on the plane as capsule sprites with this stroke radius.
    A capsule's half length runs tip to tip, so it is half the segment plus the radius."""
    segs = np.asarray(segs, dtype=np.float32).reshape(-1, 4)
    a, b = segs[:, 0:2], segs[:, 2:4]
    d = b - a
    out = rows(len(segs))
    out[:, 0:2] = (a + b) * 0.5
    out[:, 2] = np.hypot(d[:, 0], d[:, 1]) * 0.5 + radius
    out[:, 3] = radius
    out[:, 4] = np.arctan2(d[:, 1], d[:, 0])
    out[:, 5] = CAPSULE
    out[:, 6:9] = rgb
    out[:, 9] = opacity
    out[:, 10:12] = (glow, glow_r)
    return out


def ribbon(points: np.ndarray, half_width, rgb, glow: float, glow_r: float) -> np.ndarray:
    """Light along a polyline of points (x, z), as flat-ended STROKE pieces that add up to one
    smooth ribbon where they meet (overlapping capsules would stack into beads). half_width and
    rgb may give one value per piece, len(points) - 1 of them. glow_r must be above zero: a
    stroke's ends fade out just past its length, inside its halo."""
    pts = np.asarray(points, dtype=np.float32).reshape(-1, 2)
    a, b = pts[:-1], pts[1:]
    d = b - a
    out = rows(len(a))
    out[:, 0:2] = (a + b) * 0.5
    out[:, 2] = np.hypot(d[:, 0], d[:, 1]) * 0.5
    out[:, 3] = half_width
    out[:, 4] = np.arctan2(d[:, 1], d[:, 0])
    out[:, 5] = STROKE
    out[:, 6:9] = rgb
    out[:, 10:12] = (glow, glow_r)
    return out


def plane_text(text: str, x: float, z: float, size: float, rgb, align: str = "center", weight: float = 1.0,
               opacity: float = 1.0, glow: float = 0.0, glow_r: float = 0.0) -> np.ndarray:
    """Text written on the play plane, so it is seen through the lens like everything else.
    (x, z) is the top of the first line, as in font.layout (z points south, the way text reads
    with the north-up camera). size is the cap height in world units."""
    return segments(font.layout(text, x, z, size, align), 0.07 * size * weight, rgb, opacity, glow, glow_r)


def grid(arena_radius: float) -> np.ndarray:
    """The faint grid (G): off by default since the wow pass, kept for seeing the lens bend the plane."""
    return one(0.0, 0.0, arena_radius + 6.0, 8.0, 0.0, GRID, GRID_COLOUR, 0.0, 0.035, 0.0)


def guide_rings(rs: float, arena_radius: float) -> np.ndarray:
    """Debug rings: the swallow radius, where a falling body can still circle (2 r_s), the
    innermost stable orbit (3 r_s), and the arena's wall."""
    out = [one(0, 0, 1.5 * rs, 0.08, 0, RING, (2.0, 0.25, 0.15), 0.0),
           one(0, 0, MARGINALLY_BOUND * rs, 0.08, 0, RING, (2.0, 0.9, 0.15), 0.0),
           one(0, 0, ISCO * rs, 0.08, 0, RING, (1.6, 1.6, 0.4), 0.0),
           one(0, 0, arena_radius, 0.12, 0, RING, (0.25, 0.55, 1.0), 0.0)]
    return np.concatenate(out)


def particles(pool: Pool, alpha: float, exhaust=EXHAUST_COLOUR, show_exhaust: bool = True) -> np.ndarray:
    """The world's particles. show_exhaust False leaves out the engine's exhaust dots (the trail
    in fx.py draws the ship's path instead); they still fly in the simulation."""
    idx = pool.live()
    if not show_exhaust:
        idx = idx[pool.kind[idx] != w.EXHAUST]
    out = rows(idx.size)
    if idx.size == 0:
        return out
    pos, _ = blended(pool, idx, alpha)
    vel = pool.vel[idx]
    speed = radius(vel)
    f = np.clip(1.0 - pool.age[idx] / pool.life[idx], 0.0, 1.0)
    kind = pool.kind[idx]
    out[:, 0:2] = pos
    out[:, 4] = np.arctan2(vel[:, 1], vel[:, 0])
    out[:, 9] = 0.0                                         # all additive

    s = kind == w.SPARK
    out[s, 2] = 0.12 + 0.012 * speed[s]
    out[s, 3] = 0.08
    out[s, 5] = CAPSULE
    out[s, 6:9] = np.array([4.0, 1.5, 0.45]) * (f[s] ** 2)[:, None]
    out[s, 10:12] = (0.6, 0.35)

    e = kind == w.EXHAUST
    size = 0.2 + 0.35 * (1.0 - f[e])
    out[e, 2] = size
    out[e, 3] = size
    out[e, 5] = CIRCLE
    out[e, 6:9] = np.asarray(exhaust) * (f[e] ** 2)[:, None]
    out[e, 10:12] = (0.5, 0.4)

    fl = (kind == w.FLASH) | (kind == w.DEBRIS)
    size = 1.2 + 2.5 * (1.0 - f[fl])
    out[fl, 2] = size
    out[fl, 3] = size
    out[fl, 5] = CIRCLE
    out[fl, 6:9] = np.array([5.0, 4.0, 2.6]) * (f[fl] ** 3)[:, None]
    out[fl, 10:12] = (1.0, 2.5)
    return out


def shots(pool: Pool, alpha: float, hole=None) -> np.ndarray:
    """The player's shots. hole: the holes whose tides stretch them (tides.of(world)); None, no stretch."""
    idx = pool.live()
    out = rows(idx.size)
    if idx.size:
        pos, _ = blended(pool, idx, alpha)
        vel = pool.vel[idx]
        out[:, 0:2] = pos
        out[:, 2:4] = (0.6, 0.14)
        out[:, 4] = np.arctan2(vel[:, 1], vel[:, 0])    # streak along the bent path
        out[:, 5] = CAPSULE
        out[:, 6:9] = SHOT_COLOUR
        out[:, 9] = 0.0
        out[:, 10:12] = (0.7, 0.5)
        if hole is not None:
            tides.stretch(out, *hole)
    return out


def bullets(pool: Pool, alpha: float, hole=None) -> np.ndarray:
    """The enemies' slugs. hole: the holes whose tides stretch them (tides.of(world)); None, no stretch."""
    idx = pool.live()
    out = rows(idx.size)
    if idx.size:
        pos, _ = blended(pool, idx, alpha)
        out[:, 0:2] = pos
        out[:, 2:4] = pool.radius[idx, None]
        out[:, 5] = CIRCLE
        out[:, 6:9] = BULLET_COLOUR
        out[:, 9] = 0.0
        out[:, 10:12] = (0.8, 0.9)
        if hole is not None:
            tides.stretch(out, *hole)
    return out


def warning_lines(pool: Pool, alpha: float) -> np.ndarray:
    """Each dart winding up to dash: the line it will dash along, in red light."""
    idx = pool.live()
    idx = idx[(pool.kind[idx] == DART) & (pool.state[idx] == DART_WINDUP)]
    if idx.size == 0:
        return rows(0)
    pos, _ = blended(pool, idx, alpha)
    d = pool.aux[idx]
    line = rows(idx.size)
    line[:, 0:2] = pos + d * 6.5
    line[:, 2:4] = (5.0, 0.06)
    line[:, 4] = np.arctan2(d[:, 1], d[:, 0])
    line[:, 5] = CAPSULE
    line[:, 6:9] = WARNING_COLOUR
    line[:, 10:12] = (0.4, 0.4)
    return line


def warning_backing(pool: Pool, alpha: float) -> np.ndarray:
    """A dark, mostly opaque stroke under each warning line, so that the red reads on the bright
    disk as well as on the dark sky. build() draws these first of all: they dim the disk and the
    sky behind a line, never a slug or a shot crossing it."""
    back = warning_lines(pool, alpha)
    back[:, 2:4] = (5.2, 0.3)                  # wide enough to frame the line's glow too
    back[:, 6:9] = 0.0
    back[:, 9] = WARNING_BACKING
    back[:, 10:12] = 0.0
    return back


def enemies(pool: Pool, alpha: float, warnings: bool = True, hole=None) -> np.ndarray:
    """The enemies, with the outlines of the tougher kinds and (unless warnings is False) the
    darts' red warning lines beneath them. The lines' dark backing is not here: build() puts
    it beneath everything. hole: the holes whose tides stretch each body (tides.of(world)), its
    outline and the Orbiter's dark disk with it; None, no stretch. The Giant's dark disk is never
    stretched (bosses.py draws its hull, strained its own way), nor are the warning lines."""
    idx = pool.live()
    if idx.size == 0:
        return rows(0)
    pos, angle = blended(pool, idx, alpha)
    kind = pool.kind[idx]
    body = rows(idx.size)
    body[:, 0:2] = pos
    body[:, 4] = angle
    body[:, 9] = 1.0
    for k, (shape, hl, hw, rgb, glow, glow_r) in ENEMY_LOOK.items():
        m = kind == k
        body[m, 2:4] = (hl, hw)
        body[m, 5] = shape
        body[m, 6:9] = rgb
        body[m, 10:12] = (glow, glow_r)
    # The Giant's core flashes, and the Shade's shield or core (bosses.py).
    body[(pool.flash[idx] > 0.0) & (kind != GIANT) & (kind != SHADE), 6:9] = FLASH_COLOUR
    pull = np.zeros((idx.size, 3), dtype=np.float32)       # each body's stretch
    if hole is not None:
        pull = tides.columns(pos, *hole)
        pull[kind == GIANT] = 0.0
    body[:, tides.FIRST:] = pull

    extra = []
    for k, ring_r, thick in ((GUNNER, 1.75, 0.11), (BRUTE, 2.55, 0.22)):   # outlines around the tougher kinds
        m = kind == k
        if m.any():
            r = rows(int(m.sum()))
            r[:, 0:2] = pos[m]
            r[:, 2:4] = (ring_r, thick)
            r[:, 5] = RING
            r[:, 6:9] = ENEMY_LOOK[k][3]
            r[:, 10:12] = (0.3, 0.5)
            r[:, tides.FIRST:] = pull[m]
            extra.append(r)
    m = kind == ORBITER
    if m.any():
        # A dark disk, wider than the ring, so the gold rim drawn over it
        # (render/bosses.py) sits on black instead of on the bright disk.
        lane = rows(int(m.sum()))
        lane[:, 0:2] = pos[m]
        lane[:, 2:4] = (3.6, 3.6)
        lane[:, 5] = CIRCLE
        lane[:, 6:9] = 0.0
        lane[:, 9] = 0.90
        lane[:, tides.FIRST:] = pull[m]
        extra.append(lane)
    if warnings:
        extra.append(warning_lines(pool, alpha))
    return np.concatenate(extra + [body])


def ship(world: w.World, alpha: float, time: float, style: ships.ShipStyle = ships.DEFAULT) -> np.ndarray:
    if not world.player_alive:
        return rows(0)
    pos, angle = blended(world.ship, np.array([0]), alpha)
    x, z = (float(v) for v in pos[0])
    blink = world.invulnerable > 0.0 and int(time * 12.0) % 2 == 0
    t = world.tuning
    thrust = float(np.hypot(*world.thrust)) / t.thrust          # 1 at full thrust, more when boosting
    body = ships.draw(style, x, z, float(angle[0]), opacity=0.35 if blink else 1.0, thrust=thrust)
    tides.stretch_body(body, (x, z), *tides.of(world))     # the ship strains as one body; its aim marker doesn't
    ax, az = world.aim
    marker = one(x + ax * 5.0, z + az * 5.0, 0.18, 0.18, 0.0, CIRCLE, style.marker, 0.0, 0.5, 0.5)
    return np.concatenate([marker, body])


def companion_at(world: w.World, alpha: float) -> tuple[float, float, float] | None:
    """The companion hole as this frame shows it: (x, z, r_s) in world units, its place blended
    between steps as the bodies' are, or None while it is away. It has no sprite: the black-hole
    shader draws its shadow and ring (Renderer.render), and picking bends the mouse's ray round
    it (camera.pick), both from this."""
    from ..sim import companion
    from ..sim.tuning import DT
    state = world.companion
    if not companion.active(state):
        return None
    pos = companion.place(state, world.rs) - companion.velocity(state, world.rs, world.gm) * (DT * (1.0 - alpha))
    return float(pos[0]), float(pos[1]), float(companion.size(state, world.rs))


def build(world: w.World, alpha: float, time: float, show_grid: bool = False, show_rings: bool = False,
          style: ships.ShipStyle = ships.DEFAULT, under: np.ndarray | None = None,
          over: np.ndarray | None = None, show_exhaust: bool = False) -> np.ndarray:
    """Every sprite of a frame, bottom to top. The darts' dark warning strokes come first, so
    that they dim only the disk and sky behind a warning line. under and over are effects
    (fx.py): under goes beneath the rest, over goes above the enemies and beneath the ship. The
    exhaust dots are off by default: fx.py's engine trail took their place. The debris belt's
    rocks (rocks.py) lie beneath the shots, the bosses' marks (bosses.py) beneath and above the
    enemies, the pulsar's beam (beam.py) beneath the particles, and the second weapon's light
    (weapons.py) above the enemies and beneath the ship."""
    from . import beam, bosses, rocks, weapons    # here, not at the top: they draw with this module's helpers
    parts = []
    if show_grid:
        parts.append(grid(world.tuning.arena_radius))
    parts.append(warning_backing(world.enemies, alpha))
    if under is not None:
        parts.append(under)
    if show_rings:
        parts.append(guide_rings(world.rs, world.tuning.arena_radius))
    hole = tides.of(world)                        # the tides stretch every body near a hole (tides.py)
    parts += [bosses.under_rows(world, alpha, time), beam.rows(world, alpha, time),
              particles(world.particles, alpha, style.trail, show_exhaust),
              rocks.rows(world.rocks, alpha, time, hole), shots(world.shots, alpha, hole),
              bullets(world.bullets, alpha, hole),
              enemies(world.enemies, alpha, hole=hole), bosses.over_rows(world, alpha, time),
              weapons.rows(world, alpha, time)]
    if over is not None:
        parts.append(over)
    parts.append(ship(world, alpha, time, style))
    return np.concatenate(parts)
