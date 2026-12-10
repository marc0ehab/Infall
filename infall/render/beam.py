"""The pulsar's beam on the play plane (sim/beam.py; World.beam).

During a warning, the strip the sweep will cross is hatched with the paths the light will take.
Each line fades along its path, bright where the light comes in, so the direction reads at a
glance, and a chevron repeats it. A bright bar marks the band's far edge where the sweep stops,
so a ship clear of the bar is clear of the sweep. Behind the hole an opaque lane blocks the
disk, framed by the edges of the ground where a whole ship is safe (sim.beam.safe_lane): that is
the place to tuck in, and the hatching stops at it.
During a sweep the band is separate bent rays, each as bright as the beam is there, thin enough
that they stay rays when the lens bends them again.

They are drawn on the plane, so the hole's lens bends them again on the way to the camera.
scene.build draws them beneath the particles, rocks, shots and enemies.

During a warning only the lines' throb changes from frame to frame, so the strip is built once
and kept (_warning). It is built again when the beam's angle, start or end change (a new
warning), or the hole's r_s does (the hole growing), or the arena or the ship's size do.
While the hole grows that is every frame, so the lines are traced and built all together
(_lines, sim.beam.paths), not one at a time; the rows are the same, bit for bit.
"""
from __future__ import annotations

import math

import numpy as np

from ..sim import beam as sim_beam
from ..sim.world import World
from . import scene

BEAM_COLOUR = (1.15, 0.92, 2.15)     # linear; the ray's core. Blue over 1 blooms, the rest stays violet
WARN_COLOUR = (1.35, 1.02, 2.55)     # the warning's hatching: bright enough to read on the disk
EDGE_COLOUR = (2.55, 2.05, 3.6)      # where the sweep stops: the brightest mark on the strip
SHADOW_COLOUR = (0.35, 1.85, 2.05)   # the safe lane, a different hue from the beam
BACK_COLOUR = (0.02, 0.015, 0.04)    # a dark stroke under the marks, so they read on the disk
LANE_COLOUR = (0.01, 0.014, 0.028)   # opaque: blocks the disk and the stars inside the safe lane
RAY_HALF = 0.08                      # u, half a ray's bright core
RAY_BODY = 0.24                      # u, the violet body. Narrower than the ray spacing, so they stay separate
RAYS = 9                             # rays across the band
LINE_HALF = 0.20                     # u, half a warning line
STOP_HALF = 0.62                     # u, the bar the sweep stops on
HATCH = 9.0                          # u between the warning's lines
BLINK = 5.0                          # the warning's throb, per second
BACK_OPACITY = 0.92
SHOW_FLOOR = 0.04                    # dimmer than this is left undrawn; the burn line is far above it
# The safe lane behind the hole. Its outline is sim.beam.safe_lane for the ship's size: no sweep
# burns a ship whose centre is inside it. The hatching stops at that outline.
CORE_U = 3.2                         # r_s: the lane and its outline start this far behind the hole
LANE_REACH = 0.7                     # of the arena's radius: where the outline ends
# r_s: half the opaque fill at most. The fill is a straight strip, so it is as wide as the
# outline's narrowest place lets it be (near the hole), less LANE_GAP. For r_s 2.08 to 2.5 that
# is this cap: a ship anywhere in the fill stays under the burn line, at most 0.49 (09-12-2026).
LANE_V = 1.20
LANE_GAP = 0.02                      # u: the fill's edge stays this far inside the outline
LANE_LEAST = 0.5                     # u: a fill with less than this half width is not drawn

# The warning's strip as last built, and what it was built for (_warning).
_kept: tuple | None = None


def rows(world: World, alpha: float, time: float) -> np.ndarray:
    b = world.beam
    if b.phase == sim_beam.WARN:
        return _warning(b, world.rs, world.tuning.arena_radius, world.tuning.ship_radius, time)
    if b.phase == sim_beam.SWEEP:
        return _band(b, world.rs, world.tuning.arena_radius)
    return scene.rows(0)


def _fall(dist: np.ndarray, power: np.ndarray) -> np.ndarray:
    """Brightness along each line, 1 where the light comes in and falling off as it travels: the
    share of the line still ahead, to that line's power (float32). A row of dist is a line's
    distance along itself at each point."""
    total = dist[:, -1:]
    short = total < 1e-4
    mid = (0.5 * (dist[:, :-1] + dist[:, 1:]) / np.where(short, 1.0, total)).astype(np.float32)
    out = np.power(1.0 - mid, power[:, None])
    out[short[:, 0]] = 1.0
    return out


def _safe_lane(rs: float, arena: float, ship: float) -> tuple[np.ndarray, np.ndarray] | None:
    """The lane where a ship of this radius is safe, from CORE_U behind the hole: points along
    the axis and the lane's half width at each (u). None if there is no such lane all the way,
    and then no fill, outline or dashes are drawn and the hatching runs across."""
    along, half = sim_beam.safe_lane(rs, ship, CORE_U * rs, arena * LANE_REACH)
    if len(along) < 2 or float(half.min()) <= 0.0:
        return None
    return along, half


def _core_keep(points: np.ndarray, direction: np.ndarray, across: np.ndarray, lane) -> np.ndarray:
    """For each line (a row of points), 1 for each piece, 0 for a piece that crosses the safe
    lane behind the hole.

    The midpoint test lets a long chord jump the lane and still be drawn. The piece's box is
    enough: one chord is only a few units long. The lane is as wide as its outline is at the
    wider of the piece's two ends."""
    if lane is None:
        return np.ones((points.shape[0], points.shape[1] - 1), dtype=np.float32)
    along, half = lane
    # One matrix product over every line gives each point the bits its own line's would.
    u, v = points @ direction, points @ across
    wide = np.interp(u, along, half)
    wide = np.maximum(wide[:, :-1], wide[:, 1:])
    hit = ((np.maximum(u[:, :-1], u[:, 1:]) > along[0])
           & (np.minimum(v[:, :-1], v[:, 1:]) < wide)
           & (np.maximum(v[:, :-1], v[:, 1:]) > -wide))
    return (~hit).astype(np.float32)


def _look(half: float, rgb, glow: float, glow_r: float, opacity: float = 0.0, throbs: bool = False) -> tuple:
    """A stroke's look, in the order _Strokes keeps it."""
    return (half, rgb[0], rgb[1], rgb[2], opacity, glow, glow_r, float(throbs))


class _Strokes:
    """Stroke pieces gathered in drawing order, then turned into rows in one pass.

    A piece's look is its half width, colour, opacity, halo strength and radius, and whether it
    throbs (_look). fall dims each piece's colour and halo; show scales its opacity."""

    def __init__(self):
        self.a: list[np.ndarray] = []
        self.b: list[np.ndarray] = []
        self.looks: list[np.ndarray] = []
        self.fall: list[np.ndarray] = []
        self.show: list[np.ndarray] = []

    def add(self, a: np.ndarray, b: np.ndarray, half: float, rgb, glow: float, glow_r: float,
            opacity: float = 0.0, fall: np.ndarray | None = None, show: np.ndarray | None = None,
            throbs: bool = False) -> None:
        """Pieces from each a to its b (n by 2 each) that share a look."""
        n = len(a)
        if n == 0:
            return
        look = np.array([_look(half, rgb, glow, glow_r, opacity, throbs)], dtype=np.float32)
        ones = np.ones(n, dtype=np.float32)
        self.pieces(a, b, np.repeat(look, n, axis=0),
                    ones if fall is None else fall, ones if show is None else show)

    def pieces(self, a: np.ndarray, b: np.ndarray, looks: np.ndarray, fall: np.ndarray,
               show: np.ndarray) -> None:
        """Pieces from each a to its b, each with its own look (a float32 row), fall and show."""
        self.a.append(a)
        self.b.append(b)
        self.looks.append(looks)
        self.fall.append(fall)
        self.show.append(show)

    def rows(self) -> tuple[np.ndarray, np.ndarray]:
        """The sprite rows (as scene.ribbon makes them), and for each row whether it throbs."""
        if not self.a:
            return scene.rows(0), np.zeros((0, 1), dtype=bool)
        a = np.concatenate(self.a).astype(np.float32)
        b = np.concatenate(self.b).astype(np.float32)
        look = np.concatenate(self.looks)
        fall = np.concatenate(self.fall)
        d = b - a
        out = scene.rows(len(a))
        out[:, 0:2] = (a + b) * 0.5
        out[:, 2] = np.hypot(d[:, 0], d[:, 1]) * 0.5
        out[:, 3] = look[:, 0]
        out[:, 4] = np.arctan2(d[:, 1], d[:, 0])
        out[:, 5] = scene.STROKE
        out[:, 6:9] = look[:, 1:4] * fall[:, None]
        out[:, 9] = look[:, 4] * np.concatenate(self.show)
        out[:, 10] = look[:, 5] * fall
        out[:, 11] = look[:, 6]
        return out, look[:, 7:8] > 0.0


def _chevrons(points: np.ndarray, count: np.ndarray, dist: np.ndarray, frac: float, direction: np.ndarray,
              across: np.ndarray, lane) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """A small arrowhead on each line (a row of points, count of them its own, dist its distance
    along itself), pointing the way the light travels: its tip, frac of the way along, the ends
    of its two wings, and whether it is drawn. A line under 6 u gets none, nor does one whose
    tip is in the safe lane."""
    rows = np.arange(len(points))
    total = dist[:, -1]
    target = frac * total
    # np.searchsorted on each line's distances: they never fall, and past its end they stay at
    # its length, which is more than target. Then clipped to 1 .. count - 1.
    k = np.minimum(np.maximum((dist < target[:, None]).sum(axis=1), 1), count - 1)
    before = points[rows, k - 1]
    tangent = points[rows, k] - before
    length = np.hypot(tangent[:, 0], tangent[:, 1])
    shown = (total >= 6.0) & (length >= 1e-6)
    tangent = tangent / np.where(shown, length, 1.0)[:, None]
    side = tangent[:, ::-1] * np.array((-1.0, 1.0))                  # a quarter turn left
    tip = before + tangent * (target - dist[rows, k - 1])[:, None]
    if lane is not None:
        along, half = lane
        # vecdot is the dot product one tip's tip @ direction makes; a matrix product rounds
        # differently.
        u = np.vecdot(tip, direction)
        shown &= ~((u > along[0]) & (np.abs(np.vecdot(tip, across)) < np.interp(u, along, half)))
    wing, wide = 3.1, 1.65
    back, spread = tip - tangent * wing, side * wide
    return tip, back + spread, back - spread, shown


def _axis_marks(strokes: _Strokes, state: sim_beam.Beam, rs: float, arena: float) -> None:
    """Dashes on the axis behind the hole: the line a ship can sit on and not be burned."""
    direction = sim_beam.direction(state)
    start = 3.6 * rs
    end = min(arena * 0.82, 24.0 * rs)
    if end <= start + 1.5:
        return
    us = []
    u = start
    while u < end:
        us.append(u)
        u += 3.6
    us = np.asarray(us)
    strokes.add(direction * us[:, None], direction * np.minimum(us + 1.7, end)[:, None],
                0.16, SHADOW_COLOUR, 0.35, 0.5)


def _shadow_lane(strokes: _Strokes, state: sim_beam.Beam, rs: float, arena: float, lane) -> None:
    """An opaque corridor on the axis behind the hole.

    The plane is drawn before the disk, and a pixel's alpha blocks whatever the ray meets
    next. Alpha 1 here cuts a dark lane out of the disk and the stars, which is the shadow
    a player can see at a glance. The fill is a straight strip, the same either side of the
    axis, and its edges stay LANE_GAP inside the outline along its whole length."""
    direction, across = sim_beam.direction(state), sim_beam.across(state)
    u0 = CORE_U * rs
    u1 = min(arena * 0.62, 16.0 * rs)
    if lane is None or u1 <= u0 + 2.0:
        return
    along, half = lane
    room = float(half[:int(np.searchsorted(along, u1)) + 1].min()) - LANE_GAP
    wide = min(LANE_V * rs, room)
    if wide < LANE_LEAST:
        return
    # Overlapping strips, the outer two ending exactly at the fill's edge.
    count = max(2, math.ceil(2.0 * wide / max(0.7, wide / 4.0)))
    strip = 0.62 * 2.0 * wide / count
    shift = across * np.linspace(strip - wide, wide - strip, count)[:, None]
    strokes.add(direction * u0 + shift, direction * u1 + shift, strip, LANE_COLOUR, 0.0, 0.25, 1.0)


def _warning(state: sim_beam.Beam, rs: float, arena: float, ship: float, time: float) -> np.ndarray:
    """The warning's rows now. The strip is built when a warning starts and again only if the
    hole grows; every other frame copies it and sets the throb."""
    global _kept
    key = (state.angle, state.start, state.end, rs, arena, ship)
    if _kept is None or _kept[0] != key:
        _kept = (key, *_strip(state, rs, arena, ship))
    return _throbbing(_kept[1], _kept[2], time)


def _warning_anew(state: sim_beam.Beam, rs: float, arena: float, ship: float, time: float) -> np.ndarray:
    """The same rows built from nothing, as every frame once was. The tests compare the two."""
    return _throbbing(*_strip(state, rs, arena, ship), time)


def _throbbing(base: np.ndarray, lit: np.ndarray, time: float) -> np.ndarray:
    """A copy of the strip with its lines at this moment's brightness."""
    throb = np.float32(0.86 + 0.14 * math.sin(time * BLINK * math.pi))
    out = base.copy()
    out[:, 6:9] *= np.where(lit, throb, np.float32(1.0))
    return out


def _strip(state: sim_beam.Beam, rs: float, arena: float, ship: float) -> tuple[np.ndarray, np.ndarray]:
    """The strip, the way the light travels, where the sweep stops, and the lane behind the hole
    where a ship of this radius is safe, with the lines at full brightness. Also, for each row,
    whether it throbs (the lines do; their dark backing, the chevrons and the lane's marks stay
    steady)."""
    direction, across = sim_beam.direction(state), sim_beam.across(state)
    lane = _safe_lane(rs, arena, ship)
    side = math.copysign(1.0, state.start - state.end)
    # The band's middle stops at end, so its light reaches WIDTH/2 past it, and the bar is drawn
    # at that far edge. A ship clear of the bar is clear of the sweep, near the hole too: a ship
    # was burned at most 1.02 u past this line, its own radius (09-12-2026). At end, 4.9-6.8 u.
    edge = state.end - side * 0.5 * sim_beam.WIDTH
    offsets = [edge]
    off = edge + side * HATCH
    while abs(off) < arena - 1.0:
        offsets.append(off)
        off += side * HATCH
    strokes = _Strokes()
    _shadow_lane(strokes, state, rs, arena, lane)
    _lines(strokes, state, offsets, rs, arena, lane)
    if lane is not None:
        along, half = lane
        # The outline: the lane's two edges, the one on the + side first.
        edges = direction * along[:, None] + across * (np.array((1.0, -1.0))[:, None] * half)[:, :, None]
        strokes.add(edges[:, :-1].reshape(-1, 2), edges[:, 1:].reshape(-1, 2), 0.22, SHADOW_COLOUR, 0.4, 0.6)
        _axis_marks(strokes, state, rs, arena)
    return strokes.rows()


# The looks of the lines' strokes (_lines): the stop bar's dark backing and a hatch line's, the
# stop bar's light and a hatch line's, and the chevron, under the stop bar, which stays the brightest.
_LINE_LOOKS = np.array([_look(STOP_HALF + 0.34, BACK_COLOUR, 0.0, 0.3, BACK_OPACITY),
                        _look(0.46, BACK_COLOUR, 0.0, 0.3, BACK_OPACITY),
                        _look(STOP_HALF, EDGE_COLOUR, 0.55, 0.9, throbs=True),
                        _look(LINE_HALF, WARN_COLOUR, 0.22, 0.55, throbs=True),
                        _look(0.20, np.asarray(WARN_COLOUR) * 1.15, 0.35, 0.55)], dtype=np.float32)


def _lines(strokes: _Strokes, state: sim_beam.Beam, offsets: list[float], rs: float, arena: float,
           lane) -> None:
    """The strip's lines, all traced and built together: the stop bar at offsets[0] and a hatch
    line at each of the others. Each line gives its dark backing, then its light, then on a hatch
    line a chevron, line after line in the order of offsets: the order they are drawn in."""
    points, count = sim_beam.paths(state, offsets, rs, arena)
    drawn = count >= 2
    if not drawn.any():
        return
    stop = np.flatnonzero(drawn) == 0                # the stop bar, if its line is drawn
    if not drawn.all():
        points, count = points[drawn], count[drawn]
    lines, pieces = points.shape[0], points.shape[1] - 1
    direction, across = sim_beam.direction(state), sim_beam.across(state)
    # Each line's distance along itself; its row's steps past its end have no length.
    step = points[:, 1:] - points[:, :-1]
    dist = np.zeros((lines, pieces + 1))
    np.cumsum(np.hypot(step[:, :, 0], step[:, :, 1]), axis=1, out=dist[:, 1:])
    keep = _core_keep(points, direction, across, lane)
    along = _fall(dist, np.where(stop, np.float32(0.45), np.float32(2.2)))
    # The stop bar stays bright its whole length, brighter where the light comes in.
    # A hatch fades harder, and neither is drawn across the safe lane.
    fall = np.where(stop[:, None], 0.58 + 0.42 * along, 0.16 + 0.84 * along) * keep
    tip, left, right, chevron = _chevrons(points, count, dist, 0.28, direction, across, lane)
    chevron &= ~stop
    # A grid with a row per line: its backing's pieces, its light's, then its chevron's two
    # strokes. Read in order, the places in use are the rows as they are drawn.
    used = np.arange(pieces) < (count - 1)[:, None]
    used = np.flatnonzero(np.concatenate((used, used, np.repeat(chevron[:, None], 2, axis=1)), axis=1))
    segs = np.concatenate((points[:, :-1], points[:, 1:]), axis=2)          # each piece's a, then b
    wings = np.concatenate((np.array((left, right)), np.array((tip, tip))), axis=2).transpose(1, 0, 2)
    ab = np.concatenate((segs, segs, wings), axis=1).reshape(-1, 4)[used]
    # Each place's fall, show and look (_LINE_LOOKS: 0 and 2 for the stop bar, 1 and 3 for a
    # hatch line, 4 for a chevron).
    marks = np.ones((lines, 2 * pieces + 2, 3), dtype=np.float32)
    marks[:, pieces:2 * pieces, 0] = fall
    marks[:, :pieces, 1] = keep
    hatch = (~stop)[:, None]
    marks[:, :pieces, 2] = hatch
    marks[:, pieces:2 * pieces, 2] = 2 + hatch
    marks[:, 2 * pieces:, 2] = 4
    marks = marks.reshape(-1, 3)[used]
    strokes.pieces(ab[:, :2], ab[:, 2:], _LINE_LOOKS[marks[:, 2].astype(np.intp)], marks[:, 0], marks[:, 1])


def _layers(a: np.ndarray, b: np.ndarray, fall: np.ndarray, body: np.ndarray) -> np.ndarray:
    """Both ribbons of every piece (from a to b), written into one array. The dim bodies come
    first, then the cores."""
    a = a.astype(np.float32)
    b = b.astype(np.float32)
    d = b - a
    n = len(a)
    out = scene.rows(n * 2)
    both = out.reshape(2, n, scene.INSTANCE_FLOATS)
    both[:, :, 0:2] = (a + b) * 0.5
    both[:, :, 2] = np.hypot(d[:, 0], d[:, 1]) * np.float32(0.5)
    both[:, :, 4] = np.arctan2(d[:, 1], d[:, 0])
    both[:, :, 5] = scene.STROKE
    both[0, :, 3] = RAY_BODY
    both[1, :, 3] = RAY_HALF
    both[0, :, 6:9] = (body * np.float32(0.32)) * fall[:, None]
    both[1, :, 6:9] = body * fall[:, None]
    both[0, :, 10] = np.float32(0.08) * fall
    both[1, :, 10] = np.float32(0.28) * fall
    both[0, :, 11] = np.float32(0.32)
    both[1, :, 11] = np.float32(0.42)
    return out


def _band(state: sim_beam.Beam, rs: float, arena: float) -> np.ndarray:
    """The band's bent rays, each piece as bright as the beam is strong there."""
    rays = sim_beam.rays(state, rs, arena, RAYS, resample=False)
    if not rays:
        return scene.rows(0)
    a = np.concatenate([ray[:-1] for ray in rays])
    b = np.concatenate([ray[1:] for ray in rays])
    strength = sim_beam.strength(state, 0.5 * (a + b), rs)
    # A ray that is dim along its whole length is left out; a dim piece of a drawn ray is black.
    counts = np.array([len(ray) - 1 for ray in rays])
    first = np.cumsum(counts) - counts
    shown = np.maximum.reduceat(strength, first) >= SHOW_FLOOR
    if not shown.any():
        return scene.rows(0)
    fall = np.where(strength >= SHOW_FLOOR, strength, 0.0).astype(np.float32)
    if not shown.all():
        pieces = np.repeat(shown, counts)
        a, b, fall = a[pieces], b[pieces], fall[pieces]
    return _layers(a, b, fall, np.asarray(BEAM_COLOUR, dtype=np.float32))
