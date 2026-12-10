"""The second weapons on the play plane: the lance's light and the pulse's ring (phase 4, step 1b;
docs/briefs/weapons.md, Part C). scene.build calls rows() once, over the enemies and under the ship.
Everything here is light added on the plane, so the hole's lens bends it again in the picture.

- The live lance, along World.lance_points: a bright core over a dim gold body, as the pulsar's
  rays are drawn (beam.py), in a colour of its own. It swells as it fires and thins out over the
  end of its time. Where it runs out to its reach it fades along its last stretch; where it falls
  into a hole (any other World.lance_status) it stays bright to the end and a flare burns there. A
  spark sits on the ship's nose.
- The last pulse: a ring in the ship's colour that bursts from World.pulse_at, fast at first, and
  reaches the pulse's reach as it fades out, over RING_TIME; a soft wake inside it, and a flash at
  the ship as it bursts. The black-hole shader pushes the picture outward round the same front
  (moments.py's shock wave, which reads ring_radius() and RING_TIME from here).
"""
from __future__ import annotations

import numpy as np

from ..sim import lance, pulse
from . import scene

LANCE_CORE = (4.4, 4.0, 3.0)        # the lance's core: white-hot, a touch warm
LANCE_BODY = (2.6, 1.7, 0.42)       # its body: gold, apart from the pulsar's violet and the shots' blue
LANCE_CORE_HALF = 0.11              # u: half the core's width
LANCE_BODY_HALF = 0.34              # u: half the body's
LANCE_CORE_GLOW = (0.5, 0.7)        # the core's halo: strength, radius (u)
LANCE_BODY_GLOW = (0.16, 1.1)       # the body's
LANCE_PIECE = 2.0                   # u: no piece of its ribbon is longer, so its fade is smooth on a straight run
LANCE_FADE = 0.3                    # the share of its length it fades out over, where it ends at its reach
LANCE_SWELL = 0.6                   # it is this much wider as it fires...
LANCE_IN = 0.2                      # ...settling over this share of its time
LANCE_OUT = 0.35                    # it thins and dims to nothing over this last share of its time
LANCE_THIN = 0.35                   # its width at the very end, as a share of its full width
MUZZLE = (0.34, 0.9, 1.5)           # the spark on the nose: radius (u), halo strength, halo radius (u)
FLARE = (0.55, 1.6, 3.2)            # the flare where it falls in: its hot heart's radius (u), halo strength, radius (u)
FLARE_RING = (1.5, 0.12)            # and the ring round it: radius (u) at its widest, half thickness (u)
FLARE_RING_GLOW = (0.5, 0.6)        # that ring's halo: strength, radius (u)
FLARE_BEAT = (14.0, 0.25)           # the ring breathes this many times a second, in by this share of its radius
RING_TIME = 0.5                     # s the pulse's ring takes to reach the pulse's reach and fade out
RING_THICK = 0.26                   # u: half the ring's thickness as it bursts; half that as it ends
RING_GLOW = (0.7, 1.2)              # its halo: strength, radius (u)
RING_FADE = 1.5                     # the ring dims as the time it has left to this power: bright for most of its run
WAKE = (1.1, 0.7, 0.22)             # the soft wake inside the ring: how far behind (u), half thickness (u), brightness
WAKE_GLOW = (0.3, 1.4)              # its halo: strength, radius (u)
BURST_DIM = 0.6                     # the flash's own disc, as a share of the ship's colour (its halo does the rest)
BURST = (1.4, 1.2, 4.0, 0.3)        # the flash at the ship: radius (u), halo strength, radius (u), and the share of
                                    # RING_TIME it lasts


def ring_radius(age: float, reach: float) -> float:
    """How far the pulse's front is from its centre, age seconds after the burst (u): out fast,
    slowing, and at the reach at RING_TIME. 0 before the burst; the reach after."""
    u = min(max(age / RING_TIME, 0.0), 1.0)
    return reach * (1.0 - (1.0 - u) ** 2)


def _smooth(x: float) -> float:
    x = min(max(x, 0.0), 1.0)
    return x * x * (3.0 - 2.0 * x)


def _pieces(points: np.ndarray) -> np.ndarray:
    """The path with each segment cut into equal pieces no longer than LANCE_PIECE, so a long
    straight run can fade along its length. The path's own points all stay."""
    step = points[1:] - points[:-1]
    count = np.maximum(np.ceil(np.hypot(step[:, 0], step[:, 1]) / LANCE_PIECE).astype(int), 1)
    first = np.repeat(np.arange(len(step)), count)
    share = (np.arange(int(count.sum())) - np.repeat(np.cumsum(count) - count, count)) / np.repeat(count, count)
    return np.concatenate([points[first] + step[first] * share[:, None], points[-1:]])


def lance_rows(points: np.ndarray, status: str, left: float, time: float) -> np.ndarray:
    """The lance's rows: its body's ribbon, its core's over it, the spark on the nose, and where
    it falls in (any status but lance.ENDS) a flare's heart and ring. points: the path from the
    nose, (n, 2); left: the seconds it still has (World.lance_left); time: for the flare's beat."""
    points = np.asarray(points, dtype=float).reshape(-1, 2)
    if len(points) < 2:
        return scene.rows(0)
    life = min(max(left / lance.TIME, 0.0), 1.0)                  # 1 as it fires, 0 as it goes out
    live = _smooth(life / LANCE_OUT)
    wide = (LANCE_THIN + (1.0 - LANCE_THIN) * live) * (1.0 + LANCE_SWELL * _smooth((life - (1.0 - LANCE_IN)) / LANCE_IN))
    path = _pieces(points)
    step = path[1:] - path[:-1]
    along = np.cumsum(np.hypot(step[:, 0], step[:, 1]))
    total = float(along[-1])
    falls = status != lance.ENDS
    if falls or total < 1e-6:
        fall = np.ones(len(step), dtype=np.float32)
    else:                                                         # each piece by its middle: dark at the very end
        middle = along - 0.5 * np.hypot(step[:, 0], step[:, 1])
        fall = np.clip((total - middle) / (LANCE_FADE * total), 0.0, 1.0).astype(np.float32)
    lit = fall * np.float32(live)
    parts = []
    for half, colour, (glow, glow_r) in ((LANCE_BODY_HALF, LANCE_BODY, LANCE_BODY_GLOW),
                                         (LANCE_CORE_HALF, LANCE_CORE, LANCE_CORE_GLOW)):
        layer = scene.ribbon(path, half * wide, np.asarray(colour, dtype=np.float32) * lit[:, None], glow, glow_r)
        layer[:, 10] *= lit
        parts.append(layer)
    x, z = (float(v) for v in path[0])
    radius, glow, glow_r = MUZZLE
    parts.append(scene.one(x, z, radius * wide, radius * wide, 0.0, scene.CIRCLE,
                           tuple(c * live for c in LANCE_CORE), 0.0, glow * live, glow_r))
    if falls:
        x, z = (float(v) for v in path[-1])
        radius, glow, glow_r = FLARE
        parts.append(scene.one(x, z, radius, radius, 0.0, scene.CIRCLE, tuple(c * live for c in LANCE_CORE), 0.0,
                               glow * live, glow_r))
        ring, thick = FLARE_RING
        beats, depth = FLARE_BEAT
        beat = 1.0 - depth * (0.5 - 0.5 * float(np.sin(time * beats * 2.0 * np.pi)))
        parts.append(scene.one(x, z, ring * beat, thick, 0.0, scene.RING, tuple(c * live for c in LANCE_BODY), 0.0,
                               FLARE_RING_GLOW[0] * live, FLARE_RING_GLOW[1]))
    return np.concatenate(parts)


def pulse_rows(x: float, z: float, age: float, reach: float) -> np.ndarray:
    """The pulse's rows age seconds after it burst at (x, z): the wake, the ring over it and,
    for the first BURST share of RING_TIME, the flash at the ship. Nothing before the burst or
    from RING_TIME on."""
    u = age / RING_TIME
    if not 0.0 <= u < 1.0:
        return scene.rows(0)
    front = ring_radius(age, reach)
    fade = (1.0 - u) ** RING_FADE
    thick = RING_THICK * (1.0 - 0.5 * u)
    behind, soft, dim = WAKE
    parts = [scene.one(x, z, front - min(behind, 0.5 * front), soft, 0.0, scene.RING,
                       tuple(c * dim * fade for c in scene.SHIP_COLOUR), 0.0, WAKE_GLOW[0] * fade, WAKE_GLOW[1]),
             scene.one(x, z, max(front, thick), thick, 0.0, scene.RING,
                       tuple(c * fade for c in scene.SHIP_COLOUR), 0.0, RING_GLOW[0] * fade, RING_GLOW[1])]
    radius, glow, glow_r, lasts = BURST
    if u < lasts:
        flash = (1.0 - u / lasts) ** 2
        parts.append(scene.one(x, z, radius, radius, 0.0, scene.CIRCLE,
                               tuple(c * BURST_DIM * flash for c in scene.SHIP_COLOUR), 0.0, glow * flash, glow_r))
    return np.concatenate(parts)


def rows(world, alpha: float, time: float) -> np.ndarray:
    """The weapons' sprite rows for this frame. time: the world's time as the frame shows it
    (World.time blended on by alpha), which the ring's age is counted in. Nothing without a live
    lance or a recent pulse."""
    parts = []
    if len(world.lance_points) > 1:
        parts.append(lance_rows(world.lance_points, world.lance_status, world.lance_left, time))
    if world.pulse_at is not None:
        x, z, at = world.pulse_at
        parts.append(pulse_rows(x, z, time - at, pulse.reach(world.boons)))
    return np.concatenate(parts) if parts else scene.rows(0)
