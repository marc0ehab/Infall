"""The player's ship styles: five looks for the same ship. Looks only: every style has the same
hitbox (a circle of Tuning.ship_radius = 1 u) and the same handling, so no style is easier.

A style is a list of parts. Each part is one sprite on the play plane, drawn in order (later
parts on top): a shape from shaders/ships.glsl (the sprite's shape id is SHIP_PART + part.shape),
placed in the ship's own frame, with its own size, colour and glow. draw() turns a style into
sprite rows (the layout in scene.py). Each hull is one part drawn whole in ships.glsl,
centred on the ship, and its outline there is in fractions of the part's size, so hl and hw
here stretch it.

The ship's own frame: x forward (where the ship aims), y to its right, in world units at
scale 1. Every part stays within 1.7 u of the centre (its centre's distance plus its larger
half size), so that no style looks bigger or smaller than it plays.
"""
from __future__ import annotations

import dataclasses
import math
from dataclasses import dataclass

import numpy as np

from .plane import INSTANCE_FLOATS

SHIP_PART = 16                  # the first sprite shape id for ship parts (ships.glsl must match)
# The parts ships.glsl draws. Each name has a `const int PART_<name>` there with the same number.
PART_NAMES = ("KESTREL_HULL", "MANTA_HULL", "LANCE_HULL", "LANCE_FINS", "HALO_HULL", "CORSAIR_HULL",
              "ELLIPSE", "KITE", "CAPSULE")
(KESTREL_HULL, MANTA_HULL, LANCE_HULL, LANCE_FINS, HALO_HULL, CORSAIR_HULL,
 ELLIPSE, KITE, CAPSULE) = range(len(PART_NAMES))
CIRCLE = 0                      # sprite.frag's plain circle, for the engine glows

ENGINE_R = 0.3                  # an engine glow's radius (u, at scale 1)
ENGINE_IDLE = 0.55              # its brightness at idle, times the trail colour; thrust adds to it
ENGINE_GROW = 0.15              # how much larger it grows per unit of thrust (it stays round: an
                                # ellipse's halo would be cut off at the ends of its quad)
ENGINE_HALO = (0.8, 0.6)        # its halo: strength, radius (u)
HULL_HALO = (0.4, 0.9)          # every hull's halo: strength, radius (u), as the original ship


@dataclass(frozen=True)
class Part:
    shape: int                                  # which part of ships.glsl
    x: float = 0.0                              # centre in the ship's frame (u): forward...
    y: float = 0.0                              # ...and to the right
    hl: float = 1.0                             # half length, along the part's own forward
    hw: float = 1.0                             # half width
    angle: float = 0.0                          # the part's heading in the ship's frame (radians)
    rgb: tuple[float, float, float] = (1.0, 1.0, 1.0)   # linear; above 1 glows
    opacity: float = 1.0                        # 0: light only (adds); 1: covers what lies beneath
    glow: float = 0.0                           # halo strength
    glow_r: float = 0.0                         # halo radius (u)
    mirror: bool = False                        # also draw a copy mirrored across the centre line


@dataclass(frozen=True)
class ShipStyle:
    key: str                                    # stable id (menus, saved choices)
    name: str                                   # what the hangar shows
    blurb: str                                  # one line under the name in the hangar
    parts: tuple[Part, ...]
    engines: tuple[tuple[float, float], ...]    # engine nozzles (x, y) in the ship's frame
    trail: tuple[float, float, float]           # exhaust and trail colour (linear)
    marker: tuple[float, float, float]          # the aim marker's colour (linear)


def _hull(shape: int, hl: float, hw: float, rgb: tuple[float, float, float]) -> Part:
    return Part(shape, hl=hl, hw=hw, rgb=rgb, glow=HULL_HALO[0], glow_r=HULL_HALO[1])


# Sizes are in u and colours linear. Each style is tuned to about the original ship's area and
# brightness, measured on tools/ship_sheet.py's sheet.
KESTREL = ShipStyle(
    "kestrel", "KESTREL", "The classic arrowhead, sharpened.",
    parts=(_hull(KESTREL_HULL, 1.6, 1.15, (1.3, 1.75, 2.2)),
           Part(KITE, x=0.42, hl=0.42, hw=0.14, rgb=(2.3, 2.8, 3.2))),            # the canopy
    engines=((-0.95, 0.0),), trail=(0.45, 1.3, 3.0), marker=(1.2, 2.2, 3.0))
MANTA = ShipStyle(
    "manta", "MANTA", "A wide ray with swept, curved wings.",
    parts=(_hull(MANTA_HULL, 1.25, 1.55, (0.3, 1.95, 1.7)),
           Part(KITE, x=0.1, hl=0.95, hw=0.26, rgb=(2.6, 1.85, 0.45))),           # the gold spine
    engines=((-0.55, -0.42), (-0.55, 0.42)), trail=(0.3, 2.4, 1.8), marker=(2.6, 2.0, 0.6))
LANCE = ShipStyle(
    "lance", "LANCE", "A long needle with forward-swept fins.",
    parts=(Part(LANCE_FINS, x=-0.35, hl=1.1, hw=1.3, rgb=(3.0, 0.05, 0.16)),
           _hull(LANCE_HULL, 1.65, 0.32, (2.1, 2.15, 2.35))),
    # a white-hot exhaust: a crimson one, alone behind the thin tail, looked like an enemy slug
    engines=((-1.4, 0.0),), trail=(2.8, 1.8, 1.9), marker=(2.6, 2.6, 2.8))
HALO = ShipStyle(
    "halo", "HALO", "A disc in a bright ring, with a pointed prow.",
    parts=(_hull(HALO_HULL, 1.3, 1.3, (1.55, 0.85, 2.8)),
           Part(KITE, x=0.6, hl=0.45, hw=0.2, rgb=(2.6, 2.3, 3.2)),                # the pointer to the prow
           Part(ELLIPSE, hl=0.3, hw=0.3, rgb=(3.0, 2.3, 3.3))),                    # the core
    engines=((-1.05, -0.3), (-1.05, 0.3)), trail=(1.6, 0.6, 3.2), marker=(2.2, 1.3, 3.2))
CORSAIR = ShipStyle(
    "corsair", "CORSAIR", "Twin forked hulls, joined at the stern.",
    parts=(_hull(CORSAIR_HULL, 1.55, 0.9, (2.0, 1.05, 0.22)),
           # the stripes; glow_r with no glow only pads the quad, so their long edges are smoothed
           Part(CAPSULE, x=0.3, y=0.59, hl=0.85, hw=0.07, rgb=(3.0, 2.6, 1.5), glow_r=0.05, mirror=True),
           Part(KITE, x=-0.62, hl=0.32, hw=0.18, rgb=(3.2, 3.0, 2.2))),                       # the cockpit
    engines=((-1.15, -0.5), (-1.15, 0.5)), trail=(3.0, 1.4, 0.3), marker=(3.0, 2.4, 1.0))

STYLES = (KESTREL, MANTA, LANCE, HALO, CORSAIR)     # the hangar's order
DEFAULT = KESTREL


def by_key(key: str) -> ShipStyle:
    """The style with this key; an unknown key gives the default."""
    for style in STYLES:
        if style.key == key:
            return style
    return DEFAULT


def _placed(parts: tuple[Part, ...]) -> list[Part]:
    """The parts with each mirrored one followed by its copy across the centre line. The copy is
    moved and turned, not reflected, so mirror only parts that are symmetric themselves."""
    out = []
    for p in parts:
        out.append(p)
        if p.mirror:
            out.append(dataclasses.replace(p, y=-p.y, angle=-p.angle, mirror=False))
    return out


def draw(style: ShipStyle, x: float, z: float, angle: float, scale: float = 1.0, opacity: float = 1.0,
         thrust: float = 0.0) -> np.ndarray:
    """Sprite rows (scene.py's layout, with no stretch) for the ship at (x, z) heading `angle` (radians; 0 = +x, pi/2 = +z).

    scale enlarges it (the hangar shows it big). opacity multiplies every part's opacity (the
    blink while the ship can't be hurt). thrust (0 idle, 1 full, more for boost) brightens and
    enlarges the engine glows, which are drawn first, under the hull."""
    parts = _placed(style.parts)
    c, s = math.cos(angle), math.sin(angle)
    n_eng = len(style.engines)
    out = np.zeros((n_eng + len(parts), INSTANCE_FLOATS), dtype=np.float32)
    push = max(0.0, thrust)
    bright = ENGINE_IDLE + push
    r = ENGINE_R * (1.0 + ENGINE_GROW * push)
    for i, (ex, ey) in enumerate(style.engines):
        ex -= r - ENGINE_R                      # it grows backwards, out of the nozzle
        out[i, :12] = (x + (ex * c - ey * s) * scale, z + (ex * s + ey * c) * scale, r * scale, r * scale,
                  angle, CIRCLE, *(np.asarray(style.trail) * bright), 0.0, ENGINE_HALO[0], ENGINE_HALO[1] * scale)
    for i, p in enumerate(parts, start=n_eng):
        out[i, :12] = (x + (p.x * c - p.y * s) * scale, z + (p.x * s + p.y * c) * scale, p.hl * scale, p.hw * scale,
                  angle + p.angle, SHIP_PART + p.shape, *p.rgb, p.opacity * opacity, p.glow, p.glow_r * scale)
    return out
