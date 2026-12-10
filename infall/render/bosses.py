"""What the bosses show beyond their bodies (the body's dark band is scene.ENEMY_LOOK).

While an Orbiter holds an orbit, two rings lie on the plane around the hole: the orbit it holds
(R*, cyan, the player's colour) and the innermost stable orbit (3 r_s, gold). Each ring is a
dark lane with a bright stroke in it. The disk is orange and white, and a bare gold stroke
there tone-maps to white; the lane is what keeps the line readable, the same idea as
scene.warning_backing. A bar from the ship down to the gold line shortens as hits knock R* in.

The ship itself is drawn here, on top of that dark band: a gold rim, four pods, and engine
flames at the rear. The flames lengthen as the orbit nears the line, because the engines' grip
fades there (sim.bosses.FADE) and the same error costs more throttle. When the engines give out
the flames go and a streak runs in toward the hole, so the fall reads as a fall.

The Giant (sector 4's boss) is a dark hull ringed with gold plates, its armour, which the tides
tear off one by one (sim.bosses keeps which are left, by their places round its heading). The
hull is drawn stretched along the tide's line and squeezed across it, by how hard the tide pulls
there, so it visibly strains near periapsis and relaxes out at apoapsis. Where the tide is strong
enough to tear (sim.bosses.TEAR_AT), a red streak pulls off each end of that line, longer the
harder it pulls, and as strain builds toward the next tear the plate nearest each end heats from
gold to red. Where a plate has gone, the core's light shows through the gap, and the core itself
grows and heats as more are torn, so a bare Giant is a dark husk round a bright target. A hit
flashes the hull's edge, and the core by the share that got through.
Beneath the enemies lie the rings inside which the tides tear it, round the hole and round the
companion: a dark lane with a thin gold line.

The Shade (sector 3's boss) is a small hole of its own: a black body (scene.ENEMY_LOOK) with the
pulsar's violet at its edge, on a dark stage that cuts it out of the bright disk. All of it is
drawn above the enemies, since the beam's opaque lane and its rays lie above under_rows.
- Its shield is a ring of gold plates at the radius shots strike it (gold: the bosses' colour, and
  the one hue neither the beam's violet nor the lane's cyan marks have). Whole, a thin gold line
  seals the plates into one ring. As it tires (sim.bosses.shade_shield) the seal goes, plates drop
  out one by one, scattered round the ring, and the ones left thin and dim. A shot it holds
  flashes the plates white, and a ripple leaves the ring.
- Bared (shade_bared), the plates are gone and the body is open and burning: a white-hot core,
  flames flickering off it, its violet edge gone red. Round it runs its window (shade_bare_left):
  one pale segment for each second left, the last one shortening, and under SHADE_HURRY s they
  blink red while the plates, blinking with them, close back in from outside. A shot that hurts it flashes the core.
Everything it shows comes from those three functions and the Pool's pos and flash.

scene.build draws under_rows beneath the enemies and over_rows above them. Rows are the sprites
scene.one builds; nothing here touches the shaders. The tides stretch the Orbiter's and the Shade's
bodies as they do every body near a hole (tides.py); the Giant's hull keeps its own strain, above.
"""
from __future__ import annotations

import math

import numpy as np

from ..sim import bosses as sim_bosses
from ..sim import gravity
from ..sim.gravity import ISCO
from ..sim.kinds import GIANT, ORBITER, SHADE
from ..sim.world import World
from . import scene, tides
from .beam import BEAM_COLOUR

# Colours stay near 1 where they must stay gold after the tone map. Brighter than that, on the
# disk, they clip toward white. Glow is only wide enough to sit inside the dark lane under it.
ORBIT_INK = (0.0, 0.0, 0.0)
# Channels stay at or under 1. Above that the tone map pulls gold toward white on the disk.
ORBIT_COLOUR = (0.30, 0.82, 1.05)     # the orbit it holds: the player's cyan
LINE_COLOUR = (1.00, 0.50, 0.10)      # the innermost stable orbit, in its dark lane
HULL_COLOUR = (0.95, 0.46, 0.08)      # the rim, sat on the body's black disk
POD_COLOUR = (0.82, 0.36, 0.06)
ENGINE_COLOUR = (0.22, 0.72, 1.00)    # exhaust, distinct from the gold hull
FALL_COLOUR = (1.00, 0.40, 0.08)
SLUG_COLOUR = (1.45, 0.28, 0.72)      # the warning tick before a slug, the slug's own hue
LANE = 0.84                           # opacity of a dark lane; it covers the disk, then the stroke adds light
RIM = 2.45                            # u, the gold rim's radius (the dark band in ENEMY_LOOK matches it)
TELEGRAPH = 0.42                      # s: the tick shows for the last part of the reload
# The Giant. Its hull covers the body's dark disk (scene.ENEMY_LOOK) even at full squeeze.
HULK = 4.0                            # u: the hull's radius at rest, the body's
HULL_INK = (0.016, 0.012, 0.009)      # the hull: dark, so the plates and the core's light read on the disk
HULL_EDGE = (0.55, 0.34, 0.11)        # a bronze edge round it (a slightly bigger ellipse beneath)
EDGE = 0.2                            # u: that edge's width
STRETCH = 0.3                         # at full tide the hull is this much longer along the tide's line...
SQUEEZE = 0.15                        # ...and this much narrower across it
TIDE_FULL = 10.0                      # 1/s^2: the tide that stretches it fully (its lowest periapsis's)
PULL = (0.5, 2.2)                     # u: the streaks off the ends of the tide's line, as it starts tearing and at full tide
PLATE_COLOUR = HULL_COLOUR            # gold, the bosses' colour (the Orbiter's rim): a plate of armour
HOT_PLATE = (1.0, 0.16, 0.04)         # a plate at the tide's ends just before the next tear: red, kept
                                      # under 1, which would tone-map it to white on the disk
EDGE_FLASH = (2.0, 1.6, 1.1)          # the hull's edge when a shot strikes it (the plates keep their gold)
HIT_FLASH = 0.08                      # s: the hit flash World gives an enemy (Pool.flash)
STREAK_COLOUR = (2.2, 0.45, 0.10)     # the tide's pull off the ends of its line: thin, so let it glow
PLATE = (0.8, 0.42)                   # u: a plate's half length along the hull and half width across
PLATE_AT = 0.86                       # a plate's centre, as a share of the hull's radius there
CORE_COLOUR = (1.5, 0.5, 0.15)        # the core, at full heat once it is bare
CORE = 1.7                            # u: the core's radius once bare
CORE_FLASH = (2.0, 1.7, 1.4)          # the core when a shot reaches it, by the share that got through
SEAM_COLOUR = (1.2, 0.42, 0.10)       # the core's light through the gap a torn plate leaves
TIDE_LINE = (0.80, 0.50, 0.12)        # the rings inside which the tides tear it
TIDE_LANE = 0.5                       # opacity of their dark lane, lighter than the Orbiter's
# The Shade (09-12-2026; every number is a proposal the user judges in play).
SHADE_BODY = 1.62                     # u: its black body's radius (scene.ENEMY_LOOK[SHADE] matches it)
SHADE_EDGE = tuple(0.6 * c for c in BEAM_COLOUR)   # the violet at its edge: the pulsar's beam's, dimmed
                                      # until the bloom of it no longer greys the black inside
SHADE_STAGE = ((2.0, 0.7, 1.0), (3.05, 0.5, 0.7))   # the dark stage: rings of (radius, half width, opacity).
                                      # Even an opaque one is only dark grey on the disk's brightest part
SHADE_HEART = (1.5, (0.004, 0.003, 0.008))   # u, colour: the black drawn back over the edge's inward glow
SHIELD_R = 2.2                        # u: the shield's ring, just outside where shots strike it (1.8 u)
SHIELD_PLATES = 8                     # plates round it
SHIELD_ORDER = (0, 4, 2, 6, 1, 5, 3, 7)   # the order they drop out in as it tires: scattered, so it reads as broken
SHIELD_FILL = 0.74                    # of its share of the ring that a plate covers
SHIELD_WIDE = (0.13, 0.22)            # u: a plate's half width, nearly spent and whole
SHIELD_DIM = 0.55                     # a nearly spent shield's plates, as a share of a whole one's brightness
SHIELD_SPIN = 0.5                     # radians a second the ring turns
SHIELD_FLASH = (2.4, 2.0, 1.4)        # the plates when a shot strikes the shield and it holds
SHIELD_RIPPLE = 0.7                   # u: how far the ripple of a held shot runs out from the ring
SHADE_CORE = 1.2                      # u: the open body's burning core
CORE_HOT = (1.9, 0.85, 0.25)          # the core: yellow-hot, so a hit's white shows on it
CORE_HIT = (4.0, 4.0, 4.0)            # the core when a shot hurts it
BURNT_EDGE = (1.3, 0.22, 0.10)        # its edge while bared: the violet gone red
FLAMES = 7                            # flames off the open body
FLAME_COLOUR = (2.2, 0.62, 0.12)
FLAME = (0.6, 1.5)                    # u: a flame's length, at its shortest and longest
WINDOW_R = 2.9                        # u: the ring its bare window is drawn on
WINDOW_STEP = math.radians(40.0)      # one second of the window, as an arc of that ring
WINDOW_MOST = 9                       # segments at most (a longer window shows nine until it is under 9 s)
WINDOW_FILL = 0.8                     # of its arc that a whole segment covers
WINDOW_WIDE = 0.16                    # u: a segment's half width
WINDOW_COLOUR = (1.7, 1.55, 1.25)     # the seconds left: pale, the colour of nothing else round it
HURRY_COLOUR = (2.2, 0.20, 0.10)      # ...and red, blinking, at the end
SHADE_HURRY = 1.5                     # s of window left: the segments blink and the plates start closing in
HURRY_BLINK = 5.0                     # blinks a second
CLOSING = 1.3                         # u outside the shield's ring that the plates close in from


def _lane(x: float, z: float, radius_u: float, half: float) -> np.ndarray:
    """A dark ring centred at (x, z): the lane a bright stroke sits in, so it reads on the disk."""
    return scene.one(x, z, radius_u, half, 0.0, scene.RING, ORBIT_INK, LANE, 0.0, 0.0)


def _stroke(radius_u: float, half: float, rgb) -> np.ndarray:
    return scene.one(0.0, 0.0, radius_u, half, 0.0, scene.RING, rgb, 0.0, 0.35, 0.18)


def under_rows(world: World, alpha: float, time: float) -> np.ndarray:
    """The Orbiter's orbit, line and bar, and the rings inside which the tides tear the Giant."""
    parts = [p for p in (_orbiter_under(world, alpha), _giant_under(world, alpha)) if len(p)]
    return np.concatenate(parts) if parts else scene.rows(0)


def _giant_under(world: World, alpha: float) -> np.ndarray:
    """While a Giant lives: round the hole, and round the companion while it is in, the ring
    inside which that hole's own tide passes sim.bosses.TEAR_AT and tears plates off."""
    pool = world.enemies
    idx = pool.live()
    if not np.any(pool.kind[idx] == GIANT):
        return scene.rows(0)
    rings = [(0.0, 0.0, world.rs + (2.0 * world.gm / sim_bosses.TEAR_AT) ** (1.0 / 3.0))]
    second = world.second
    seen = scene.companion_at(world, alpha)          # where the lens draws it this frame
    if second is not None and seen is not None:
        reach = second.rs + (2.0 * world.gm * second.share / sim_bosses.TEAR_AT) ** (1.0 / 3.0)
        rings.append((seen[0], seen[1], reach))
    out = []
    for x, z, reach in rings:
        out.append(scene.one(x, z, reach, 0.5, 0.0, scene.RING, ORBIT_INK, TIDE_LANE, 0.0, 0.0))
        out.append(scene.one(x, z, reach, 0.09, 0.0, scene.RING, TIDE_LINE, 0.0, 0.35, 0.18))
    return np.concatenate(out)


def _orbiter_under(world: World, alpha: float) -> np.ndarray:
    """The orbit, the line it has to be knocked below, and the bar of distance left between them."""
    pool = world.enemies
    idx = pool.live()
    idx = idx[pool.kind[idx] == ORBITER]
    if idx.size == 0:
        return scene.rows(0)
    line = ISCO * world.rs
    out = [_lane(0.0, 0.0, line, 1.15), _stroke(line, 0.22, LINE_COLOUR)]
    # Four gold studs, large enough to read at 720p, so the lane is a marked line.
    for turn in (0.0, 0.5 * math.pi, math.pi, 1.5 * math.pi):
        out.append(scene.one(math.cos(turn) * line, math.sin(turn) * line, 0.62, 0.62, turn,
                             scene.DIAMOND, LINE_COLOUR, 1.0, 0.0, 0.0))
    pos, _ = scene.blended(pool, idx, alpha)
    for n, k in enumerate(idx):
        if pool.state[k] != sim_bosses.ORBITER_HOLD:
            continue
        orbit = float(pool.aux[k, 0])
        out.append(_lane(0.0, 0.0, orbit, 0.62))
        out.append(_stroke(orbit, 0.14, ORBIT_COLOUR))
        # The bar only once it is in on its orbit. During the arrival R* is out by the wall,
        # and a bar that long would read as a weapon.
        if orbit <= sim_bosses.R0 + 1.0 and orbit > line + 0.35:
            x, z = float(pos[n, 0]), float(pos[n, 1])
            ang = math.atan2(z, x)
            span = orbit - line
            mid = line + 0.5 * span
            thick = 0.16
            out.append(scene.one(math.cos(ang) * mid, math.sin(ang) * mid, 0.5 * span + 0.34, 0.34,
                                 ang, scene.CAPSULE, ORBIT_INK, 0.78, 0.0, 0.0))
            out.append(scene.one(math.cos(ang) * mid, math.sin(ang) * mid, 0.5 * span + thick, thick,
                                 ang, scene.CAPSULE, ORBIT_COLOUR, 0.0, 0.45, 0.28))
    return np.concatenate(out)


def _effort(r: float, orbit: float, rs: float) -> float:
    """How hard the engines are working: idle at a high orbit, open as the well shallows, and
    longer still when the body is off the orbit it is trying to hold."""
    grip = float(np.clip((orbit - ISCO * rs) / sim_bosses.FADE, 0.0, 1.0))
    return float(np.clip(0.22 + 0.95 * (1.0 - grip) + abs(r - orbit) / (0.65 + 1.5 * grip), 0.0, 1.0))


def over_rows(world: World, alpha: float, time: float) -> np.ndarray:
    """The Orbiter's ring ship, the Giant's hull, plates and core, and the Shade."""
    parts = [p for p in (_orbiter_rows(world, alpha, time), _giant_rows(world, alpha),
                         _shade_rows(world, alpha, time)) if len(p)]
    return np.concatenate(parts) if parts else scene.rows(0)


def _shade_rows(world: World, alpha: float, time: float) -> np.ndarray:
    """Each Shade, from its shield (sim.bosses' three functions), where it is and its hit flash."""
    pool = world.enemies
    idx = pool.live()
    idx = idx[pool.kind[idx] == SHADE]
    if idx.size == 0:
        return scene.rows(0)
    pos, _ = scene.blended(pool, idx, alpha)
    shield = sim_bosses.shade_shield(pool, idx)
    bared = sim_bosses.shade_bared(pool, idx)
    left = sim_bosses.shade_bare_left(pool, idx)
    # The tides strain each as one body (tides.py): its stage, shield and window with it, round its centre.
    hole = tides.of(world)
    return np.concatenate([tides.stretch_body(shade_rows(float(pos[n, 0]), float(pos[n, 1]), float(shield[n]),
                                                         bool(bared[n]), float(left[n]), float(pool.flash[k]), time),
                                              (float(pos[n, 0]), float(pos[n, 1])), *hole)
                           for n, k in enumerate(idx)])


def _arc(x: float, z: float, radius_u: float, at: float, half_arc: float, half_wide: float, rgb,
         glow: float = 0.0, glow_r: float = 0.0) -> np.ndarray:
    """A piece of a ring round (x, z): a capsule along the ring at the angle at, reaching half_arc
    radians either side of it."""
    half_long = radius_u * math.tan(half_arc) + half_wide
    return scene.one(x + math.cos(at) * radius_u, z + math.sin(at) * radius_u, half_long, half_wide,
                     at + 0.5 * math.pi, scene.CAPSULE, rgb, 0.0, glow, glow_r)


def _plates(shield: float) -> int:
    """How many of the shield's plates are on: all of them whole, one at least while any is left."""
    if shield <= 0.0:
        return 0
    return max(1, min(SHIELD_PLATES, math.ceil(shield * SHIELD_PLATES - 1e-6)))


def shade_rows(x: float, z: float, shield: float, bared: bool, bare_left: float, flash: float,
               time: float) -> np.ndarray:
    """One Shade at (x, z), drawn over its black body. shield, bared and bare_left are
    sim.bosses.shade_shield, shade_bared and shade_bare_left for it, flash its Pool.flash, and time
    the world's clock, which turns the shield and flickers the flames (so a pause holds them)."""
    out = []
    for radius_u, half, opacity in reversed(SHADE_STAGE):       # the dark stage, its soft outer ring first
        out.append(scene.one(x, z, radius_u, half, 0.0, scene.RING, ORBIT_INK, opacity))
    pulse = min(max(flash, 0.0) / HIT_FLASH, 1.0)
    spin = SHIELD_SPIN * time
    share = math.pi / SHIELD_PLATES                              # half a plate's share of the ring
    if not bared:
        out.append(scene.one(x, z, SHADE_BODY, 0.14, 0.0, scene.RING, SHADE_EDGE, 0.0, 0.3, 0.3))
        out.append(scene.one(x, z, SHADE_HEART[0], SHADE_HEART[0], 0.0, scene.CIRCLE, SHADE_HEART[1], 1.0))
        on = _plates(shield)
        worn = min(max(shield, 0.0), 1.0)
        wide = SHIELD_WIDE[0] + (SHIELD_WIDE[1] - SHIELD_WIDE[0]) * worn
        gold = tuple(c * (SHIELD_DIM + (1.0 - SHIELD_DIM) * worn) for c in PLATE_COLOUR)
        rgb = tuple(g + (f - g) * pulse for g, f in zip(gold, SHIELD_FLASH))
        if on == SHIELD_PLATES and shield >= 1.0:                # whole: one sealed ring
            out.append(scene.one(x, z, SHIELD_R, 0.06, 0.0, scene.RING, rgb, 0.0, 0.2, 0.25))
        for j in SHIELD_ORDER[SHIELD_PLATES - on:]:
            out.append(_arc(x, z, SHIELD_R, spin + 2.0 * share * j, SHIELD_FILL * share, wide, rgb,
                            0.3 + 0.4 * pulse, 0.35))
        if pulse > 0.0:                                          # it held: a ripple runs out from the ring
            out.append(scene.one(x, z, SHIELD_R + SHIELD_RIPPLE * (1.0 - pulse), 0.06, 0.0, scene.RING,
                                 tuple(c * pulse for c in SHIELD_FLASH), 0.0, 0.3, 0.3))
        return np.concatenate(out)

    # Bared: the body open and burning, and its window running down round it.
    flicker = 0.88 + 0.12 * math.sin(time * 37.0)
    out.append(scene.one(x, z, SHADE_BODY, 0.12, 0.0, scene.RING, BURNT_EDGE, 0.0, 0.4, 0.45))
    for j in range(FLAMES):
        at = 2.0 * math.pi * j / FLAMES + 0.35 * math.sin(time * 2.3 + 1.7 * j)
        lick = 0.5 + 0.5 * math.sin(time * (9.0 + 1.3 * j) + 2.4 * j)
        length = FLAME[0] + (FLAME[1] - FLAME[0]) * lick
        mid = SHADE_CORE - 0.1 + 0.5 * length
        out.append(scene.one(x + math.cos(at) * mid, z + math.sin(at) * mid, 0.5 * length + 0.17, 0.17, at,
                             scene.CAPSULE, tuple(c * (0.65 + 0.35 * lick) for c in FLAME_COLOUR), 0.0, 0.35, 0.3))
    core = tuple((c * flicker) + (h - c * flicker) * pulse for c, h in zip(CORE_HOT, CORE_HIT))
    out.append(scene.one(x, z, SHADE_CORE + 0.2 * pulse, SHADE_CORE + 0.2 * pulse, 0.0, scene.CIRCLE, core,
                         1.0, 0.4 + 0.5 * pulse, 0.6))
    hurry = bare_left < SHADE_HURRY
    lit = not hurry or math.sin(time * HURRY_BLINK * 2.0 * math.pi) >= 0.0
    rgb = (HURRY_COLOUR if lit else tuple(0.3 * c for c in HURRY_COLOUR)) if hurry else WINDOW_COLOUR
    shown = min(max(bare_left, 0.0), float(WINDOW_MOST))
    whole = WINDOW_R * math.tan(0.5 * WINDOW_STEP * WINDOW_FILL) + WINDOW_WIDE   # a whole segment's half length, ends and all
    for j in range(math.ceil(shown)):                            # a segment a second, from the top, the last one shortening
        part = min(shown - j, 1.0)
        at = -0.5 * math.pi + WINDOW_STEP * (j + 0.5 * part + 0.5 * (1.0 - WINDOW_FILL))
        half_long = part * whole                                 # to nothing, its round ends and glow with it, so no
        wide = min(WINDOW_WIDE, half_long)                       # dot is left to blink out as each second ends
        out.append(scene.one(x + math.cos(at) * WINDOW_R, z + math.sin(at) * WINDOW_R, half_long, wide,
                             at + 0.5 * math.pi, scene.CAPSULE, rgb, 0.0, 0.35 * wide / WINDOW_WIDE, 0.35))
    if hurry:                                                    # the window closing: the plates come back in
        near = min(max(bare_left / SHADE_HURRY, 0.0), 1.0)
        back = tuple(c * (0.25 + 0.75 * (1.0 - near)) * (1.0 if lit else 0.45) for c in PLATE_COLOUR)
        for j in range(SHIELD_PLATES):
            out.append(_arc(x, z, SHIELD_R + CLOSING * near, spin + 2.0 * share * j, SHIELD_FILL * share,
                            SHIELD_WIDE[0], back))
    return np.concatenate(out)


def _giant_rows(world: World, alpha: float) -> np.ndarray:
    """Each Giant: its hull stretched along the tide's line, the plates of armour still on it (the
    ones at the line's ends heating as the strain nears the next tear), the core's light through
    the gaps the torn ones left, and the core, wider and hotter the more is torn away."""
    pool = world.enemies
    idx = pool.live()
    idx = idx[pool.kind[idx] == GIANT]
    if idx.size == 0:
        return scene.rows(0)
    pos, heading = scene.blended(pool, idx, alpha)
    stretch, axis = gravity.tide(pos, world.rs, world.gm, world.second)
    bared = sim_bosses.giant_bared(pool, idx)
    share = sim_bosses.giant_share(pool, idx)
    out = []
    for n, k in enumerate(idx):
        x, z = float(pos[n, 0]), float(pos[n, 1])
        line = math.atan2(float(axis[n, 1]), float(axis[n, 0]))
        pull = min(float(stretch[n]) / TIDE_FULL, 1.0)
        half_long, half_wide = HULK * (1.0 + STRETCH * pull), HULK * (1.0 - SQUEEZE * pull)
        # A hit flashes its edge, fading as World's flash runs out (so steady fire flickers), and
        # its core by the share that got through; the plates keep their gold and their heat.
        pulse = min(float(pool.flash[k]) / HIT_FLASH, 1.0)
        edge = tuple(e + (f - e) * pulse for e, f in zip(HULL_EDGE, EDGE_FLASH))
        out.append(scene.one(x, z, half_long + EDGE, half_wide + EDGE, line, scene.CIRCLE, edge, 1.0))
        out.append(scene.one(x, z, half_long, half_wide, line, scene.CIRCLE, HULL_INK, 1.0))
        tearing = (float(stretch[n]) - sim_bosses.TEAR_AT) / (TIDE_FULL - sim_bosses.TEAR_AT)
        if tearing > 0.0:
            # Where the tide is tearing it: a streak off each end of the line, pulling outward.
            tearing = min(tearing, 1.0)
            length = PULL[0] + (PULL[1] - PULL[0]) * tearing
            for sign in (1.0, -1.0):
                d = half_long + EDGE + 0.35 + 0.5 * length
                sx, sz = x + sign * d * math.cos(line), z + sign * d * math.sin(line)
                out.append(scene.one(sx, sz, 0.5 * length + 0.24, 0.24, line, scene.CAPSULE, ORBIT_INK, 0.6, 0.0, 0.0))
                out.append(scene.one(sx, sz, 0.5 * length + 0.1, 0.1, line, scene.CAPSULE,
                                     tuple(v * (0.5 + 0.5 * tearing) for v in STREAK_COLOUR), 0.0, 0.3, 0.25))
        b = float(bared[n])
        on = _plates_on(int(pool.state[k]), float(pool.aux[k, 0]))
        heat = min(float(pool.aux[k, 1]) / sim_bosses.TEAR_STRAIN, 1.0) ** 2
        core_r = CORE * (0.4 + 0.6 * b)
        through = float(share[n]) * pulse
        c, s = math.cos(line), math.sin(line)
        # Round the hull from the tide's line. The next tear takes the plate nearest one of its
        # ends (sim.bosses), so the plate nearest each end is the one that heats.
        u = [float(heading[n]) + 2.0 * math.pi * j / sim_bosses.GIANT_ARMOUR - line
             for j in range(sim_bosses.GIANT_ARMOUR)]
        ends = [j for j in range(sim_bosses.GIANT_ARMOUR) if on[j]]
        if ends:
            ends = {max(ends, key=lambda j: math.cos(u[j])), min(ends, key=lambda j: math.cos(u[j]))}
        for j in range(sim_bosses.GIANT_ARMOUR):
            ex, ez = half_long * math.cos(u[j]), half_wide * math.sin(u[j])
            px, pz = ex * c - ez * s, ex * s + ez * c          # its place on the hull's edge
            if on[j]:
                tx, tz = -half_long * math.sin(u[j]), half_wide * math.cos(u[j])
                tangent = math.atan2(tx * s + tz * c, tx * c - tz * s)
                glow = heat if j in ends else 0.0
                rgb = tuple(p + (h - p) * glow for p, h in zip(PLATE_COLOUR, HOT_PLATE))
                out.append(scene.one(x + PLATE_AT * px, z + PLATE_AT * pz, PLATE[0], PLATE[1], tangent,
                                     scene.CAPSULE, rgb, 1.0, 0.3 * glow, 0.5 * glow))
            else:
                # The core's light through the gap: a seam from the core out to where the plate was.
                reach = math.hypot(px, pz) * PLATE_AT
                mid = 0.5 * (core_r + reach)
                ang = math.atan2(pz, px)
                out.append(scene.one(x + math.cos(ang) * mid, z + math.sin(ang) * mid, 0.5 * (reach - core_r) + 0.3,
                                     0.3, ang, scene.CAPSULE, tuple(v * (0.5 + 0.5 * b) for v in SEAM_COLOUR),
                                     0.0, 0.35, 0.35))
        rgb = tuple(v * (0.25 + 0.75 * b) for v in CORE_COLOUR)
        rgb = tuple(v + (f - v) * through for v, f in zip(rgb, CORE_FLASH))
        out.append(scene.one(x, z, core_r, core_r, 0.0, scene.CIRCLE, rgb, 1.0, 0.25 + 0.35 * b, 0.6 + 0.6 * b))
    return np.concatenate(out)


def _plates_on(bits: int, left: float) -> list[bool]:
    """Which of a Giant's plates are on: the set bits of its Pool.state, but no more of them than
    the armour it has left (aux[0]), so a Giant whose armour was set by hand reads the same."""
    on, count = [], int(round(left))
    for j in range(sim_bosses.GIANT_ARMOUR):
        keep = bool(bits >> j & 1) and count > 0
        count -= keep
        on.append(keep)
    return on


def _orbiter_rows(world: World, alpha: float, time: float) -> np.ndarray:
    """The ring ship: rim, pods and engines, or the fall streak once the engines have failed. The
    tides strain the rim, pods and flames as one body, round its centre (tides.py); the fall streak
    and the tick before a slug are marks, and are drawn as they are."""
    pool = world.enemies
    idx = pool.live()
    idx = idx[pool.kind[idx] == ORBITER]
    if idx.size == 0:
        return scene.rows(0)
    pos, angle = scene.blended(pool, idx, alpha)
    out = []
    hole = tides.of(world)
    ship = world.ship
    ship_pos = ship.prev_pos[0] + (ship.pos[0] - ship.prev_pos[0]) * alpha if ship.alive[0] else None
    for n, k in enumerate(idx):
        x, z = float(pos[n, 0]), float(pos[n, 1])
        facing = float(angle[n])
        falling = pool.state[k] != sim_bosses.ORBITER_HOLD
        flashing = pool.flash[k] > 0.0
        hull = (2.4, 2.1, 1.5) if flashing else HULL_COLOUR
        if falling:
            pulse = 0.45 + 0.55 * (0.5 + 0.5 * math.sin(time * 22.0))
            hull = tuple(c * pulse for c in FALL_COLOUR)
        body = [scene.one(x, z, RIM, 0.16, facing, scene.RING, hull, 0.0, 0.20, 0.10),
                scene.one(x, z, RIM - 0.55, 0.07, facing, scene.RING, hull, 0.0, 0.0, 0.0)]
        for quarter in range(4):
            turn = facing + quarter * (0.5 * math.pi)
            body.append(scene.one(x + math.cos(turn) * RIM, z + math.sin(turn) * RIM, 0.36, 0.24, turn,
                                  scene.DIAMOND, (1.6, 1.5, 1.3) if flashing else POD_COLOUR, 1.0, 0.0, 0.0))
        if falling:
            out.append(tides.stretch_body(np.concatenate(body), (x, z), *hole))
            r = max(math.hypot(x, z), 1e-6)
            ang = math.atan2(z, x)
            length = 3.4
            mid_r = max(r - 0.5 * length, 0.4)
            out.append(scene.one(math.cos(ang) * mid_r, math.sin(ang) * mid_r, 0.5 * length + 0.28, 0.28,
                                 ang, scene.CAPSULE, ORBIT_INK, 0.8, 0.0, 0.0))
            out.append(scene.one(math.cos(ang) * mid_r, math.sin(ang) * mid_r, 0.5 * length + 0.12, 0.12,
                                 ang, scene.CAPSULE, FALL_COLOUR, 0.0, 0.25, 0.16))
            continue
        effort = _effort(math.hypot(x, z), float(pool.aux[k, 0]), world.rs)
        flame = 0.45 + 1.85 * effort
        colour = tuple(c * (0.45 + 0.7 * effort) for c in ENGINE_COLOUR)
        for offset in (-0.42, 0.0, 0.42):
            turn = facing + math.pi + offset
            base = RIM + 0.15
            fx = x + math.cos(turn) * (base + 0.5 * flame)
            fz = z + math.sin(turn) * (base + 0.5 * flame)
            body.append(scene.one(fx, fz, 0.5 * flame + 0.16, 0.16, turn, scene.CAPSULE, ORBIT_INK, 0.72, 0.0, 0.0))
            body.append(scene.one(fx, fz, 0.5 * flame + 0.07, 0.07, turn, scene.CAPSULE, colour, 0.0, 0.30, 0.16))
        out.append(tides.stretch_body(np.concatenate(body), (x, z), *hole))
        timer = float(pool.timer[k])
        if ship_pos is not None and 0.0 < timer <= TELEGRAPH:
            dx, dz = float(ship_pos[0] - x), float(ship_pos[1] - z)
            dist = math.hypot(dx, dz)
            if 1e-3 < dist < sim_bosses.RANGE:
                length = min(5.5, dist * 0.22)
                ang = math.atan2(dz, dx)
                mx = x + dx / dist * (RIM + 0.4 + 0.5 * length)
                mz = z + dz / dist * (RIM + 0.4 + 0.5 * length)
                out.append(scene.one(mx, mz, 0.5 * length + 0.14, 0.14, ang, scene.CAPSULE, ORBIT_INK, 0.75, 0.0, 0.0))
                out.append(scene.one(mx, mz, 0.5 * length + 0.045, 0.045, ang, scene.CAPSULE, SLUG_COLOUR, 0.0, 0.4, 0.25))
    return np.concatenate(out) if out else scene.rows(0)
