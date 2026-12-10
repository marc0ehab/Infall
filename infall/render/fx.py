"""Effects on the play plane that don't change the game: engine trails, shockwaves, embers,
coloured sparks, the stream of a swallowed body, an orbiting dust field and the arena's edge.

Each frame the game feeds them the frame's events (World.events from every step), moves them on,
and draws them as sprite rows (the layout at the top of scene.py), so the lens bends them like
everything else. They keep their own random generator and never write to the world, so they can't
change how a game plays.

Everything here is a look. Colours are linear and may exceed 1; the game adds bloom, then
tone-maps. Dust and the resting edge stay under about 0.15 in every channel. The trail's head
stays dimmer than that ship's own engine glow.
"""
from __future__ import annotations

import math

import numpy as np

from ..sim import companion, gravity, tear
from ..sim.kinds import BRUTE, DART, DRONE, GIANT, GUNNER, ORBITER, SHADE, WON_JUMPED
from ..sim.world import Event, World
from . import ships
from .beam import BEAM_COLOUR
from .bosses import PLATE_COLOUR
from .scene import CAPSULE, CIRCLE, ENEMY_LOOK, RING, STROKE, ribbon, rows

# --- trail: the ship's path, about 1 to 1.5 s ---------------------------------
TRAIL_LIFE = 1.15             # s a coasting sample stays
TRAIL_LIFE_BOOST = 0.30       # s added at TRAIL_THRUST_CAP; a boost (level ~2.44) lasts ~1.43 s
TRAIL_SAMPLE = 0.012          # s between stored samples of the ship's centre
TRAIL_CAP = 128               # stored samples; enough for 1.45 s at the sample spacing
TRAIL_JUMP = 14.0             # u: a leap farther than this starts a fresh trail (a respawn)
TRAIL_JUMP_SPEED = 160.0      # u/s: the leap test grows with the frame, so a long frame can curve
TRAIL_FADE_POW = 1.65         # how fast brightness falls toward the tail
TRAIL_WIDTH = 0.10            # u, half-width at the head while coasting
TRAIL_WIDTH_THRUST = 0.048    # u added per unit of thrust level (1 = full, ~2.4 = boost)
TRAIL_THIN = 0.32             # the tail's half-width as a share of the head's
TRAIL_HEAD = 2.05             # brightest channel of a head at TRAIL_THRUST_CAP (a boost reaches ~1.98); the hull peaks near 2.2
TRAIL_IDLE_SHARE = 0.46       # a coasting head, as a share of TRAIL_HEAD
TRAIL_THRUST_CAP = 2.6        # thrust level at which the trail stops getting brighter or wider
TRAIL_HALO = (0.36, 0.16)     # halo strength, halo radius (u); a small halo keeps the ribbon smooth
TRAIL_MIN_SEG = 0.02          # u: shorter pieces aren't drawn

# --- shockwaves: an expanding ring per kill -----------------------------------
SHOCK_CAP = 24                # live rings at once
SHOCK_PEAK = 2.5              # brightness of the whitened enemy colour at the moment of the kill
SHOCK_WHITE = 0.22            # how far that colour is pulled toward white; more washes it out
SHOCK_FADE_POW = 0.85         # stays readable through the ring's short life, gone at the end
SHOCK_HALO = (0.5, 0.5)       # halo strength, halo radius (u)
SHOCK_SWALLOW = 0.62          # a swallow's ring is smaller and shorter: it happens on the hole
# life (s), radius at birth (u), radius at the end (u), half-thickness at birth, at the end
SHOCK_LOOK = {
    DRONE: (0.46, 1.05, 5.2, 0.22, 0.045),
    DART: (0.48, 0.95, 5.6, 0.20, 0.045),
    GUNNER: (0.52, 1.20, 6.6, 0.24, 0.050),
    BRUTE: (0.60, 2.20, 10.4, 0.40, 0.075),   # the biggest, longest ring of the waves' kinds
    ORBITER: (0.90, 3.00, 16.0, 0.50, 0.090),  # a stand-in for the boss's
    GIANT: (1.10, 4.50, 20.0, 0.60, 0.100),    # the same, for the bigger boss
    SHADE: (0.95, 2.10, 15.0, 0.50, 0.090),    # the Orbiter's ring from a smaller body, in its edge's violet
}

# --- embers: slow, cooling, on real orbits ------------------------------------
EMBER_CAP = 360
EMBER_LIFE = (1.5, 3.0)       # s, chosen per ember
EMBER_COUNT = {DRONE: 14, DART: 16, GUNNER: 16, BRUTE: 36, ORBITER: 60, GIANT: 80, SHADE: 60}
EMBER_HOT = (3.25, 2.65, 1.60)    # yellow-white at birth
EMBER_COLD = (1.15, 0.05, 0.015)  # deep red
EMBER_COOL_AT = 0.62          # fraction of its life by which an ember has finished cooling
EMBER_TAIL = 0.16             # fraction of its life spent fading out at the end
EMBER_SIZE = (0.09, 0.18)     # u radius at birth; they shrink a little as they cool
EMBER_SPEED_CAP = 22.0        # u/s; high enough for a circular orbit down near the disk
EMBER_INWARD = (0.0, 1.3)     # u/s toward the hole, on top of the orbit
EMBER_ORBIT = (0.78, 1.06)    # share of the local circular speed; most shear, they don't all fall
EMBER_PLUNGE = 0.22           # this share is given a weak orbit so it falls in
EMBER_HALO = (0.7, 0.40)      # halo strength, halo radius (u)
EMBER_SWALLOW = 0.5           # share of a kill's embers when the enemy fell in instead
EMBER_SWALLOW_R = (2.0, 4.2)  # where those embers are born, in swallow radii, so they can fall in

# --- coloured sparks: a short burst in the dead enemy's colour ----------------
SPARK_CAP = 480
SPARK_COUNT = {DRONE: 22, DART: 24, GUNNER: 26, BRUTE: 42, ORBITER: 70, GIANT: 90, SHADE: 70}
SPARK_LIFE = (0.28, 0.58)     # s
SPARK_SPEED = (28.0, 64.0)    # u/s
SPARK_GAIN = 1.12             # times the enemy's colour at birth...
SPARK_LOOK = {GIANT: tuple(2.0 * c for c in PLATE_COLOUR),   # ...or this one. The Giant's body is
                              # near-black, which made black sparks, so its sparks take its plates' gold
              SHADE: tuple(2.0 * c for c in BEAM_COLOUR)}   # and the Shade's, black too, its edge's violet
SPARK_FADE_POW = 1.25
SPARK_LEN = 0.16              # u half-length of a slow streak
SPARK_LEN_SPEED = 0.015       # u of half-length added per u/s
SPARK_WIDTH = 0.06            # u half-width
SPARK_HALO = (0.55, 0.30)     # halo strength, halo radius (u)
SPARK_SWALLOW = 0.55          # share thrown when the enemy was swallowed

# --- the stream: what the hole swallows, drawn out round it into the shadow ----
# A body is swallowed at 1.5 r_s, inside the disk's inner edge, so the stream runs over the dark
# between that edge and the shadow. It is drawn from the event alone, and takes no draws from the
# effects' generator: every ember and spark after a swallow comes out as it did without it.
STREAM_CAP = 16               # streams at once; the oldest goes first
STREAM_LIFE = 0.6             # s, all of it
STREAM_TURN = 1.6 * math.pi   # radians it winds on round the hole, from where the body was swallowed to its end
STREAM_END = 0.68             # its end's distance from the hole, as a share of where it was swallowed (1.5 r_s: 1.02 r_s)
STREAM_HEAD = 0.55            # the share of its life the head takes to reach the end...
STREAM_TAIL = 0.25            # ...and the share after which the tail leaves where the body was
STREAM_PIECES = 28            # strokes along it: short enough that their outer corners don't show as ribs
STREAM_WIDTH = 0.42           # its half width where it starts, as a share of the body's half width...
STREAM_WIDEST = 0.2           # ...but no more than this share of its distance from the hole there: a ribbon
                              # wider than that, round so tight a turn, fans out into ribs
STREAM_THIN = 0.2             # its half width at its end, as a share of where it starts: it thins into the shadow
STREAM_PEAK = 2.8             # the brightest channel of its colour where it starts (the body's colour, scaled to this)
STREAM_DIM = 1.5              # how fast it dims toward its end
STREAM_FADE_POW = 0.6         # and how fast the whole of it fades over its life
STREAM_HALO = (0.5, 0.3)      # halo strength, halo radius (u)
STREAM_LOOK = {ORBITER: PLATE_COLOUR, GIANT: PLATE_COLOUR,   # the bosses' bodies are near-black: the Orbiter's and
               SHADE: BEAM_COLOUR}                           # the Giant's streams take their gold, the Shade's its violet
STREAM_SHIP_HALF = 1.0        # u: the ship's half width for its stream (its hit circle's radius)
STREAM_TORN_LIFE = 1.1        # s: the stream of an enemy the tides tore apart lasts this long, as its flare is the
                              # longest: it feeds the disk over a second or so. It starts where the enemy was torn,
                              # farther out, and winds in to where a swallow's ends

# --- dust: fine specks on orbits, warm near the hole --------------------------
DUST_N = 140                  # specks in the field
DUST_R_IN = 7.5               # u, inner edge of the field
DUST_R_OUT = 56.0             # u, outer edge; the plane itself ends at 64
DUST_FALLERS = 20             # of those specks, on a slow spiral in
DUST_FALL_SPEED = (0.8, 2.8)  # u/s inward for the spiralling ones
DUST_REBORN = (40.0, 56.0)    # u, where a speck that fell in is put back
DUST_WARM = (0.085, 0.040, 0.014)   # linear colour near the hole; the cap is 0.15
DUST_COOL = (0.011, 0.018, 0.034)   # linear colour far out
DUST_HALO = (0.55, 0.12)      # halo strength, halo radius (u)
DUST_TWINKLE = (0.62, 1.0)    # brightness share, slow and small

# --- the arena's edge: a ring of dust at Tuning.arena_radius ------------------
EDGE_N = 72                   # short strokes around the ring
EDGE_REST = (0.040, 0.055, 0.085)   # at rest, every channel under 0.15
EDGE_PEAK = (0.50, 0.72, 1.08)      # the arc when the ship is well past the wall; under the hull
EDGE_PAST = 2.4               # u past the wall at which the arc is fully bright
EDGE_ARC = 0.32               # radians, gaussian width of that arc
EDGE_WIDTH = 0.048            # u half-width of a stroke at rest
EDGE_WIDTH_PUSH = 0.07        # u added at a full push
EDGE_HALO = (0.40, 0.22)      # halo strength, halo radius (u)
EDGE_CLOSE = 0.45             # u: dust this close to r_s is reborn (the circular-speed formula breaks)

# --- the jump: the campaign is won and the ship leaves (World's "won") --------
# A departure, not a death: where a kill's ring spreads, this light gathers to a point, flares
# as a four-pointed star, and leaves along one line, straight out from the hole. The line stays
# a moment, thinning, with rings threaded on it that shrink away: the way it went.
JUMP_LIFE = 1.3               # s, all of it
JUMP_COLOUR = (0.7, 2.2, 3.2) # cyan, the player's
JUMP_WHITE = (2.6, 3.4, 3.8)  # the star and the streak's core
JUMP_GATHER = 0.24            # s the ring takes to close on the ship...
JUMP_RING = (9.0, 0.6)        # ...from this radius to this one (u)
JUMP_STAR = 0.75              # s the star lasts, from the moment the ring has closed
JUMP_STAR_ARM = 8.0           # u: its long arms at their longest (the short ones are 0.4 of it)
JUMP_SPEED = 120.0            # u/s: the streak's head, away from the hole...
JUMP_REACH = 90.0             # ...as far as this (u), past the wall
JUMP_WIDTH = 0.5              # u: the streak's half width as it starts; it thins as it fades
JUMP_GATES = ((6.0, 1.9), (14.0, 1.4), (23.0, 1.0), (33.0, 0.7))   # (u along the streak, radius): the rings on it
JUMP_GATE_LIFE = 0.55         # s a ring lasts, from the moment the head passes it
JUMP_GLOW = 0.8               # s the glow stays where the ship was


def _cat(parts: list[np.ndarray]) -> np.ndarray:
    kept = [p for p in parts if p.shape[0]]
    if not kept:
        return rows(0)
    return np.concatenate(kept)


def _sprites(x, z, hl, hw, angle, shape, rgb, glow, glow_r) -> np.ndarray:
    """One row per point. x, z, sizes, angle, rgb, glow and glow_r may be scalars or columns."""
    x = np.asarray(x, dtype=np.float32).reshape(-1)
    n = x.shape[0]
    out = rows(n)
    out[:, 0] = x
    out[:, 1] = np.asarray(z, dtype=np.float32).reshape(-1)
    out[:, 2] = hl
    out[:, 3] = hw
    out[:, 4] = angle
    out[:, 5] = shape
    colour = np.asarray(rgb, dtype=np.float32)
    out[:, 6:9] = colour if colour.ndim == 1 else colour.reshape(n, 3)
    out[:, 9] = 0.0
    out[:, 10] = glow
    out[:, 11] = glow_r
    return out


def _kind(value: float) -> int:
    """Enemy kind stored in an event's value; anything else is drawn as a drone."""
    try:
        k = int(value)
    except (TypeError, ValueError):
        return DRONE
    return k if k in ENEMY_LOOK else DRONE


def _ship_pose(world: World, alpha: float) -> tuple[np.ndarray, float]:
    """Where the ship is drawn: blended between the last two steps, as scene.blended does."""
    ship = world.ship
    a = float(alpha)
    pos = ship.prev_pos[0] + (ship.pos[0] - ship.prev_pos[0]) * a
    turn = (float(ship.angle[0]) - float(ship.prev_angle[0]) + math.pi) % (2.0 * math.pi) - math.pi
    ang = float(ship.prev_angle[0]) + turn * a
    return np.asarray(pos, dtype=np.float64), ang


def _thrust_level(world: World) -> float:
    """0 at idle, 1 at full thrust, about 2.4 while boosting."""
    return float(np.hypot(world.thrust[0], world.thrust[1]) / world.tuning.thrust)


def _trail_life(level: float) -> float:
    k = min(max(level, 0.0), TRAIL_THRUST_CAP) / TRAIL_THRUST_CAP
    return TRAIL_LIFE + TRAIL_LIFE_BOOST * k


def _shock_colour(kind: int) -> np.ndarray:
    rgb = np.asarray(ENEMY_LOOK[kind][3], dtype=np.float64)
    unit = rgb / max(float(rgb.max()), 1e-6)
    return (unit * (1.0 - SHOCK_WHITE) + SHOCK_WHITE) * SHOCK_PEAK


class Fx:
    def __init__(self, seed: int = 0):
        self.rng = np.random.default_rng([seed, 0xF7])
        self._init_trail()
        self._init_bursts()
        self._init_streams()
        self._init_dust()

    def reset(self) -> None:
        """A new run or the title: forget the trail and the explosions. The dust stays."""
        self.trail_n = 0
        self.trail_acc = 0.0
        self.trail_broken = True
        self.shock_alive[:] = False
        self.ember_alive[:] = False
        self.spark_alive[:] = False
        self.stream_alive[:] = False
        self.jump_age = None

    def feed(self, events: list[Event], world: World) -> None:
        """Start the effects of this frame's events. Kill and swallow throw the burst, and what the
        main hole swallows, the ship too, is drawn out into a stream. An enemy the tides tore apart
        ("torn") throws a swallow's burst, round the hole that tore it (tear.by_companion), and the
        main hole's is drawn out into a longer stream from where it was torn."""
        for event in events:
            if event.kind == "kill":
                self._burst(_kind(event.value), event.x, event.z, world, swallow=False)
            elif event.kind == "swallow":
                self._burst(_kind(event.value), event.x, event.z, world, swallow=True)
                kind = _kind(event.value)
                self._stream(event.x, event.z, world, world.enemies, STREAM_LOOK.get(kind, ENEMY_LOOK[kind][3]),
                             ENEMY_LOOK[kind][2])
            elif event.kind == "torn":
                kind = _kind(event.value)
                theirs = tear.by_companion(world.second, event.x, event.z, world.rs, world.gm)
                self._burst(kind, event.x, event.z, world, swallow=True, theirs=theirs)
                if not theirs:
                    self._stream(event.x, event.z, world, world.enemies, STREAM_LOOK.get(kind, ENEMY_LOOK[kind][3]),
                                 ENEMY_LOOK[kind][2], torn=True)
            elif event.kind == "player_swallowed":
                self._stream(event.x, event.z, world, world.ship, self.hull_rgb, STREAM_SHIP_HALF)
            elif event.kind == "won" and int(event.value) == WON_JUMPED:    # no ship out, no jump
                self._jump(event.x, event.z)

    def update(self, world: World, dt: float, alpha: float) -> None:
        """Move every effect on by dt seconds. dt is 0 while paused, and then nothing moves or fades."""
        if dt <= 0.0:
            return
        self._update_trail(world, dt, alpha)
        self._update_embers(world, dt)
        self._update_sparks(world, dt)
        self._update_shocks(dt)
        self._update_streams(dt)
        self._update_jump(dt)
        self._update_dust(world, dt)

    def under(self, world: World, alpha: float, style: ships.ShipStyle, ship_shown: bool = True) -> np.ndarray:
        """Rows drawn first: dust, the arena's edge, then the trail. No trail on the title."""
        self.hull_rgb = _hull_colour(style)       # for the ship's stream, should the hole take it
        parts = [self._dust_rows(), self._edge_rows(world, alpha)]
        if ship_shown:
            parts.append(self._trail_rows(world, alpha, style))
        return _cat(parts)

    def over(self, world: World, alpha: float) -> np.ndarray:
        """Rows drawn over the enemies and beneath the ship: streams, shockwaves, embers, sparks."""
        return _cat([self._stream_rows(), self._shock_rows(), self._ember_rows(), self._spark_rows(), self._jump_rows()])

    # ----------------------------------------------------------------- trail
    def _init_trail(self) -> None:
        self.trail_pos = np.zeros((TRAIL_CAP, 2))
        self.trail_ang = np.zeros(TRAIL_CAP)
        self.trail_age = np.zeros(TRAIL_CAP)
        self.trail_life = np.ones(TRAIL_CAP)
        self.trail_thrust = np.zeros(TRAIL_CAP)
        self.trail_run = np.zeros(TRAIL_CAP, dtype=np.int32)
        self.trail_n = 0
        self.trail_acc = 0.0
        self.trail_run_id = 0
        self.trail_broken = True          # the first sample starts a run; a death starts the next

    def _update_trail(self, world: World, dt: float, alpha: float) -> None:
        n = self.trail_n
        if n:
            self.trail_age[:n] += dt
            keep = self.trail_age[:n] < self.trail_life[:n]
            if not bool(keep.all()):
                idx = np.flatnonzero(keep)
                m = int(idx.size)
                self.trail_pos[:m] = self.trail_pos[:n][idx]
                self.trail_ang[:m] = self.trail_ang[:n][idx]
                self.trail_age[:m] = self.trail_age[:n][idx]
                self.trail_life[:m] = self.trail_life[:n][idx]
                self.trail_thrust[:m] = self.trail_thrust[:n][idx]
                self.trail_run[:m] = self.trail_run[:n][idx]
                self.trail_n = m
        if not world.player_alive:
            self.trail_broken = True
            return
        pos, ang = _ship_pose(world, alpha)
        if self.trail_broken:
            self.trail_run_id += 1
            self.trail_broken = False
            self.trail_acc = TRAIL_SAMPLE
        elif self.trail_n:
            leap = float(np.hypot(*(pos - self.trail_pos[self.trail_n - 1])))
            if leap > max(TRAIL_JUMP, TRAIL_JUMP_SPEED * dt):
                self.trail_run_id += 1
                self.trail_acc = TRAIL_SAMPLE
        self.trail_acc += dt
        if self.trail_n == 0 or self.trail_acc >= TRAIL_SAMPLE:
            self.trail_acc = 0.0
            self._push_sample(pos, ang, _thrust_level(world))

    def _push_sample(self, pos: np.ndarray, ang: float, level: float) -> None:
        if self.trail_n >= TRAIL_CAP:
            self.trail_pos[:-1] = self.trail_pos[1:]
            self.trail_ang[:-1] = self.trail_ang[1:]
            self.trail_age[:-1] = self.trail_age[1:]
            self.trail_life[:-1] = self.trail_life[1:]
            self.trail_thrust[:-1] = self.trail_thrust[1:]
            self.trail_run[:-1] = self.trail_run[1:]
            self.trail_n = TRAIL_CAP - 1
        i = self.trail_n
        self.trail_pos[i] = pos
        self.trail_ang[i] = ang
        self.trail_age[i] = 0.0
        self.trail_life[i] = _trail_life(level)
        self.trail_thrust[i] = level
        self.trail_run[i] = self.trail_run_id
        self.trail_n = i + 1

    def _trail_rows(self, world: World, alpha: float, style: ships.ShipStyle) -> np.ndarray:
        """One ribbon out of each nozzle, so the trail meets the ship. A death starts a new run,
        and a segment never joins two runs, so nothing is drawn across a respawn."""
        n = self.trail_n
        if n == 0 and not world.player_alive:
            return rows(0)
        pos = self.trail_pos[:n].copy()
        ang = self.trail_ang[:n].copy()
        age = self.trail_age[:n].copy()
        life = self.trail_life[:n].copy()
        thrust = self.trail_thrust[:n].copy()
        run = self.trail_run[:n].copy()
        if world.player_alive:
            head, head_ang = _ship_pose(world, alpha)
            head_run = self.trail_run_id if not self.trail_broken else self.trail_run_id + 1
            if n and int(run[-1]) == head_run:
                if float(np.hypot(*(head - pos[-1]))) > TRAIL_JUMP:
                    head_run += 1
            level = _thrust_level(world)
            pos = np.vstack((pos, head)) if n else head.reshape(1, 2)
            ang = np.append(ang, head_ang)
            age = np.append(age, 0.0)
            life = np.append(life, _trail_life(level))
            thrust = np.append(thrust, level)
            run = np.append(run, head_run)
        if len(pos) < 2:
            return rows(0)
        parts = []
        for ex, ey in style.engines:
            c, s = np.cos(ang), np.sin(ang)
            pts = np.stack((pos[:, 0] + ex * c - ey * s, pos[:, 1] + ex * s + ey * c), axis=1)
            parts.append(_ribbon(pts, age, life, thrust, run, style.trail))
        return _cat(parts)

    # ----------------------------------------------------------------- bursts
    def _init_bursts(self) -> None:
        self.shock_alive = np.zeros(SHOCK_CAP, dtype=bool)
        self.shock_pos = np.zeros((SHOCK_CAP, 2))
        self.shock_age = np.zeros(SHOCK_CAP)
        self.shock_life = np.ones(SHOCK_CAP)
        self.shock_r0 = np.ones(SHOCK_CAP)
        self.shock_r1 = np.ones(SHOCK_CAP)
        self.shock_w0 = np.ones(SHOCK_CAP)
        self.shock_w1 = np.ones(SHOCK_CAP)
        self.shock_rgb = np.ones((SHOCK_CAP, 3))

        self.ember_alive = np.zeros(EMBER_CAP, dtype=bool)
        self.ember_pos = np.zeros((EMBER_CAP, 2))
        self.ember_vel = np.zeros((EMBER_CAP, 2))
        self.ember_age = np.zeros(EMBER_CAP)
        self.ember_life = np.ones(EMBER_CAP)
        self.ember_size = np.ones(EMBER_CAP)

        self.spark_alive = np.zeros(SPARK_CAP, dtype=bool)
        self.spark_pos = np.zeros((SPARK_CAP, 2))
        self.spark_vel = np.zeros((SPARK_CAP, 2))
        self.spark_age = np.zeros(SPARK_CAP)
        self.spark_life = np.ones(SPARK_CAP)
        self.spark_rgb = np.ones((SPARK_CAP, 3))

        self.jump_age: float | None = None       # s since the win, or None: no jump showing
        self.jump_pos = (0.0, 0.0)               # where the ship was
        self.jump_way = (1.0, 0.0)               # the way it left: straight out from the hole

    def _claim(self, alive: np.ndarray, age: np.ndarray, life: np.ndarray, n: int) -> np.ndarray:
        """n free slots, dropping the bursts closest to ending when the pool is full."""
        n = min(int(n), int(alive.size))
        if n <= 0:
            return np.empty(0, dtype=np.int64)
        free = np.flatnonzero(~alive)
        if free.size < n:
            k = n - int(free.size)
            live = np.flatnonzero(alive)
            left = life[live] - age[live]
            alive[live[np.argpartition(left, k - 1)[:k]]] = False
            free = np.flatnonzero(~alive)
        take = free[:n]
        alive[take] = True
        age[take] = 0.0
        return take

    def _burst(self, kind: int, x: float, z: float, world: World, swallow: bool, theirs: bool | None = None) -> None:
        """A kill's burst at (x, z), or a swallow's: smaller, its embers and sparks born round the
        hole that took the body. theirs: whether that was the companion; None asks which hole is the
        nearer (companion.took), as for anything swallowed."""
        life, r0, r1, w0, w1 = SHOCK_LOOK[kind]
        if swallow:
            life *= SHOCK_SWALLOW
            r0 *= SHOCK_SWALLOW
            r1 *= SHOCK_SWALLOW
        take = self._claim(self.shock_alive, self.shock_age, self.shock_life, 1)
        if take.size:
            self.shock_pos[take] = (x, z)
            self.shock_life[take] = life
            self.shock_r0[take] = r0
            self.shock_r1[take] = r1
            self.shock_w0[take] = w0
            self.shock_w1[take] = w1
            self.shock_rgb[take] = _shock_colour(kind)

        n_ember = EMBER_COUNT[kind]
        n_spark = SPARK_COUNT[kind]
        hole = None                         # the hole that took it: None, the main one; else the companion
        if swallow:
            n_ember = max(6, int(round(n_ember * EMBER_SWALLOW)))
            n_spark = max(8, int(round(n_spark * SPARK_SWALLOW)))
            if theirs is None:
                theirs = companion.took(world.second, x, z)
            hole = world.second if theirs else None
            where = self._near_hole(n_ember, world, hole)
        else:
            where = np.array((x, z), dtype=np.float64) + self.rng.normal(0.0, 0.4, (n_ember, 2))
        self._spawn_embers(where, world, hole)
        if swallow:
            spark_at = self._near_hole(n_spark, world, hole)
        else:
            spark_at = np.broadcast_to(np.array((x, z), dtype=np.float64), (n_spark, 2)).copy()
        self._spawn_sparks(spark_at, n_spark, kind)

    def _near_hole(self, n: int, world: World, hole: gravity.Second | None = None) -> np.ndarray:
        """Points just outside the swallow radius, so a swallow's debris can still fall in. hole:
        the companion when it took the body; None, the main hole."""
        ang = self.rng.uniform(0.0, 2.0 * math.pi, n)
        if hole is not None:
            rad = hole.swallow * self.rng.uniform(EMBER_SWALLOW_R[0], EMBER_SWALLOW_R[1], n)
            return np.stack((hole.x + np.cos(ang) * rad, hole.z + np.sin(ang) * rad), axis=1)
        rad = float(world.swallow_radius) * self.rng.uniform(EMBER_SWALLOW_R[0], EMBER_SWALLOW_R[1], n)
        return np.stack((np.cos(ang) * rad, np.sin(ang) * rad), axis=1)

    def _spawn_embers(self, pos: np.ndarray, world: World, hole: gravity.Second | None = None) -> None:
        n = len(pos)
        take = self._claim(self.ember_alive, self.ember_age, self.ember_life, n)
        if take.size == 0:
            return
        pos = pos[:take.size]
        self.ember_pos[take] = pos
        self.ember_life[take] = self.rng.uniform(EMBER_LIFE[0], EMBER_LIFE[1], take.size)
        self.ember_size[take] = self.rng.uniform(EMBER_SIZE[0], EMBER_SIZE[1], take.size)
        self.ember_vel[take] = self._orbital_kick(pos, world, hole)

    def _orbital_kick(self, pos: np.ndarray, world: World, hole: gravity.Second | None = None) -> np.ndarray:
        """A share of the circular speed, plus a drift inward, capped so embers stay slow. hole: the
        companion, for embers born round it, which go round it and are carried along with it; None,
        the main hole."""
        rel = pos if hole is None else pos - (hole.x, hole.z)
        r = np.maximum(np.hypot(rel[:, 0], rel[:, 1]), 1e-3)
        rs = float(world.rs) if hole is None else hole.rs
        gm = float(world.gm) if hole is None else float(world.gm) * hole.share
        gap = np.maximum(r - rs, 0.5)
        v_circ = np.sqrt(np.maximum(gm, 0.0) * r) / gap
        tangent = np.stack((-rel[:, 1], rel[:, 0]), axis=1) / r[:, None]
        inward = -rel / r[:, None]
        frac = self.rng.uniform(EMBER_ORBIT[0], EMBER_ORBIT[1], len(pos))
        inward_v = self.rng.uniform(EMBER_INWARD[0], EMBER_INWARD[1], len(pos))
        side = self.rng.normal(0.0, 1.1, len(pos))
        vel = tangent * (v_circ * frac + side)[:, None] + inward * inward_v[:, None]
        plunge = self.rng.random(len(pos)) < EMBER_PLUNGE
        if bool(plunge.any()):
            kick = self.rng.uniform(1.5, 5.5, int(plunge.sum()))
            vel[plunge] = tangent[plunge] * (v_circ[plunge] * 0.12)[:, None] + inward[plunge] * kick[:, None]
        speed = np.hypot(vel[:, 0], vel[:, 1])
        vel *= np.minimum(1.0, EMBER_SPEED_CAP / np.maximum(speed, 1e-6))[:, None]
        if hole is None:
            return vel
        return vel + companion.velocity(world.companion, world.rs, world.gm)

    def _spawn_sparks(self, pos: np.ndarray, n: int, kind: int) -> None:
        take = self._claim(self.spark_alive, self.spark_age, self.spark_life, n)
        if take.size == 0:
            return
        k = take.size
        ang = self.rng.uniform(0.0, 2.0 * math.pi, k)
        spd = self.rng.uniform(SPARK_SPEED[0], SPARK_SPEED[1], k)
        self.spark_pos[take] = pos[:k]
        self.spark_vel[take] = np.stack((np.cos(ang), np.sin(ang)), axis=1) * spd[:, None]
        self.spark_life[take] = self.rng.uniform(SPARK_LIFE[0], SPARK_LIFE[1], k)
        self.spark_rgb[take] = np.asarray(SPARK_LOOK.get(kind, ENEMY_LOOK[kind][3]), dtype=np.float64) * SPARK_GAIN

    def _update_embers(self, world: World, dt: float) -> None:
        self._drift(self.ember_pos, self.ember_vel, self.ember_alive, self.ember_age, self.ember_life, dt, world)

    def _update_sparks(self, world: World, dt: float) -> None:
        self._drift(self.spark_pos, self.spark_vel, self.spark_alive, self.spark_age, self.spark_life, dt, world)

    def _drift(self, pos, vel, alive, age, life, dt: float, world: World) -> None:
        """Semi-implicit steps under the holes' pull: the main one's, and the companion's while it
        is in. Anything that falls into either, or leaves the plane, is dropped. The loop is over
        time steps, not over particles."""
        idx = np.flatnonzero(alive)
        if idx.size:
            age[idx] += dt
            alive[idx] = age[idx] < life[idx]
            idx = np.flatnonzero(alive)
        if idx.size == 0:
            return
        steps = min(8, max(1, math.ceil(dt / (1.0 / 90.0))))
        h = dt / steps
        rs = float(world.rs)
        gm = float(world.gm)
        swallow = float(world.swallow_radius)
        second = world.second
        p = pos[idx]
        v = vel[idx]
        for _ in range(steps):
            v = v + gravity.acceleration(p, rs, gm, second) * h
            p = p + v * h
        pos[idx] = p
        vel[idx] = v
        radius = np.hypot(p[:, 0], p[:, 1])
        gone = (radius < swallow) | (radius > 72.0) | ~np.isfinite(radius)
        if second is not None:
            gone |= gravity.distance_to(p, second) < second.swallow
        alive[idx[gone]] = False

    # ----------------------------------------------------------------- streams
    def _init_streams(self) -> None:
        self.stream_alive = np.zeros(STREAM_CAP, dtype=bool)
        self.stream_age = np.zeros(STREAM_CAP)
        self.stream_from = np.zeros((STREAM_CAP, 2))      # where it starts: angle round the hole (radians), distance (u)
        self.stream_way = np.ones(STREAM_CAP)             # +1: it winds on prograde (toward +angle); -1: the other way
        self.stream_half = np.ones(STREAM_CAP)            # its half width where it starts (u)
        self.stream_life = np.full(STREAM_CAP, STREAM_LIFE)   # s, all of it
        self.stream_end = np.full(STREAM_CAP, STREAM_END)     # its end's distance from the hole, as a share of its start's
        self.stream_rgb = np.ones((STREAM_CAP, 3))
        self.hull_rgb = _hull_colour(ships.DEFAULT)       # the hull last drawn (under()), for the ship's own stream

    def _stream(self, x: float, z: float, world: World, pool, rgb, half: float, torn: bool = False) -> None:
        """Start the stream of a body the hole swallowed at (x, z). None for what the companion took:
        it has no disk to feed (moments.py lights no flare for it either). pool: where the body
        was, for the way it was moving. torn: the tides tore it apart there (the caller has checked
        that the main hole did): its stream lasts STREAM_TORN_LIFE and winds in from there to where
        a swallow's ends. Nothing here draws from self.rng."""
        if not torn and companion.took(world.second, x, z):
            return
        free = np.flatnonzero(~self.stream_alive)
        i = int(free[0]) if free.size else int(np.argmax(self.stream_age))
        colour = np.asarray(rgb, dtype=np.float64)
        self.stream_alive[i] = True
        self.stream_age[i] = 0.0
        self.stream_from[i] = (math.atan2(z, x), math.hypot(x, z))
        self.stream_way[i] = _way_round(pool, x, z)
        self.stream_half[i] = min(STREAM_WIDTH * half, STREAM_WIDEST * math.hypot(x, z))
        self.stream_life[i] = STREAM_TORN_LIFE if torn else STREAM_LIFE
        self.stream_end[i] = STREAM_END
        if torn:                                  # as far in as a swallow's: STREAM_END of the swallow radius
            self.stream_end[i] = min(STREAM_END * float(world.swallow_radius) / max(math.hypot(x, z), 1e-6), STREAM_END)
        self.stream_rgb[i] = colour / max(float(colour.max()), 1e-6) * STREAM_PEAK

    def _update_streams(self, dt: float) -> None:
        idx = np.flatnonzero(self.stream_alive)
        if idx.size:
            self.stream_age[idx] += dt
            self.stream_alive[idx] = self.stream_age[idx] < self.stream_life[idx]

    def _stream_rows(self) -> np.ndarray:
        """Each stream as a ribbon along a spiral: from where the body was swallowed, round the hole
        the way it was moving, and in toward the shadow. The head runs ahead to the end, the tail
        follows it, and the ribbon thins and dims toward the end and fades over its life."""
        parts = []
        for i in np.flatnonzero(self.stream_alive):
            u = float(self.stream_age[i]) / float(self.stream_life[i])
            head = min(u / STREAM_HEAD, 1.0)
            tail = max((u - STREAM_TAIL) / (1.0 - STREAM_TAIL), 0.0)
            fade = max(1.0 - u, 0.0) ** STREAM_FADE_POW
            if head - tail < 1e-3 or fade < 0.02:
                continue
            p = np.linspace(tail, head, STREAM_PIECES + 1)          # along it: 0 where it starts, 1 at its end
            angle = self.stream_from[i, 0] + self.stream_way[i] * STREAM_TURN * p
            dist = self.stream_from[i, 1] * (1.0 - (1.0 - float(self.stream_end[i])) * p)
            mid = 0.5 * (p[:-1] + p[1:])
            rgb = self.stream_rgb[i] * (fade * (1.0 - mid) ** STREAM_DIM)[:, None]
            wide = self.stream_half[i] * (1.0 - (1.0 - STREAM_THIN) * mid)
            parts.append(ribbon(np.stack((dist * np.cos(angle), dist * np.sin(angle)), axis=1), wide, rgb,
                                STREAM_HALO[0], STREAM_HALO[1]))
        return _cat(parts)

    # ----------------------------------------------------------------- the jump
    def _jump(self, x: float, z: float) -> None:
        r = math.hypot(x, z)
        self.jump_age = 0.0
        self.jump_pos = (float(x), float(z))
        self.jump_way = (x / r, z / r) if r > 1e-6 else (1.0, 0.0)

    def _update_jump(self, dt: float) -> None:
        if self.jump_age is not None:
            self.jump_age += dt
            if self.jump_age >= JUMP_LIFE:
                self.jump_age = None

    def _jump_rows(self) -> np.ndarray:
        """The ship's jump clear as the campaign is won: a ring closing on where it was, a
        four-pointed star as it goes, a streak racing straight out from the hole, and a glow
        left behind. Nothing here spreads outward as a kill's ring does."""
        t = self.jump_age
        if t is None:
            return rows(0)
        x, z = self.jump_pos
        wx, wz = self.jump_way
        way = math.atan2(wz, wx)
        cyan = np.asarray(JUMP_COLOUR)
        white = np.asarray(JUMP_WHITE)
        parts = []
        if t < JUMP_GATHER:                       # the ring closes, brightening
            k = t / JUMP_GATHER
            radius = JUMP_RING[0] + (JUMP_RING[1] - JUMP_RING[0]) * k * k
            parts.append(_sprites(x, z, radius, 0.10 + 0.16 * k, 0.0, RING, cyan * (0.35 + 0.65 * k), 0.5, 0.5))
        gone = t - JUMP_GATHER                    # s since it left
        if gone >= 0.0:
            if gone < JUMP_STAR:                  # the star: two long arms along the way it went, two short across
                k = 1.0 - gone / JUMP_STAR
                arm = JUMP_STAR_ARM * k
                rgb = white * k
                parts.append(_sprites(x, z, arm + 0.1, 0.10, way, CAPSULE, rgb, 0.6, 0.45))
                parts.append(_sprites(x, z, 0.4 * arm + 0.1, 0.10, way + 0.5 * math.pi, CAPSULE, rgb, 0.6, 0.45))
            head = min(JUMP_SPEED * gone, JUMP_REACH)
            fade = max(1.0 - gone / (JUMP_LIFE - JUMP_GATHER), 0.0) ** 1.5
            if fade > 0.01:                       # the streak, from where it was out to its head
                wide = JUMP_WIDTH * (0.25 + 0.75 * fade)
                at = (x + wx * 0.5 * head, z + wz * 0.5 * head)
                parts.append(_sprites(at[0], at[1], 0.5 * head + wide, wide, way, CAPSULE, cyan * fade, 0.6, 0.8))
                parts.append(_sprites(at[0], at[1], 0.5 * head + 0.4 * wide, 0.4 * wide, way, CAPSULE,
                                      white * fade, 0.3, 0.3))
            for along, radius in JUMP_GATES:      # the rings it went through, each shrinking away
                since = gone - along / JUMP_SPEED
                if 0.0 <= since < JUMP_GATE_LIFE:
                    k = 1.0 - since / JUMP_GATE_LIFE
                    parts.append(_sprites(x + wx * along, z + wz * along, radius * (0.35 + 0.65 * k), 0.13, 0.0,
                                          RING, cyan * k, 0.5, 0.4))
            if gone < JUMP_GLOW:
                k = (1.0 - gone / JUMP_GLOW) ** 2
                parts.append(_sprites(x, z, 0.45, 0.45, 0.0, CIRCLE, cyan * k, 1.0, 3.2))
        return _cat(parts)

    def _update_shocks(self, dt: float) -> None:
        idx = np.flatnonzero(self.shock_alive)
        if idx.size == 0:
            return
        self.shock_age[idx] += dt
        self.shock_alive[idx] = self.shock_age[idx] < self.shock_life[idx]

    def _shock_rows(self) -> np.ndarray:
        idx = np.flatnonzero(self.shock_alive)
        if idx.size == 0:
            return rows(0)
        t = self.shock_age[idx] / np.maximum(self.shock_life[idx], 1e-6)
        grow = 1.0 - (1.0 - t) ** 2
        radius = self.shock_r0[idx] + (self.shock_r1[idx] - self.shock_r0[idx]) * grow
        thick = self.shock_w0[idx] + (self.shock_w1[idx] - self.shock_w0[idx]) * t
        fade = np.clip(1.0 - t, 0.0, 1.0) ** SHOCK_FADE_POW
        show = fade > 0.025
        if not bool(show.any()):
            return rows(0)
        return _sprites(self.shock_pos[idx, 0][show], self.shock_pos[idx, 1][show], radius[show], thick[show],
                        0.0, RING, self.shock_rgb[idx][show] * fade[show, None], SHOCK_HALO[0], SHOCK_HALO[1])

    def _ember_rows(self) -> np.ndarray:
        idx = np.flatnonzero(self.ember_alive)
        if idx.size == 0:
            return rows(0)
        t = self.ember_age[idx] / np.maximum(self.ember_life[idx], 1e-6)
        u = np.clip(t / EMBER_COOL_AT, 0.0, 1.0)
        k = u * u * (3.0 - 2.0 * u)
        tail = np.clip((1.0 - t) / EMBER_TAIL, 0.0, 1.0)
        hot = np.asarray(EMBER_HOT, dtype=np.float64)
        cold = np.asarray(EMBER_COLD, dtype=np.float64)
        rgb = (hot * (1.0 - k)[:, None] + cold * k[:, None]) * tail[:, None]
        size = self.ember_size[idx] * (1.0 - 0.45 * k)
        show = tail > 0.04
        if not bool(show.any()):
            return rows(0)
        return _sprites(self.ember_pos[idx, 0][show], self.ember_pos[idx, 1][show], size[show], size[show],
                        0.0, CIRCLE, rgb[show], EMBER_HALO[0], EMBER_HALO[1])

    def _spark_rows(self) -> np.ndarray:
        idx = np.flatnonzero(self.spark_alive)
        if idx.size == 0:
            return rows(0)
        vel = self.spark_vel[idx]
        speed = np.hypot(vel[:, 0], vel[:, 1])
        t = self.spark_age[idx] / np.maximum(self.spark_life[idx], 1e-6)
        fade = np.clip(1.0 - t, 0.0, 1.0) ** SPARK_FADE_POW
        show = (fade > 0.04) & (speed > 0.5)
        if not bool(show.any()):
            return rows(0)
        vel, speed, fade = vel[show], speed[show], fade[show]
        hl = SPARK_LEN + SPARK_LEN_SPEED * speed * (0.35 + 0.65 * fade)
        hw = np.full(speed.shape, SPARK_WIDTH)
        hl = np.maximum(hl, hw + 0.02)
        rgb = self.spark_rgb[idx][show] * fade[:, None]
        return _sprites(self.spark_pos[idx, 0][show], self.spark_pos[idx, 1][show], hl, hw,
                        np.arctan2(vel[:, 1], vel[:, 0]), CAPSULE, rgb, SPARK_HALO[0], SPARK_HALO[1])

    # ----------------------------------------------------------------- dust
    def _init_dust(self) -> None:
        u = self.rng.random(DUST_N)
        self.dust_r = np.sqrt(DUST_R_IN ** 2 + u * (DUST_R_OUT ** 2 - DUST_R_IN ** 2))
        self.dust_theta = self.rng.uniform(0.0, 2.0 * math.pi, DUST_N)
        self.dust_size = self.rng.uniform(0.04, 0.12, DUST_N)
        self.dust_phase = self.rng.uniform(0.0, 2.0 * math.pi, DUST_N)
        self.dust_rate = self.rng.uniform(0.35, 1.15, DUST_N)
        self.dust_rdot = np.zeros(DUST_N)
        self.dust_rdot[:DUST_FALLERS] = -self.rng.uniform(DUST_FALL_SPEED[0], DUST_FALL_SPEED[1], DUST_FALLERS)
        self.edge_spin = float(self.rng.uniform(0.0, 2.0 * math.pi))

    def _update_dust(self, world: World, dt: float) -> None:
        """The dust goes round the hole on circles, the fallers drifting in. What falls into the
        hole, or meets the companion as it passes, is put back far out. The dust doesn't feel the
        companion's pull: stirred by it, about 10 specks a second were thrown off or swallowed
        and put back, against under 1 a second without it, which read as flicker."""
        rs = float(world.rs)
        gm = float(world.gm)
        gap = self.dust_r - rs
        ok = gap > EDGE_CLOSE
        omega = np.zeros(DUST_N)
        omega[ok] = np.sqrt(max(gm, 0.0) * self.dust_r[ok]) / (gap[ok] * self.dust_r[ok])
        self.dust_theta = (self.dust_theta + omega * dt) % (2.0 * math.pi)
        self.dust_r = self.dust_r + self.dust_rdot * dt
        self.dust_phase = (self.dust_phase + self.dust_rate * dt) % (2.0 * math.pi)
        fall = (self.dust_r < float(world.swallow_radius)) | ((self.dust_r - rs) < EDGE_CLOSE)
        second = world.second
        if second is not None:
            pos = np.stack((self.dust_r * np.cos(self.dust_theta), self.dust_r * np.sin(self.dust_theta)), axis=1)
            fall |= gravity.distance_to(pos, second) < second.swallow
        idx = np.flatnonzero(fall)
        if idx.size:
            self.dust_r[idx] = self.rng.uniform(DUST_REBORN[0], DUST_REBORN[1], idx.size)
            self.dust_theta[idx] = self.rng.uniform(0.0, 2.0 * math.pi, idx.size)
        arena = float(world.tuning.arena_radius)
        edge_gap = arena - rs
        if edge_gap > EDGE_CLOSE and gm > 0.0:
            edge_omega = math.sqrt(gm * arena) / (edge_gap * arena)
        else:
            edge_omega = 0.0
        self.edge_spin = (self.edge_spin + edge_omega * dt) % (2.0 * math.pi)

    def _dust_rows(self) -> np.ndarray:
        t = np.clip((self.dust_r - DUST_R_IN) / (DUST_R_OUT - DUST_R_IN), 0.0, 1.0)
        tw = DUST_TWINKLE[0] + (DUST_TWINKLE[1] - DUST_TWINKLE[0]) * (0.5 + 0.5 * np.sin(self.dust_phase))
        warm = np.asarray(DUST_WARM, dtype=np.float64)
        cool = np.asarray(DUST_COOL, dtype=np.float64)
        rgb = (warm * (1.0 - t)[:, None] + cool * t[:, None]) * tw[:, None]
        c, s = np.cos(self.dust_theta), np.sin(self.dust_theta)
        return _sprites(self.dust_r * c, self.dust_r * s, self.dust_size, self.dust_size, 0.0, CIRCLE, rgb,
                        DUST_HALO[0], DUST_HALO[1])

    def _edge_rows(self, world: World, alpha: float) -> np.ndarray:
        """A faint ring of dust. Past the soft wall, an arc of it brightens around the ship."""
        arena = float(world.tuning.arena_radius)
        theta = self.edge_spin + np.linspace(0.0, 2.0 * math.pi, EDGE_N, endpoint=False)
        past = 0.0
        ship_ang = 0.0
        if world.player_alive:
            pos, _ = _ship_pose(world, alpha)
            radius = float(np.hypot(pos[0], pos[1]))
            past = max(0.0, radius - arena)
            ship_ang = math.atan2(float(pos[1]), float(pos[0]))
        delta = (theta - ship_ang + math.pi) % (2.0 * math.pi) - math.pi
        window = np.exp(-0.5 * (delta / EDGE_ARC) ** 2)
        strength = min(past / EDGE_PAST, 1.0) * window   # 0 inside the wall: the ring stays at rest
        rest = np.asarray(EDGE_REST, dtype=np.float64)
        peak = np.asarray(EDGE_PEAK, dtype=np.float64)
        rgb = rest + (peak - rest) * strength[:, None]
        hw = EDGE_WIDTH + EDGE_WIDTH_PUSH * strength
        hl = arena * math.sin(math.pi / EDGE_N)       # flat-ended tangent strokes whose ends just meet: no bright dashes
        ang = np.arctan2(np.cos(theta), -np.sin(theta))
        return _sprites(arena * np.cos(theta), arena * np.sin(theta), hl, hw, ang, STROKE, rgb,
                        EDGE_HALO[0], EDGE_HALO[1])


def _hull_colour(style: ships.ShipStyle) -> tuple[float, float, float]:
    """A ship style's hull colour: its hull part's (the part with the hull's halo), or its first part's."""
    for part in style.parts:
        if ships.PART_NAMES[part.shape].endswith("_HULL"):
            return part.rgb
    return style.parts[0].rgb


def _way_round(pool, x: float, z: float) -> float:
    """Which way round the hole a body swallowed at (x, z) was going: +1 prograde (toward +angle), -1
    the other way. Its pool's slot still holds where it was and how fast, until a later spawn takes
    the slot, so the slot is found by its place. Where none is found (the slot was taken again in
    the same frame), or the body fell straight in, the stream goes prograde, as the disk turns."""
    hit = np.flatnonzero((pool.pos[:, 0] == x) & (pool.pos[:, 1] == z) & ~pool.alive)
    if hit.size:
        vx, vz = pool.vel[hit[0]]
        turn = x * float(vz) - z * float(vx)
        if turn != 0.0:
            return 1.0 if turn > 0.0 else -1.0
    return 1.0


def _ribbon(pts: np.ndarray, age, life, thrust, run, rgb) -> np.ndarray:
    """Flat-ended strokes from point to point along pts, which add up to one smooth ribbon (round
    capsules overlapped at every joint, and the overlaps showed as a string of beads). Brightness
    and width follow the newer end, so the head is the brightest."""
    a, b = pts[:-1], pts[1:]
    same = run[:-1] == run[1:]
    d = b - a
    dist = np.hypot(d[:, 0], d[:, 1])
    good = same & (dist > TRAIL_MIN_SEG) & np.isfinite(dist)
    if not bool(good.any()):
        return rows(0)
    a, b, d, dist = a[good], b[good], d[good], dist[good]
    age_n = age[1:][good]
    life_n = np.maximum(life[1:][good], 1e-6)
    level = np.minimum(np.maximum(thrust[1:][good], 0.0), TRAIL_THRUST_CAP)
    fade = np.clip(1.0 - age_n / life_n, 0.0, 1.0) ** TRAIL_FADE_POW
    vis = fade > 0.03
    if not bool(vis.any()):
        return rows(0)
    a, b, d, dist, fade, level = a[vis], b[vis], d[vis], dist[vis], fade[vis], level[vis]
    half_w = (TRAIL_WIDTH + TRAIL_WIDTH_THRUST * level) * (TRAIL_THIN + (1.0 - TRAIL_THIN) * fade)
    share = TRAIL_IDLE_SHARE + (1.0 - TRAIL_IDLE_SHARE) * (level / TRAIL_THRUST_CAP)
    peak = TRAIL_HEAD / max(float(np.max(np.asarray(rgb, dtype=np.float64))), 1e-6)
    scale = peak * share * fade
    colour = np.asarray(rgb, dtype=np.float32) * scale[:, None]
    out = rows(len(a))
    out[:, 0:2] = (a + b) * 0.5
    out[:, 2] = dist * 0.5
    out[:, 3] = half_w
    out[:, 4] = np.arctan2(d[:, 1], d[:, 0])
    out[:, 5] = STROKE
    out[:, 6:9] = colour
    out[:, 10] = TRAIL_HALO[0]
    out[:, 11] = TRAIL_HALO[1]
    return out
