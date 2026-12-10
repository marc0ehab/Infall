"""Enemy kinds and how they fly: the drone, the dart, the gunner and the brute.

- DRONE chases the ship with weak engines, so it is easy to lure into the hole.
- DART circles the ship, winds up, then dashes along a locked line the player can dodge.
- GUNNER holds a circular prograde orbit and fires slow slugs that fall around the hole.
- BRUTE is heavy and rams; each of the player's hits shoves it, so it can be pushed into the hole.

The bosses (kinds.BOSS_KINDS) are enemies too: their numbers are in STATS with the rest, and
spawn(), steer() and hit() hand their slots on to bosses.py, which flies them.

How World uses this module, each step:
1. spawn() for each enemy the wave director sends in;
2. steer() gives every live enemy's thrust and the shots they fire;
3. World moves everything under gravity, then calls drag();
4. hit() when the player's shots strike enemies, before their hit points drop.

steer() returns engine thrust only (World adds gravity), and changes only each enemy's angle,
state, timer and aux, and Context.events. Each kind is steered on all its slots at once with numpy.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from . import beam as pulsar
from . import gravity
from .kinds import (ALL_ENEMY_KINDS, BOSS_KINDS, BRUTE, DART, DART_CRUISE, DART_DASH, DART_RECOVER, DART_WINDUP,
                    DRONE, GIANT, GUNNER, ORBITER, SHADE, SLUG)
from .pool import Pool


@dataclass(frozen=True)
class KindStats:
    radius: float           # collision radius (u)
    hp: float               # hits from the player's shots to destroy it
    score: int              # points for destroying it; luring it into the hole pays Tuning.swallow_bonus x this
    contact_damage: int     # hull lost when it touches the ship
    survives_contact: bool  # False: it is destroyed when it touches the ship (no points)
    knockback: float        # u/s added along a player's shot direction for each hit
    thrust: float           # strongest engine push (u/s^2)
    drag: float             # velocity lost per second, as a rate (v *= exp(-drag * dt))


@dataclass(frozen=True)
class BulletStats:
    radius: float           # collision radius (u)
    life: float             # seconds before it fades
    damage: int             # hull lost when it hits the ship


# Every number that sets how the enemies play.
STATS: dict[int, KindStats] = {
    DRONE: KindStats(radius=1.1, hp=2, score=100, contact_damage=1, survives_contact=False,
                     knockback=3.0, thrust=18.0, drag=0.6),
    DART: KindStats(radius=0.9, hp=1, score=150, contact_damage=1, survives_contact=False,
                    knockback=2.0, thrust=150.0, drag=0.9),     # thrust is the dash's; it cruises at a fraction
    GUNNER: KindStats(radius=1.3, hp=4, score=250, contact_damage=1, survives_contact=False,
                      knockback=1.5, thrust=24.0, drag=0.5),
    BRUTE: KindStats(radius=2.2, hp=16, score=600, contact_damage=2, survives_contact=True,
                     knockback=1.6, thrust=9.0, drag=0.3),
    # Shots can't destroy it (endless hit points). knockback stays 0 so a hit is not shoved along
    # the shot: bosses.py lowers the orbit it holds, and near the line pushes the body inward.
    # Its score is paid when the hole swallows it, times Tuning.swallow_bonus.
    ORBITER: KindStats(radius=2.6, hp=math.inf, score=2500, contact_damage=2, survives_contact=True,
                       knockback=0.0, thrust=60.0, drag=0.0),
    # hp is its core's: a hit takes off only the share bosses.py lets through its armour (enemies.hit
    # returns it), enough that some is left to shoot once it is bare. Too heavy for a shot to push.
    # Shooting its core through pays its score. Its thrust, the Orbiter's, cancels the companion's
    # pull at its closest (about 24 u/s^2) and still turns a ram toward it away.
    GIANT: KindStats(radius=4.0, hp=120.0, score=4000, contact_damage=2, survives_contact=True,
                     knockback=0.0, thrust=60.0, drag=0.0),
    # Its shield takes every hit until a sweep of the pulsar's beam burns it off (bosses.py); then
    # shots take hit points. knockback stays 0: bosses.py pushes it (SHADE_PUSH). Its radius leaves it
    # room in the hole's shadow beside a ship at every level's sector-3 hole. Its thrust is more than
    # the Orbiter's 60 because it hovers in the shadow, with no orbit to carry it: 24 u out, gravity
    # alone is 22 u/s^2 at r_s 2.5, and the rest must stop a 22 u/s shove at the hole (the beam's and
    # a ram's together) and still run it half round its ring inside a warning. Its hit points are
    # three to five bares' worth for the autopilot (15 to 40 a bare, tools/check_shade.py), so the
    # fight is several sweeps long; the stand-in's 30 went in one or two.
    SHADE: KindStats(radius=1.8, hp=85.0, score=3000, contact_damage=2, survives_contact=True,
                     knockback=0.0, thrust=90.0, drag=0.0),
}
BULLETS: dict[int, BulletStats] = {
    SLUG: BulletStats(radius=0.45, life=4.0, damage=1),
}
ENTRY_PROGRADE = 6.0        # u/s along the orbit when an enemy enters the arena
ENTRY_INWARD = 4.0          # u/s toward the hole when it enters

# Every kind (except the drone, which always heads inside anyway)
RETURN_MARGIN = 6.0         # u past the arena's wall before an enemy turns back
RETURN_THRUST = 10.0        # u/s^2 toward the hole while it is out there

# DRONE: no numbers of its own beyond STATS
DRONE_IDLE_PULL = 0.3       # with no ship, it heads toward -this x its own position (the stand-in's rule)
DRONE_HEADING_LEAD = 0.4    # heading = velocity + this x thrust (s)

# DART
DART_RING = 22.0            # u from the ship that it circles at
DART_IDLE_RING = 30.0       # u from the hole that it circles at when there is no ship
DART_CRUISE_FRACTION = 0.25 # share of its thrust it cruises with
DART_CRUISE_SPEED = 14.0    # u/s sideways around the ring
DART_RING_GAIN = 1.5        # u/s of speed toward the ring for each u off it
DART_RING_SPEED = 20.0      # u/s, the most speed toward the ring
DART_CRUISE_RESPONSE = 4.0  # u/s^2 of thrust for each u/s it is off the speed it wants
DART_CRUISE_MIN = 1.5       # s, the shortest cruise
DART_CRUISE_MAX = 3.5       # s, the longest cruise
DART_TRIGGER = 35.0         # u: it winds up only when the ship is this close
DART_WINDUP_TIME = 0.6      # s
DART_LEAD_SPEED = 50.0      # u/s the aim assumes for the dash, to lead a moving ship
DART_BRAKE_GAIN = 6.0       # u/s^2 of braking for each u/s of speed during the wind-up (up to its thrust)
DART_DASH_TIME = 0.35       # s at full thrust: 150 x 0.35 adds about 52 u/s
DART_RECOVER_TIME = 1.2     # s without thrust after a dash

# GUNNER
GUNNER_R_MIN = 18.0         # u, the smallest orbit it picks
GUNNER_R_MAX = 40.0         # u, the largest
GUNNER_R_MIN_RS = 6.0       # x r_s: never orbits closer than this, however big the hole
GUNNER_K_R = 1.0            # u/s^2 of radial thrust for each u off its orbit
GUNNER_D_R = 2.0            # u/s^2 for each u/s of radial speed (2 sqrt(K_R): critically damped)
GUNNER_K_T = 2.0            # u/s^2 for each u/s it is off the circular speed
GUNNER_FIRST_SHOT_MIN = 2.0 # s after arriving before the first shot, at least
GUNNER_FIRST_SHOT_MAX = 3.0
GUNNER_RELOAD_MIN = 1.8     # s between shots, at least
GUNNER_RELOAD_MAX = 2.8
GUNNER_RANGE = 45.0         # u: it fires only when the ship is this close
SLUG_SPEED = 30.0           # u/s

# BRUTE (its phases go in Pool.state)
BRUTE_APPROACH, BRUTE_CHARGE, BRUTE_COOLDOWN = 0, 1, 2
BRUTE_CHARGE_RANGE = 14.0   # u: it charges when the ship is this close
BRUTE_CHARGE_FACTOR = 1.6   # x its thrust while charging
BRUTE_CHARGE_TIME = 1.0     # s
BRUTE_COOLDOWN_FACTOR = 0.5 # x its thrust while cooling down
BRUTE_COOLDOWN_TIME = 2.0   # s


@dataclass
class Context:
    """What the enemies may know about the world this step. Read-only, except events."""
    dt: float                    # the step (s)
    time: float                  # game time (s)
    rs: float                    # the hole's Schwarzschild radius (u)
    gm: float                    # its GM (u^3/s^2), for gravity.circular_speed and the like
    arena_radius: float          # the arena's wall (u)
    ship_pos: np.ndarray         # (2,) the ship's position, meaningless when ship_alive is False
    ship_vel: np.ndarray         # (2,)
    ship_alive: bool
    rng: np.random.Generator     # the world's play generator: the only randomness allowed
    # The difficulty's factors (Tuning's *_scale fields); 1 is Pilot
    speed: float = 1.0           # x drone, dart and brute thrust and the dart's cruise speeds
    fire_rate: float = 1.0       # x how often gunners fire
    slug_speed: float = 1.0      # x SLUG_SPEED
    # The companion as a second hole (World.second, sector 4), or None: its pull is World's to add,
    # but a boss that reads the field around it (the Giant's tides) needs it
    second: gravity.Second | None = None
    # The pulsar's beam (World.beam) while it is on (sector 3, or the sandbox's 7 key), else None: a
    # boss that hides from it (the Shade) reads its phase, timer, angle and offsets, and may call
    # pulsar.strength and pulsar.safe_lane with them. Read-only: beam.update alone moves it.
    beam: pulsar.Beam | None = None
    # What steer() has to tell: (World.EVENT_KINDS entry, x, z, value) for World to turn into
    # events, such as a boss's warnings and its fall
    events: list[tuple[str, float, float, float]] = field(default_factory=list)
    # Pieces a boss sheds this step (the Giant's armour, torn off by the tides), as (x, z, vx, vz,
    # radius), for World to add to its rocks (debris.tear)
    pieces: list[tuple[float, float, float, float, float]] = field(default_factory=list)


@dataclass(frozen=True)
class FireOrder:
    """An enemy shot for World to create: where, how fast, and which kind (kinds.BULLET_KINDS)."""
    x: float
    z: float
    vx: float
    vz: float
    kind: int = SLUG


def _per_kind(field: str, kinds: np.ndarray) -> np.ndarray:
    """One STATS field for each entry of kinds, read from STATS now so live changes count."""
    table = np.zeros(max(ALL_ENEMY_KINDS) + 1)
    for k in ALL_ENEMY_KINDS:
        table[k] = getattr(STATS[k], field)
    return table[kinds]


def _unit(v: np.ndarray, fallback: np.ndarray | None = None) -> np.ndarray:
    """Rows of v scaled to length 1; rows too short to have a direction become fallback (or zero)."""
    n = gravity.radius(v)
    ok = n > 1e-9
    out = np.zeros_like(v)
    out[ok] = v[ok] / n[ok, None]
    if fallback is not None and not ok.all():
        out[~ok] = np.broadcast_to(fallback, v.shape)[~ok]
    return out


def _clamp(v: np.ndarray, most) -> np.ndarray:
    """Rows of v shortened to at most `most` long."""
    n = gravity.radius(v)
    scale = np.minimum(1.0, most / np.maximum(n, 1e-12))
    return v * scale[:, None]


def _face(pool: Pool, sel: np.ndarray, direction: np.ndarray) -> None:
    """Turn enemies sel toward direction; a row with no length keeps its heading."""
    ok = gravity.radius(direction) > 1e-6
    if ok.any():
        pool.angle[sel[ok]] = np.arctan2(direction[ok, 1], direction[ok, 0])


def spawn(pool: Pool, kind: int, pos, ctx: Context) -> int | None:
    """Create one enemy of this kind at pos, entering the arena. Returns its slot, or None if the pool is full."""
    s = STATS[kind]
    p = np.asarray(pos, dtype=float)
    r = max(math.hypot(p[0], p[1]), 1e-9)
    inward = -p / r
    vel = gravity.prograde(p[None, :])[0] * ENTRY_PROGRADE + inward * ENTRY_INWARD
    idx = pool.spawn(1, pos=p, vel=vel, angle=math.atan2(inward[1], inward[0]), radius=s.radius,
                     hp=s.hp, kind=kind)
    if not idx.size:
        return None
    k = int(idx[0])
    if kind == DART:
        pool.state[k] = DART_CRUISE
        pool.timer[k] = ctx.rng.uniform(DART_CRUISE_MIN, DART_CRUISE_MAX)
    elif kind == GUNNER:
        pool.aux[k] = (max(ctx.rng.uniform(GUNNER_R_MIN, GUNNER_R_MAX), GUNNER_R_MIN_RS * ctx.rs), 0.0)
        pool.timer[k] = ctx.rng.uniform(GUNNER_FIRST_SHOT_MIN, GUNNER_FIRST_SHOT_MAX) / ctx.fire_rate
    elif kind == BRUTE:
        pool.state[k] = BRUTE_APPROACH
    elif kind in BOSS_KINDS:
        from . import bosses                     # here: bosses.py builds on this module
        bosses.spawn(pool, k, ctx)
    return k


def steer(pool: Pool, ctx: Context) -> tuple[np.ndarray, list[FireOrder]]:
    """Every live enemy's thrust this step, as a (capacity, 2) array in u/s^2 (zero for free
    slots), and the shots they fire. Also turns each enemy to face where it is going or aiming,
    and moves each one's behaviour on (state, timer, aux)."""
    push = np.zeros((pool.capacity, 2))
    fire: list[FireOrder] = []
    idx = pool.live()
    if idx.size == 0:
        return push, fire
    kind = pool.kind[idx]
    for k, steer_kind in ((DRONE, _steer_drone), (DART, _steer_dart), (GUNNER, _steer_gunner),
                          (BRUTE, _steer_brute)):
        sel = idx[kind == k]
        if sel.size:
            steer_kind(pool, sel, ctx, push, fire)
    boss = np.isin(kind, BOSS_KINDS)
    if boss.any():
        from . import bosses
        bosses.steer(pool, idx[boss], ctx, push, fire)

    # Anything that has drifted well outside the arena comes back (drones always head inside;
    # the bosses find their own way)
    pos = pool.pos[idx]
    r = gravity.radius(pos)
    far = (kind != DRONE) & ~boss & (r > ctx.arena_radius + RETURN_MARGIN)
    if far.any():
        push[idx[far]] -= pos[far] / r[far, None] * RETURN_THRUST
    return push, fire


def _steer_drone(pool: Pool, sel: np.ndarray, ctx: Context, push: np.ndarray, fire: list) -> None:
    """Full thrust straight at the ship; with no ship, toward -0.3 x its own position."""
    pos = pool.pos[sel]
    to = ctx.ship_pos - pos if ctx.ship_alive else -pos * DRONE_IDLE_PULL
    dist = np.maximum(gravity.radius(to), 1e-6)[:, None]
    push[sel] = to / dist * (STATS[DRONE].thrust * ctx.speed)
    heading = pool.vel[sel] + push[sel] * DRONE_HEADING_LEAD
    pool.angle[sel] = np.arctan2(heading[:, 1], heading[:, 0])


def _steer_dart(pool: Pool, sel: np.ndarray, ctx: Context, push: np.ndarray, fire: list) -> None:
    """Cruise around a ring, wind up (brake, aim locked), dash, recover; then cruise again."""
    most = STATS[DART].thrust * ctx.speed
    pos, vel = pool.pos[sel], pool.vel[sel]
    state = pool.state[sel].copy()
    timer = pool.timer[sel] - ctx.dt
    to_ship = ctx.ship_pos - pos
    dist = gravity.radius(to_ship)

    # Move each dart on at most one phase this step, from the phases it started the step in
    up = timer <= 0.0
    wind = (state == DART_CRUISE) & up & ctx.ship_alive & (dist < DART_TRIGGER)
    dash = (state == DART_WINDUP) & up
    rest = (state == DART_DASH) & up
    cruise = (state == DART_RECOVER) & up
    if wind.any():
        lead = ctx.ship_pos + ctx.ship_vel * (dist[wind] / (DART_LEAD_SPEED * ctx.speed))[:, None]
        pool.aux[sel[wind]] = _unit(lead - pos[wind], _unit(to_ship[wind], np.array([1.0, 0.0])))
        state[wind], timer[wind] = DART_WINDUP, DART_WINDUP_TIME
    state[dash], timer[dash] = DART_DASH, DART_DASH_TIME
    state[rest], timer[rest] = DART_RECOVER, DART_RECOVER_TIME
    if cruise.any():
        state[cruise] = DART_CRUISE
        timer[cruise] = ctx.rng.uniform(DART_CRUISE_MIN, DART_CRUISE_MAX, int(cruise.sum()))
    waiting = (state == DART_CRUISE) & (timer < 0.0)
    timer[waiting] = 0.0                         # ready: it winds up as soon as the ship comes close
    aux = pool.aux[sel]

    thrust = np.zeros_like(pos)
    m = state == DART_CRUISE
    if m.any():
        if ctx.ship_alive:
            centre, ring, carry = ctx.ship_pos, DART_RING, ctx.ship_vel
        else:
            centre, ring, carry = np.zeros(2), DART_IDLE_RING, np.zeros(2)
        off = pos[m] - centre
        d = gravity.radius(off)
        out = _unit(off, np.array([1.0, 0.0]))
        side = np.stack([-out[:, 1], out[:, 0]], axis=1)
        ring_speed = DART_RING_SPEED * ctx.speed
        toward = np.clip((d - ring) * DART_RING_GAIN, -ring_speed, ring_speed)
        want = carry - out * toward[:, None] + side * (DART_CRUISE_SPEED * ctx.speed)
        thrust[m] = _clamp((want - vel[m]) * DART_CRUISE_RESPONSE, DART_CRUISE_FRACTION * most)
    m = state == DART_WINDUP
    if m.any():
        thrust[m] = _clamp(-vel[m] * DART_BRAKE_GAIN, most)
    m = state == DART_DASH
    if m.any():
        thrust[m] = aux[m] * most
    # DART_RECOVER: no thrust

    pool.state[sel], pool.timer[sel] = state, timer
    push[sel] = thrust
    locked = (state == DART_WINDUP) | (state == DART_DASH)
    _face(pool, sel, np.where(locked[:, None], aux, vel))


def _steer_gunner(pool: Pool, sel: np.ndarray, ctx: Context, push: np.ndarray, fire: list) -> None:
    """Hold a circular prograde orbit at radius aux[0], and fire a slug at the ship now and then."""
    s = STATS[GUNNER]
    pos, vel = pool.pos[sel], pool.vel[sel]
    r = np.maximum(gravity.radius(pos), 1e-9)
    out = pos / r[:, None]
    along = gravity.prograde(pos)
    v_out = np.einsum("ij,ij->i", vel, out)
    v_along = np.einsum("ij,ij->i", vel, along)
    orbit = np.maximum(pool.aux[sel, 0], GUNNER_R_MIN_RS * ctx.rs)   # also covers gunners made without spawn()
    v_circ = gravity.circular_speed(r, ctx.rs, ctx.gm) if ctx.gm > 0.0 else np.zeros_like(r)
    radial = -GUNNER_K_R * (r - orbit) - GUNNER_D_R * v_out
    # The last term cancels its own drag along the orbit; without it the orbit sags inward
    tangential = GUNNER_K_T * (v_circ - v_along) + s.drag * v_along
    push[sel] = _clamp(out * radial[:, None] + along * tangential[:, None], s.thrust)

    timer = np.maximum(pool.timer[sel] - ctx.dt, 0.0)
    if ctx.ship_alive:
        to_ship = ctx.ship_pos - pos
        dist = gravity.radius(to_ship)
        shoot = np.flatnonzero((timer <= 0.0) & (dist < GUNNER_RANGE))
        if shoot.size:
            slug_speed = SLUG_SPEED * ctx.slug_speed
            lead = ctx.ship_pos + ctx.ship_vel * (dist[shoot] / slug_speed)[:, None]
            aim = _unit(lead - pos[shoot], _unit(to_ship[shoot], np.array([1.0, 0.0])))
            muzzle = pos[shoot] + aim * s.radius
            shot_vel = aim * slug_speed
            for (x, z), (vx, vz) in zip(muzzle, shot_vel):
                fire.append(FireOrder(float(x), float(z), float(vx), float(vz), SLUG))
            timer[shoot] = ctx.rng.uniform(GUNNER_RELOAD_MIN, GUNNER_RELOAD_MAX, shoot.size) / ctx.fire_rate
        _face(pool, sel, to_ship)
    else:
        _face(pool, sel, vel)
    pool.timer[sel] = timer


def _steer_brute(pool: Pool, sel: np.ndarray, ctx: Context, push: np.ndarray, fire: list) -> None:
    """Approach the ship, charge when close, cool down, approach again; coast when there is no ship."""
    s = STATS[BRUTE]
    pos = pool.pos[sel]
    state = pool.state[sel].copy()
    timer = np.maximum(pool.timer[sel] - ctx.dt, 0.0)
    to_ship = ctx.ship_pos - pos
    dist = gravity.radius(to_ship)

    up = timer <= 0.0
    charge = (state == BRUTE_APPROACH) & ctx.ship_alive & (dist < BRUTE_CHARGE_RANGE)
    cool = (state == BRUTE_CHARGE) & up
    again = (state == BRUTE_COOLDOWN) & up
    state[charge], timer[charge] = BRUTE_CHARGE, BRUTE_CHARGE_TIME
    state[cool], timer[cool] = BRUTE_COOLDOWN, BRUTE_COOLDOWN_TIME
    state[again] = BRUTE_APPROACH
    pool.state[sel], pool.timer[sel] = state, timer

    if ctx.ship_alive:
        factor = np.where(state == BRUTE_CHARGE, BRUTE_CHARGE_FACTOR,
                          np.where(state == BRUTE_COOLDOWN, BRUTE_COOLDOWN_FACTOR, 1.0))
        push[sel] = _unit(to_ship) * (factor * (s.thrust * ctx.speed))[:, None]
        _face(pool, sel, to_ship)
    else:
        _face(pool, sel, pool.vel[sel])          # coasting: no thrust


def drag(pool: Pool, ctx: Context) -> None:
    """Slow every live enemy by its kind's drag. World calls this after moving them. A dashing
    dart feels no drag."""
    idx = pool.live()
    if idx.size:
        kind = pool.kind[idx]
        rate = _per_kind("drag", kind)
        rate[(kind == DART) & (pool.state[idx] == DART_DASH)] = 0.0
        pool.vel[idx] *= np.exp(-rate * ctx.dt)[:, None]


def hit(pool: Pool, idx: np.ndarray, shot_vel: np.ndarray, scale: float = 1.0,
        rs: float | None = None) -> np.ndarray:
    """The player's shots (velocities shot_vel, one row per entry of idx) strike enemies idx:
    knock each one along its shot's direction, scale times its kind's knockback (the upgrades'
    Boons.knockback). A boss takes its hits in its own way (bosses.hit), which needs rs, the
    hole's r_s. An index can appear more than once.

    Returns the hit points each hit takes off, for World to subtract: 1, except where a boss
    says less (the Giant's armour lets only a share through to its core)."""
    damage = np.ones(len(idx))
    if len(idx) == 0:
        return damage
    boss = np.isin(pool.kind[idx], BOSS_KINDS)
    if boss.any() and rs is None:
        raise ValueError("enemies.hit: a boss's hit needs the hole's r_s (rs)")
    speed = np.maximum(gravity.radius(shot_vel), 1e-9)[:, None]
    kick = _per_kind("knockback", pool.kind[idx])[:, None]
    np.add.at(pool.vel, idx, shot_vel / speed * kick * scale)
    if boss.any():
        from . import bosses
        damage[boss] = bosses.hit(pool, np.asarray(idx)[boss], shot_vel[boss], scale, rs=rs)
    return damage
