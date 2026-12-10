"""A simple pilot for tests, checks and demos: it holds an orbit and shoots the nearest enemy.

It reads the world as a player would (where things are and how they move) and returns Actions.
It isn't clever: it doesn't dodge, and it leads its shots only for straight-line motion. Shots
fall round the hole, so from far away they miss; a target that far off is chased instead (the
orbit moves out or in to the target's distance from the hole), so it ends up alongside. Without
that, a gunner circling close to a grown hole once outlived an hour of shooting from the far side.

While the debris belt has rocks and `rocks` is left on, it will not chase a target through the
stream. It slides along the orbit to a gap (or shoots the rock in the way) and only then crosses.
`rocks=False` is the rock-blind pilot. With no rock alive the two return the same Actions, so the
classic game and sector 1 are unchanged.

While the pulsar's beam is on and `beam` is left on, it reads the beam the way the warning draws
it (_dodge_beam). From the warning on it runs out of the strip the sweep will cross, past where
it stops, or holds the shadow behind the hole if it is already there. Between sweeps it flies as
above, except to step back inside the wall or out from the hole. `beam=False` is the beam-blind
pilot. With the beam off the two return the same Actions, so every other sector is unchanged.

While a Shade (sector 3's boss) is alive and `shade` and `beam` are left on, it fights it the way
the fight is meant (_fight_shade): while the Shade hides from a sweep in the hole's shadow it aims
at it, and once it is itself clear of the sweep, beyond where it stops, it flies abeam of the
Shade's place in the lane, so its shots push the Shade across the lane into the light; while the
Shade is bared it aims at it and, between sweeps, flies alongside it. `shade=False`, or `beam=False`, is the pilot without that. With no
Shade alive they return the same Actions.

While the companion hole is in and `companion` is left on, it chases no farther out than
COMPANION_MARGIN inside the companion's circle, and backs away from the companion itself, more
the closer it is, boosting when it is close (_avoid_companion). With the companion away the two
return the same Actions.

The second weapon (phase 4, step 1): autopilot() is a thin wrapper round _fly(), the pilot above,
so every return of it, the Shade pilot's included, goes through the weapon's decision. At the
weapon pick it takes the card it is told to (`arm`; None takes the first, the pulse). With a
weapon it presses the button, after its aim and fire are chosen, when that weapon's own test says
so (pulse.wanted, lance.wanted), only with a charge ready, and never two steps running, so the
world sees each press. With no weapon taken and none on offer it returns _fly()'s Actions
themselves.
"""
from __future__ import annotations

import dataclasses
import math

import numpy as np

from . import beam as pulsar
from . import bosses, debris, lance, pulse, weapons
from . import companion as second_hole
from .actions import Actions
from .kinds import SHADE

CHASE = 30.0          # u: a nearest enemy farther away than this is chased
CHASE_MIN_R = 18.0    # u: the closest to the hole it goes chasing (the smallest orbit a gunner picks)
ORBIT_BAND = 8.0      # u off the orbit where the prograde push has faded to nothing
CROSS_CLEAR = 0.46    # radians of spare gap, past the hull and the rock, wanted before a crossing
HOLD_OFF = 7.0        # u inside or outside the belt where it waits for a gap
PARK = 4.5            # u: a chased orbit this close to the belt is flown from the near side instead
SLIDE = 0.36          # along-orbit thrust toward a gap (full thrust would kill the orbit)
DODGE_GAP = 2.4       # u of air between the hull and a rock before it shoves away
RADIAL_CAP = 12.0     # u/s toward the belt: any faster, and it brakes before it arrives
COMPANION_MARGIN = 20.0   # u inside the companion's circle: the farthest out it flies while the companion is in
COMPANION_CLEAR = 18.0    # u from the companion, looking ahead: closer than this it backs away
COMPANION_BOOST = 11.0    # u from the companion, looking ahead: closer than this it backs away at full boost
COMPANION_LOOK = 0.6      # s it looks ahead along the speed it is closing on the companion at
SHADE_CLEAR = 1.0         # u past _dodge_beam's own margin beyond the sweep's end before it turns to the Shade
SHADE_STAND = 3.0         # u past that margin: where it stands, abeam of the Shade, to push it out of the lane
SHADE_NEAR = 0.3          # of full thrust for each u it is from that place...
SHADE_SLOW = 0.12         # ...less this for each u/s of speed, so it stops there
SHADE_HARD = 2.5          # times full thrust wanted there: past this it boosts
SHADE_TRAIL = 10.0        # u farther out than a bared Shade that it flies round after it
SHADE_CATCH = 1.0         # 1/s: turning rate added for each radian the Shade is ahead of it round the hole
SHADE_PACE = 45.0         # u/s: the fastest it flies round after it
SHADE_MATCH = 0.1         # of full thrust along the orbit for each u/s it is off that pace


WANTED = {weapons.PULSE: pulse.wanted, weapons.LANCE: lance.wanted}     # each weapon's own test of when to press


def autopilot(world, *args, arm: str | None = None, **kwargs) -> Actions:
    """This step's Actions: _fly's (the same arguments: orbit, reach, chase, rocks, beam, companion,
    shade), then the second weapon's. With `arm` among the cards on offer (the weapon pick) it
    takes that card; otherwise it picks as _fly does, the first. With a weapon taken, a ship out
    and the run not over, it presses the weapon's button when the weapon's test wants it
    (WANTED), a charge is ready and the button wasn't held last step. With no weapon taken and
    none on offer, the Actions are _fly's own, untouched."""
    act = _fly(world, *args, **kwargs)
    if arm is not None and arm in world.offers:
        act = dataclasses.replace(act, pick=world.offers.index(arm))
    if world.weapon is None or not world.player_alive or world.game_over:
        return act
    if world.charges > 0 and not world.weapon_held and WANTED[world.weapon](world, act):
        act = dataclasses.replace(act, weapon=True)
    return act


def _fly(world, orbit: float = 28.0, reach: float = 70.0, chase: float = CHASE,
         rocks: bool = True, beam: bool = True, companion: bool = True, shade: bool = True) -> Actions:
    """This step's Actions: keep about `orbit` u from the hole (or the chased target's distance), and
    fire at the nearest enemy within `reach` u. Between sectors it takes the first upgrade offered,
    so checks repeat. With rocks alive and `rocks` left on, it crosses the belt only through a gap.
    With the beam on and `beam` left on, it gets out of the beam's way. With the companion in and
    `companion` left on, it keeps clear of the companion. With a Shade alive and `shade` and `beam`
    left on, it knocks the Shade out of the hole's shadow and shoots it while it is bared."""
    pick = 0 if world.offers else None
    if not world.player_alive:
        return Actions(pick=pick)
    p, v = world.ship.pos[0], world.ship.vel[0]
    aim, fire = None, False
    idx = world.enemies.live()
    if idx.size:
        d = world.enemies.pos[idx] - p
        dist = np.hypot(d[:, 0], d[:, 1])
        k = int(np.argmin(dist))
        lead = dist[k] / world.tuning.shot_speed             # seconds for a shot to get there
        aim = d[k] + (world.enemies.vel[idx[k]] - v) * lead
        fire = bool(dist[k] < reach)
        if dist[k] > chase:
            orbit = max(float(np.hypot(*world.enemies.pos[idx[k]])), CHASE_MIN_R)
    near_second = companion and second_hole.active(world.companion)
    if near_second:
        orbit = min(orbit, second_hole.ORBIT * world.rs - COMPANION_MARGIN)
    # A target that sits in the stream is shot from the near side. Parking on its radius
    # would hold the ship among the rocks.
    if rocks and world.rocks.alive.any() and abs(orbit - debris.BELT_RADIUS) < PARK:
        solid = debris.solid(world.rocks)
        if solid.size and debris.herded(world.rocks, solid).any():
            here = math.hypot(float(p[0]), float(p[1]))
            orbit = (debris.BELT_RADIUS - HOLD_OFF) if here < debris.BELT_RADIUS else (debris.BELT_RADIUS + HOLD_OFF)
    r = max(math.hypot(p[0], p[1]), 1e-6)
    out = p / r
    along = np.array([-p[1], p[0]]) / r                     # prograde, the way the hole's orbits turn
    # The prograde push fades out far from the orbit. At full push the ship can lock into a fast
    # circle where all of its inward thrust goes into turning, and it never gets back to the orbit.
    push = 0.6 * max(0.0, 1.0 - abs(r - orbit) / ORBIT_BAND)
    move = along * push - out * float(np.clip((r - orbit) * 0.15, -1.0, 1.0))
    if aim is None:
        aim = along
    if rocks and world.rocks.alive.any():
        move, aim, fire = _avoid_rocks(world, p, move, aim, fire, orbit)
    if near_second:
        move, boost = _avoid_companion(world, p, move)
        act = Actions(move=(float(move[0]), float(move[1])), aim=(float(aim[0]), float(aim[1])), fire=fire,
                      boost=boost, pick=pick)
    else:
        act = Actions(move=(float(move[0]), float(move[1])), aim=(float(aim[0]), float(aim[1])), fire=fire, pick=pick)
    if beam and world.beam.phase != pulsar.OFF:
        act = _dodge_beam(world, act)
    if shade and beam and idx.size:
        shades = idx[world.enemies.kind[idx] == SHADE]
        if shades.size:
            return _fight_shade(world, act, int(shades[0]), reach)
    return act


def _avoid_companion(world, p, move) -> tuple[np.ndarray, bool]:
    """Back away from the companion hole. Its distance is taken COMPANION_LOOK seconds ahead at
    the speed the ship is closing on it. From COMPANION_CLEAR in, a growing share of the stick
    points straight away from it, all of it at COMPANION_BOOST, where the boost comes on too."""
    state = world.companion
    d = np.asarray(p, dtype=float) - second_hole.place(state, world.rs)
    dist = max(math.hypot(float(d[0]), float(d[1])), 1e-6)
    rel = world.ship.vel[0] - second_hole.velocity(state, world.rs, world.gm)
    closing = max(0.0, -float(d @ rel) / dist)
    ahead = dist - closing * COMPANION_LOOK
    if ahead >= COMPANION_CLEAR:
        return move, False
    weight = float(np.clip((COMPANION_CLEAR - ahead) / (COMPANION_CLEAR - COMPANION_BOOST), 0.0, 1.0))
    return move * (1.0 - weight) + d / dist * weight, ahead < COMPANION_BOOST


def _clearance(angle: float, wall: np.ndarray, wall_rad: np.ndarray, ship_r: float) -> float:
    """Radians to spare on the radial line at `angle`. Negative means a rock stands in it."""
    ra = np.arctan2(wall[:, 1], wall[:, 0])
    sep = np.abs((ra - angle + np.pi) % (2.0 * np.pi) - np.pi)
    need = (wall_rad + ship_r + 0.85) / np.maximum(np.hypot(wall[:, 0], wall[:, 1]), 1.0)
    return float(np.min(sep - need))


def _gap_center(ship_a: float, wall: np.ndarray, wall_rad: np.ndarray, ship_r: float) -> float | None:
    """The middle of the wide gap nearest this heading, or None when nothing is wide enough.

    A packed ring (the cost check fills the pool) has no gap at all: say so from the gaps
    between neighbours, and skip the angle search."""
    ra = np.arctan2(wall[:, 1], wall[:, 0])
    order = np.argsort(ra)
    ra, rad = ra[order], wall_rad[order]
    rr = np.maximum(np.hypot(wall[order, 0], wall[order, 1]), 1.0)
    gap = np.diff(ra, append=ra[0] + 2.0 * math.pi)
    edge = (rad + np.roll(rad, -1) + 2.0 * ship_r + 1.7) / np.minimum(rr, np.roll(rr, -1))
    if float(np.max(gap - edge)) < 2.0 * CROSS_CLEAR:
        return None
    das = np.linspace(-math.pi, math.pi, 48, endpoint=False)
    ra = np.arctan2(wall[:, 1], wall[:, 0])
    sep = np.abs((ra[None, :] - (ship_a + das)[:, None] + math.pi) % (2.0 * math.pi) - math.pi)
    need = (wall_rad + ship_r + 0.85) / np.maximum(np.hypot(wall[:, 0], wall[:, 1]), 1.0)
    clears = (sep - need[None, :]).min(axis=1)
    safe = np.flatnonzero(clears >= CROSS_CLEAR)
    if safe.size == 0:
        return None
    nearest = safe[int(np.argmin(np.abs(das[safe])))]
    delta = np.abs((das[safe] - das[nearest] + math.pi) % (2.0 * math.pi) - math.pi)
    near = safe[delta <= 1.3]
    return float(das[near[int(np.argmax(clears[near]))]])


def _brake(v_rad: float, on_inside: bool) -> float | None:
    """Inward-positive thrust that bleeds speed toward the belt, or None when already slow enough."""
    if on_inside and v_rad > RADIAL_CAP:
        return float(np.clip((v_rad - RADIAL_CAP) / 6.0, 0.0, 1.0))
    if (not on_inside) and v_rad < -RADIAL_CAP:
        return float(np.clip((v_rad + RADIAL_CAP) / 6.0, -1.0, 0.0))
    return None


def _avoid_rocks(world, p, move, aim, fire, orbit):
    """Keep the ship off the stream. The no-rock result is what the caller already computed.

    A crossing waits for a wide gap (the open side of the belt, not a slot between two rocks)
    and is flown radially, no faster than RADIAL_CAP. Until that gap is on the ship's line, it
    holds off the belt and slides toward the gap, or shoots the rock in the way. Speed it already
    has toward the rocks is braked, so a chase doesn't punch through the stream.

    Only the rocks a herd holds make a belt. Free ones (the Giant's pieces) are only dodged."""
    idx = debris.solid(world.rocks)
    if idx.size == 0:
        return move, aim, fire
    pos, rad = world.rocks.pos[idx], world.rocks.radius[idx]
    ship_r = world.tuning.ship_radius
    held = debris.herded(world.rocks, idx)
    if held.any():
        move, aim, fire = _keep_off_belt(world, p, move, aim, fire, orbit, pos[held], rad[held], ship_r)
    rel = pos - p
    dist = np.hypot(rel[:, 0], rel[:, 1])
    gap = dist - rad - ship_r
    k = int(np.argmin(gap))
    if gap[k] < DODGE_GAP:
        away = -rel[k] / max(float(dist[k]), 1e-6)
        weight = float(np.clip((DODGE_GAP - gap[k]) / DODGE_GAP, 0.0, 1.0))
        move = move * (1.0 - weight) + away * weight
        if gap[k] < 1.1:
            aim = rel[k]
            fire = True
    return move, aim, fire


def _keep_off_belt(world, p, move, aim, fire, orbit, pos, rad, ship_r):
    """_avoid_rocks' belt crossing, on the belt's rocks pos, rad."""
    r = max(math.hypot(float(p[0]), float(p[1])), 1e-6)
    out = p / r
    along = np.array([-p[1], p[0]]) / r
    belt = debris.BELT_RADIUS
    ship_a = math.atan2(float(p[1]), float(p[0]))
    rr = np.maximum(np.hypot(pos[:, 0], pos[:, 1]), 1.0)
    band = np.abs(rr - belt) < 8.0
    wall, wall_rad = (pos[band], rad[band]) if band.any() else (pos, rad)
    on_inside = r < belt
    crossing = (on_inside and orbit > belt + 2.0) or (not on_inside and orbit < belt - 2.0)
    clear = _clearance(ship_a, wall, wall_rad, ship_r)
    v_rad = float(np.dot(world.ship.vel[0], out))
    brake = _brake(v_rad, on_inside)
    if crossing and clear < CROSS_CLEAR:
        hold = (belt - HOLD_OFF) if on_inside else (belt + HOLD_OFF)
        chosen = _gap_center(ship_a, wall, wall_rad, ship_r)
        ra = np.arctan2(wall[:, 1], wall[:, 0])
        dang = (ra - ship_a + math.pi) % (2.0 * math.pi) - math.pi
        k = int(np.argmin(np.abs(dang)))
        if chosen is None:
            aim = wall[k] - p
            fire = True
            chosen = -math.copysign(0.55, float(dang[k]))
        elif clear < 0.08 and float(np.hypot(*(wall[k] - p))) < 24.0:
            aim = wall[k] - p          # widen the gap on the way to it
            fire = True
        cmd = 1.0 if on_inside else -1.0
        if abs(r - belt) >= 3.2:
            cmd = brake if brake is not None else float(np.clip((r - hold) * 0.4, -1.0, 1.0))
        move = along * float(np.clip(chosen * 0.9, -SLIDE, SLIDE)) - out * cmd
    elif crossing and brake is not None:
        move = -out * brake
    elif crossing:
        # The line is clear. Cross radially, at the usual gentle gain, so the orbit's slide
        # doesn't walk into the next rock.
        move = -out * float(np.clip((r - orbit) * 0.15, -1.0, 1.0))
    elif brake is not None:
        move = -out * brake
    return move, aim, fire


def _dodge_beam(world, base: Actions) -> Actions:
    """The beam is on: base (what the pilot would do without it) with the stick taken over where
    the beam needs it. Aim, fire and the upgrade pick stay base's. Taken unchanged from the
    beam's own pilot (its beam_pilot).

    A wait has not chosen the next sweep's angle, so the pilot flies as base does then, except to
    step back inside the wall or out from the hole: the wall shoves an outside ship straight in,
    and that path falls in. From the warning on, through the sweep, it does not hand the stick
    back, since base's orbit runs back into the strip. It reads the same things the warning draws.
    The sweep travels from `start` to `end`, and past `end`, by half the band and a ship's width,
    the light never arrives. The axis just behind the hole is the shadow. If the ship is already
    in that shadow it stays there. Otherwise it boosts to the safe side of `end`, and while it is
    still near the hole it bears downstream as well, so the path across the strip does not skim
    the horizon."""
    state = world.beam
    rs = float(world.rs)
    pos = world.ship.pos[0]
    radius = max(math.hypot(float(pos[0]), float(pos[1])), 1e-6)
    arena = world.tuning.arena_radius
    outward = pos / radius
    # The gap between sweeps. Nothing is drawn yet. Only correct a ship the last escape
    # left on the wall or against the hole; both of those paths fall in.
    if state.phase == pulsar.WAIT:
        if radius < 12.0:
            return _steer(base, outward, True)
        if radius > arena - 4.0:
            return _steer(base, -outward, radius > arena)
        return base

    travel_dir = pulsar.direction(state)
    across = pulsar.across(state)
    along = float(pos @ travel_dir)
    offset = float(pos @ across)
    travel = 1.0 if state.end >= state.start else -1.0
    margin = 0.5 * pulsar.WIDTH + world.tuning.ship_radius + 2.5
    past = (offset - state.end) * travel > margin
    vel = world.ship.vel[0]
    # A fast slide across the axis is an escape that clipped the shadow, not a decision to stay.
    crossing = float(vel @ across) * travel > 8.0
    in_shadow = (along > 4.0 * rs and abs(offset) < 1.05 * rs and radius > 5.0 * rs and not crossing)
    gentle = False

    if radius > arena - 6.0 and not in_shadow:
        # Stay inside the wall. Past it, the wall shoves the ship at the hole.
        tangent = np.array([-float(outward[1]), float(outward[0])])
        if float(tangent @ across) * travel < 0.0:
            tangent = -tangent
        desired = tangent * 0.5 - outward * (1.0 if radius > arena else 0.3)
        boost = radius > arena - 1.0
    elif in_shadow:
        # Sit well out on the axis. Closer in, the hold's own path falls into the hole. Partial
        # thrust: a full boost here points along the orbit and walks out of the shadow.
        target = travel_dir * (10.0 * rs)
        if radius < 5.0 * rs:
            desired = outward
            boost = True
        else:
            desired = (target - pos) * 0.35 - vel * 0.12
            boost = abs(offset) > 0.5 * rs
            gentle = True
    elif past:
        # Cleared. One more nudge off the edge, then stop: more thrust walks out through the wall.
        if (offset - state.end) * travel < margin + 6.0:
            desired = across * travel
            boost = True
        elif float(vel @ across) * travel < 2.0:
            desired = across * travel * 0.35
            boost = False
            gentle = True
        else:
            desired = np.zeros(2)
            boost = False
    else:
        if radius < max(8.0, 4.0 * rs):
            desired = outward
        elif abs(along) < 16.0:
            # Purely sideways from in front of the hole passes through it.
            bear = 1.0 if along >= 0.0 else -1.0
            desired = across * travel + travel_dir * bear
        else:
            desired = across * travel
        boost = True

    return _steer(base, desired, boost, gentle)


def _steer(base: Actions, desired, boost: bool, gentle: bool = False) -> Actions:
    """Full thrust along desired, or the vector as given when gentle (a short move is partial)."""
    desired = np.asarray(desired, dtype=float)
    length = math.hypot(float(desired[0]), float(desired[1]))
    if length < 1e-6:
        move = (0.0, 0.0)
    elif gentle and length < 1.0:
        move = (float(desired[0]), float(desired[1]))
    else:
        desired = desired / length
        move = (float(desired[0]), float(desired[1]))
    return Actions(move=move, aim=base.aim, fire=base.fire, boost=bool(boost), pick=base.pick)


def _fight_shade(world, base: Actions, k: int, reach: float) -> Actions:
    """A Shade (enemy slot k) is alive: base (what the pilot would do without this) with the aim
    taken over while the Shade hides or is bared, and the stick too once the ship is clear of the
    sweep the Shade is hiding from.

    Shielded and in the open, the Shade is not worth a shot: base flies and fights the rest of the
    wave. Hiding (from the warning to the sweep's end), it is the target: every hit pushes it, and
    out of the lane the light burns its shield off. The push that counts is the one across the
    lane, toward the side the sweep comes from, where the light arrives first. So the ship gets
    clear of the sweep as base does (beyond where it stops: _dodge_beam), and from there it flies
    to stand abeam of the Shade, level with it along the beam and no nearer the strip than
    SHADE_STAND past the margin, and fires across the lane. Bared, the Shade is the target for as
    long as it lasts, and once the sweep is over the ship flies alongside it, SHADE_TRAIL farther
    out, as it runs round its ring."""
    pool = world.enemies
    bared = bool(bosses.shade_bared(pool, [k])[0])
    hiding = bool(bosses.shade_hiding(pool, [k])[0])
    if not (bared or hiding):
        return base
    p, v = world.ship.pos[0], world.ship.vel[0]
    d = pool.pos[k] - p
    dist = math.hypot(float(d[0]), float(d[1]))
    aim = d + (pool.vel[k] - v) * (dist / world.tuning.shot_speed)
    act = Actions(move=base.move, aim=(float(aim[0]), float(aim[1])), fire=dist < reach, boost=base.boost,
                  pick=base.pick)
    state = world.beam
    if not hiding:
        if state.phase in (pulsar.WARN, pulsar.SWEEP):
            return act                              # a sweep is still on: base keeps the ship out of it
        # Bared, it runs on round its ring: fly round after it, SHADE_TRAIL farther out, never
        # across the hole. Along the orbit, its own turning rate and then some toward its bearing;
        # along the radius, base's own gentle hold.
        q, qv = pool.pos[k], pool.vel[k]
        ring = max(math.hypot(float(q[0]), float(q[1])), 1e-6)
        r = max(math.hypot(float(p[0]), float(p[1])), 1e-6)
        out = p / r
        along = np.array([-p[1], p[0]]) / r
        rate = (float(q[0]) * float(qv[1]) - float(q[1]) * float(qv[0])) / (ring * ring)
        ahead = (math.atan2(float(q[1]), float(q[0])) - math.atan2(float(p[1]), float(p[0])) + math.pi) \
            % (2.0 * math.pi) - math.pi
        pace = float(np.clip(r * (rate + SHADE_CATCH * ahead), -SHADE_PACE, SHADE_PACE))
        move = along * float(np.clip((pace - float(v @ along)) * SHADE_MATCH, -1.0, 1.0)) \
            - out * float(np.clip((r - (ring + SHADE_TRAIL)) * 0.15, -1.0, 1.0))
        return _steer(act, move, False, gentle=True)
    across = pulsar.across(state)
    travel_dir = pulsar.direction(state)
    travel = 1.0 if state.end >= state.start else -1.0
    margin = 0.5 * pulsar.WIDTH + world.tuning.ship_radius + 2.5          # _dodge_beam's
    clear = (float(p @ across) - state.end) * travel - margin
    if clear < SHADE_CLEAR:
        return act                                  # still in the sweep's way: base is getting out of it
    stand = travel_dir * float(pool.pos[k] @ travel_dir) + across * (state.end + travel * (margin + SHADE_STAND))
    want = (stand - p) * SHADE_NEAR - v * SHADE_SLOW
    hard = math.hypot(float(want[0]), float(want[1])) > SHADE_HARD      # still fast from its escape: brake on the boost
    return _steer(act, want, hard, gentle=True)
