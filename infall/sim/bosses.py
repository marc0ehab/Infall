"""The bosses: how each one flies and what beats it. enemies.py hands their slots to this module.

ORBITER, sector 2's boss (docs/plans/phase-3.md): a heavy ring ship that holds a circular
prograde orbit with its engines. Shots can't destroy it (its hit points are endless). Each hit
knocks the orbit it is trying to hold, R*, inward by KNOCK. Near the line, where the engines'
grip has faded, the same hit also shoves the body inward. The engines can hold a stable orbit.
They cannot hold an unstable one, so once R* drops below the innermost stable circular orbit
(gravity.ISCO, 3 r_s) they give out: one "boss" event with kinds.BOSS_FALLS, a push against its
motion, and the hole swallows it, which pays its score and clears the wave.

The plan put that orbit at 3 r_s itself. It comes in to R0 instead. At 3 r_s it laps the hole
in under a second, against shots at 80 u/s, and the plain autopilot could not keep a sight on
it (the stand-in's note, 08-12-2026). From R0 the lap is slow enough to read, and the gold
line at 3 r_s is the thing the fight pushes it down to. Every number here is a proposal the
user judges in play.

The hole's own well does the teaching. For this gravity the radial stiffness of a circular
orbit is κ² = GM (r − 3 r_s) / (r (r − r_s)³): it vanishes at 3 r_s and turns over below it.
The engines' radial spring is firm at R0, about as stiff as the stand-in's, so the orbit
stays a circle the autopilot can hit. κ² itself peaks near 8 u and collapses only in the
last unit above the line, so the spring fades across that same last stretch (FADE): the
same shove then swings the ship much further, and the throttle opens as the well shallows.
Below the line the spring is not asked to hold: the engines are already out.

A ram can still throw the body at the hole while R* is above the line (world's contact shove,
vel -= away * 10, which this module does not change). If even full outward thrust cannot keep
the body outside the swallow radius, the engines give out anyway, so the fall event always
comes before the hole takes it. The trigger of the fight itself stays R*.

Its Pool fields: state ORBITER_HOLD or ORBITER_FALL; timer: seconds to its next slug; aux[0]:
R*, the orbit it holds (u); aux[1]: seconds left before it starts climbing back.

GIANT, sector 4's boss (docs/plans/phase-3.md): "a huge hulk falling in on a long orbit. Near the
holes, tides tear pieces off it, and they join the debris. Each piece lost bares more of its core,
which you shoot." Built from step 6's stand-in (docs/briefs/giant.md). What it teaches is tides: a
body near a hole is stretched along the line to it, and the stretch, 2 GM / (r - r_s)^3, grows
steeply close in (13 /s^2 at 14 u, 1.2 at 28 u).
- It comes in from the wall to the apoapsis of its long orbit (GIANT_APO), no faster than
  GIANT_DESCENT, with that orbit's angular momentum, so its first fall in matches the orbit: the
  stand-in arrived with more energy than the orbit has (the potential at the wall is above it) and
  dived to about 9 u, where all its armour came off at once.
- On the orbit its engines hold that orbit's energy and angular momentum: angular momentum with
  thrust across its radius, energy with thrust along it, which leaves the angular momentum alone.
  (The stand-in braked along its motion, which took angular momentum off with the energy.)
- Its armour is GIANT_ARMOUR plates round its hull. The tides (gravity.tide, both holes added)
  build up strain wherever they stretch it harder than TEAR_AT, and every TEAR_STRAIN of strain
  tears off the plate nearest one end of the tide's line, the end facing the hole that stretches it
  harder, then the far end, by turns. A plate leaves along that line as a big rock (Context.pieces,
  for World to add with debris.tear) that no herd holds. The deeper the pass, the more plates go.
  TEAR_AT is low enough that the companion's tide tears too, inside 14.9 u of it, where its pull
  is about a third of the engines' thrust.
- Each hit knocks the periapsis it holds down by GIANT_KNOCK (times Boons.knockback), from
  GIANT_PERI to GIANT_PERI_MIN: shooting it early hurries the tides. GIANT_PERI_MIN keeps each
  pass to a few plates (tools/check_giant.py: never more than half of them).
- Its engines cancel the companion's pull first, as far as they reach, so its orbit is the
  hole's alone and only the companion's tide, which no engine can cancel, acts on it.
- Two guards keep the holes off it while its core lives. If, coasting, it would swing inside
  GIANT_GUARD of the hole (a ram can take a third of its angular momentum), or it is inside
  already, its engines burn at full thrust the way that raises its periapsis fastest. If, going
  straight on, it would pass inside GIANT_SHY of the companion within GIANT_LOOK, it thrusts
  straight away from it at full power.
- Its hit points are its core's. While all its armour is on, a hit takes off GIANT_SHARE of a
  point; the share grows to 1 as the armour goes, as the cube of the share gone, so the core
  stays nearly whole until the tides have done most of the work (bosses.hit returns it). When its
  core is shot through it dies as any enemy does, paying its score, and World raises BOSS_FALLS
  first.
- It faces the hole, as a body this close is held by the tides, so its plates keep their places
  round the line to the hole and the drawing can show which are gone.
Its Pool fields: aux[0]: the plates left; aux[1]: the strain toward the next one; state: a bit for
each plate still on (bit k: the plate k/GIANT_ARMOUR of a turn round from its heading); timer: the
periapsis it holds (u).

SHADE, sector 3's boss (docs/briefs/shade.md; the fight built 09-12-2026 from the stand-in). What it
teaches is the hole's shadow: light passing within about 2.6 r_s of the hole falls in, so behind
the hole, along the beam, lies a lane the pulsar's sweeps never burn (beam.safe_lane).
- In the open (between sweeps, with no beam on, or while it is bared) it circles the hole prograde
  on a ring SHADE_RING out, at the ring's orbital speed, so a shot aimed at it falls as it does.
  It fires slugs at the ship as the Orbiter does, whatever else it is doing.
- It hides. From a sweep's warning to its end, while its shield is on, it runs round its ring, the
  quicker way, to the point of the ring on the axis behind the hole, and hovers there in the
  shadow (shade_hiding). Where the hole casts no lane wide enough for it there (_lane_half: a hole
  under about 1.16 r_s, the sandbox's small ones), it has nowhere to hide and stays on its ring.
- Its shield takes every hit (hit returns 0), but each hit pushes the shield, and the Shade with
  it, SHADE_PUSH along the shot, times the upgrades' knockback. Out on the ring its engines shrug
  that off. Near the lane they run quiet: within SHADE_SOFT of the axis they pull it back across
  the lane with no more than SHADE_HOLD, so steady fire from the side slides it out of the shadow
  (measured at r_s 2.5: 3 hits a second never have it out, 5 a second only when begun within about
  2.4 s of the warning, 7 or more begun as it arrives nearly always; a smaller hole's lane is
  narrower and takes less). The
  light reaches the lane's edge first on the side the sweep comes from, so the push that counts
  is toward that side, from a ship standing clear beyond where the sweep stops. The sweep that
  finds it out there burns its shield off (burn, which World calls once a sweep for each boss the
  beam burns): one "shield" event with SHIELD_DOWN, then BARE_TIME s in which each hit takes a
  point, then SHIELD_UP. Bared, it breaks from cover and runs on round its ring until its shield
  is back. Its hit points stay as they were between bares.
- The hole never takes it while its shield is on. The shield takes the part of a shot's push that
  points at the hole (only the rest moves it), and, more than SHADE_ROOM out past its ring, the
  part that points out too, so steady fire from the hole's side can't carry it out of the arena
  (a review of 09-12-2026: twin heavy shots took it past the wall). Its engines hold its distance
  first, with all their thrust, before they hold the lane: enough to stop the beam's shove and a ram together
  (22 u/s inward) well outside where it could no longer hover. Bared, a hit goes through to its
  hull and does not move it; only a ram or the beam's shove can still send it in, which beats it too.
- The fight always ends: each sweep it comes through unburned tires its shield by a point, and with
  no beam on it tires by a point every SHADE_TIRES_ALONE s; at SHADE_TIRES its shield gives out on
  its own, as if burned.
- World raises BOSS_FALLS when it is shot through (as for the Giant) or when the hole takes it.
Everything outside this module reads it through shade_bared, shade_shield, shade_bare_left and
shade_hiding, never through its Pool fields: state: bit 0 (SHADE_BARED) set while its shield is
off, bit 1 (SHADE_SAW_SWEEP) set while it saw a sweep last step, bit 2 (SHADE_HIDING) set while it
runs for the lane or holds it; timer: seconds to its next slug; aux[0]: seconds of bareness left;
aux[1]: how tired its shield is.

How enemies.py and World use this module:
    bosses.spawn(pool, k, ctx)                 # enemies.spawn has just made boss slot k
    bosses.steer(pool, sel, ctx, push, fire)   # every live boss's thrust, slugs, events and pieces
    bosses.hit(pool, idx, shot_vel, scale, rs=rs)   # the player's shots struck bosses idx: returns
                                                    # the hit points each hit takes off
    bosses.burn(pool, idx, events)             # World: the pulsar's beam burned bosses idx this
                                               # sweep: returns the hit points each burn takes off
"""
from __future__ import annotations

import functools
import math

import numpy as np

from . import beam as pulsar
from . import enemies, gravity
from .kinds import BOSS_FALLS, GIANT, ORBITER, SHADE, SHIELD_DOWN, SHIELD_UP, SLUG
from .pool import Pool

# ORBITER
ORBITER_HOLD, ORBITER_FALL = 0, 1   # its phases (Pool.state)
# The fight's length (retuned 09-12-2026; the plain autopilot's clean fight should take 35 to 60 s).
# KNOCK stays: with less per hit the fight stalls where the Orbiter laps the hole as fast as the
# pilot chasing it (R* about 15 to 17 u in wave 10), across the hole from it, and every climb back
# there undoes a pass. A climb back only after a long quiet spell keeps short pauses free, and the
# slower descent from the wall is the opening that the player's hits hurry.
R0 = 22.0                   # u: the orbit it comes in to hold
ARRIVE_SPEED = 2.5          # u/s its orbit comes down from where it entered to R0, less KNOCK for each hit
KNOCK = 0.15                # u its orbit drops for each hit, times the upgrades' Boons.knockback
SHOVE = 0.45                # u/s inward per hit at the line, from none FADE above it as the engines' grip
                            # fades (_grip), times Boons.knockback
REGAIN_DELAY = 6.0          # s after the last hit before it starts climbing back
REGAIN = 0.4                # u/s it climbs back, never above R0, and never back up through the line
FAIL_AT = gravity.ISCO      # x r_s: an orbit below this is unstable, and the engines give out
FADE = 1.8                  # u above the line: grip is full beyond this, and gone on the line
K_FAR, K_NEAR = 4.0, 0.20   # u/s^2 of radial thrust per u off the orbit, at full grip and at the line
D_FAR, D_NEAR = 4.0, 0.12   # u/s^2 per u/s of radial speed (the stand-in's damper up high, ringing at the line)
KT_FAR, KT_NEAR = 4.0, 0.50 # u/s^2 per u/s off the circular speed
FALL_PUSH = 6.0             # u/s^2 against its motion once the engines have failed
SWALLOW = 1.5               # x r_s: Tuning.swallow_factor, the radius the hole takes a body inside
FIRST_SHOT = (3.0, 4.0)     # s after it arrives before its first slug
RELOAD = (1.6, 2.4)         # s between slugs (divided by the difficulty's fire rate)
RANGE = 50.0                # u: it fires only when the ship is this close

# GIANT (built from the stand-in on 09-12-2026; every number is a proposal the user judges in play)
GIANT_ARMOUR = 10           # plates of armour round its hull; the tides tear them off one by one
GIANT_SHARE = 0.05          # of a hit its core takes with all its armour on; all of it once it is bare...
GIANT_SHARE_POWER = 3.0     # ...rising as this power of the share of plates gone (half gone: 0.17)
GIANT_PERI = 17.5           # u: the periapsis of the long orbit it comes in on (tide 6.0 /s^2)...
GIANT_PERI_MIN = 15.0       # ...and the lowest that hits can knock it to (tide 10.4 /s^2)
GIANT_APO = 31.0            # u: its apoapsis (tide 0.9 /s^2), 14 u inside the companion's circle (45 u)
GIANT_KNOCK = 0.01          # u each hit lowers the periapsis it holds, times Boons.knockback
GIANT_DESCENT = 8.0         # u/s: the fastest it comes down from the wall to its apoapsis...
GIANT_CROSS = 1.5           # u/s: ...and the slowest, so it reaches the apoapsis and drops into the orbit
GIANT_K_DESCENT = 0.5       # 1/s: speed inward it wants for each u above its apoapsis
GIANT_K_V = 3.0             # u/s^2 of thrust for each u/s it is off that descent's velocity
GIANT_K_L = 3.0             # 1/s: how fast its tangential thrust takes out an error in angular momentum
GIANT_K_E = 0.4             # u/s^2 of radial thrust for each u^2/s^2 its energy is off the orbit's...
GIANT_V_SOFT = 3.0          # u/s: ...fading out below this radial speed, where radial thrust can't change it
GIANT_GUARD = 12.5          # u: coasting, it would swing inside this (tide 20 /s^2): full thrust to raise it
GIANT_SHY = 12.0            # u from the companion's centre it keeps out of (its pull there 34 u/s^2)...
GIANT_LOOK = 1.0            # s: ...judged by where it would pass closest within this, going straight on
TEAR_AT = 3.0               # 1/s^2: where the tides stretch it harder than this, strain builds (21.4 u
                            # from the hole, 14.9 u from the companion)
TEAR_STRAIN = 3.5           # 1/s: the strain (tide above TEAR_AT, summed over time) that tears one plate
PIECE_KICK = 2.5            # u/s a plate leaves at along the tide's line, on top of the Giant's motion
PIECE_RADIUS = (1.3, 1.7)   # u, chosen per plate
GIANT_PLATES = (1 << GIANT_ARMOUR) - 1   # Pool.state with every plate on

# SHADE (the fight of 09-12-2026, docs/briefs/shade.md; every number is a proposal the user judges in play)
SHADE_BARED = 1             # Pool.state bit: its shield is off
SHADE_SAW_SWEEP = 2         # Pool.state bit: a sweep was on last step
SHADE_HIDING = 4            # Pool.state bit: it is running for the shadow lane, or holding it
SHADE_RING = 24.0           # u: the ring it circles on in the open; it hides where the ring crosses the lane
SHADE_K_R = 2.0             # 1/s: speed toward the ring it wants for each u off it...
SHADE_DESCENT = 14.0        # u/s: ...and the most, which is how fast it comes down from the wall
SHADE_GAIN = 4.0            # u/s^2 of thrust for each u/s it is off the velocity it wants
SHADE_RUN = 36.0            # u/s: the fastest it runs round the ring for the lane
SHADE_BRAKE = 40.0          # u/s^2 it plans to brake with as it comes up on the lane
SHADE_K_LANE = 2.5          # 1/s: within SHADE_SOFT of the lane's axis, speed toward it for each u off it
SHADE_SOFT = 5.0            # u from the axis, round the ring: inside this its engines run quiet...
SHADE_HOLD = 8.0            # u/s^2: ...pulling it back across the lane with no more than this
SHADE_FIRM = 10.0           # u from the axis: from here out its sideways thrust is whole again
SHADE_PUSH = 2.0            # u/s each hit on its shield pushes it along the shot, times Boons.knockback:
                            # only the part that does not point at the hole; bared, a hit does not move it
SHADE_ROOM = 10.0           # u past its ring: farther out a push loses its outward part too, so fire
                            # can't carry it out of the arena (its engines bring it back to the ring)
BARE_TIME = 4.0             # s its shield stays off once a sweep burns it
SHADE_TIRES = 3.0           # its shield gives out on its own at this much tiredness: at the end of the
                            # third sweep it comes through unburned, so the fight always ends
SHADE_TIRES_ALONE = 3.0     # s per point of tiredness while no beam is on (the sandbox): bare every 9 s
SHADE_TURN = 3.0            # u/s: slower than this (hovering in the lane) it keeps its heading


def spawn(pool: Pool, k: int, ctx: enemies.Context) -> None:
    """Set up boss slot k, which enemies.spawn has just made where it enters the arena."""
    if pool.kind[k] == ORBITER:
        r = float(gravity.radius(pool.pos[k:k + 1])[0])
        pool.state[k] = ORBITER_HOLD
        pool.aux[k] = (max(r, R0), 0.0)          # it holds the orbit it came in on, then comes down
        pool.timer[k] = ctx.rng.uniform(*FIRST_SHOT)
    elif pool.kind[k] == GIANT:
        pos = pool.pos[k:k + 1]
        r = float(gravity.radius(pos)[0])
        _, l_orbit = giant_orbit(ctx.rs, ctx.gm)
        pool.aux[k] = (GIANT_ARMOUR, 0.0)
        pool.state[k] = GIANT_PLATES
        pool.timer[k] = GIANT_PERI
        pool.vel[k] = gravity.prograde(pos)[0] * (l_orbit / r)     # the orbit's angular momentum from the start
        enemies._face(pool, np.array([k]), -pos)                    # facing the hole
    elif pool.kind[k] == SHADE:
        pool.state[k] = 0                        # shielded, and it has seen no sweep yet
        pool.aux[k] = (0.0, 0.0)
        pool.timer[k] = ctx.rng.uniform(*FIRST_SHOT)


def steer(pool: Pool, sel: np.ndarray, ctx: enemies.Context, push: np.ndarray,
          fire: list[enemies.FireOrder]) -> None:
    """Thrust, slugs, events and pieces for the live bosses sel, as enemies.steer does for the others."""
    orbiters = sel[pool.kind[sel] == ORBITER]
    if orbiters.size:
        _steer_orbiter(pool, orbiters, ctx, push, fire)
    giants = sel[pool.kind[sel] == GIANT]
    if giants.size:
        _steer_giant(pool, giants, ctx, push)
    shades = sel[pool.kind[sel] == SHADE]
    if shades.size:
        _steer_shade(pool, shades, ctx, push, fire)


def hit(pool: Pool, idx: np.ndarray, shot_vel: np.ndarray, scale: float = 1.0, *, rs: float) -> np.ndarray:
    """The player's shots struck bosses idx (an index can appear more than once); rs is the
    hole's r_s (World.rs), which places the Orbiter's line. Returns the hit points each hit takes
    off: 1 for the Orbiter (whose are endless), and for the Giant the share its armour lets
    through to its core (giant_share). Each hit on a Giant also knocks the periapsis it holds
    down by GIANT_KNOCK x scale (the upgrades' Boons.knockback), no lower than GIANT_PERI_MIN.
    A Shade's shield takes the whole hit, and is pushed SHADE_PUSH x scale along the shot
    (_push_shade); while it is bared (shade_bared), the Shade takes 1 and is not moved."""
    idx = np.asarray(idx)
    damage = np.ones(idx.size)
    kind = pool.kind[idx]
    giant = kind == GIANT
    if giant.any():
        damage[giant] = giant_share(pool, idx[giant])
        giants = idx[giant]
        held = _held_periapsis(pool, giants)            # a Giant made without spawn() holds GIANT_PERI
        pool.timer[giants] = held
        np.subtract.at(pool.timer, giants, GIANT_KNOCK * scale)
        pool.timer[giants] = np.maximum(pool.timer[giants], GIANT_PERI_MIN)
    _hit_orbiter(pool, idx[kind == ORBITER], scale, rs)
    shade = kind == SHADE
    if shade.any():
        damage[shade] = shade_bared(pool, idx[shade]).astype(float)
        _push_shade(pool, idx[shade], np.asarray(shot_vel)[shade], scale)
    return damage


def burn(pool: Pool, idx: np.ndarray, events: list[tuple[str, float, float, float]]) -> np.ndarray:
    """The pulsar's beam burned bosses idx this sweep (World._collide_beam: once a sweep each, after
    beam.SHOVE has pushed them). Returns the hit points each burn takes off: beam.ENEMY_DAMAGE for
    the Orbiter and the Giant, as for any enemy, and none for a Shade, whose shield burns off
    instead (SHIELD_DOWN, then BARE_TIME s in which shots hurt it). events: (World.EVENT_KINDS
    entry, x, z, value) for World to raise, as Context.events are."""
    idx = np.asarray(idx)
    damage = np.full(idx.size, pulsar.ENEMY_DAMAGE)
    shade = pool.kind[idx] == SHADE
    damage[shade] = 0.0
    for k in idx[shade]:
        _bare_shade(pool, int(k), events)
    return damage


def shade_bared(pool: Pool, idx) -> np.ndarray:
    """Whether each Shade's shield is off, so shots hurt it."""
    return (pool.state[idx] & SHADE_BARED) != 0


def shade_shield(pool: Pool, idx) -> np.ndarray:
    """How much shield each Shade has, for the drawing and the sound: 1 at full, falling toward 0
    as it tires (SHADE_TIRES), and 0 while it is bared."""
    left = np.clip(1.0 - pool.aux[idx, 1] / SHADE_TIRES, 0.0, 1.0)
    return np.where(shade_bared(pool, idx), 0.0, left)


def shade_bare_left(pool: Pool, idx) -> np.ndarray:
    """Seconds until each Shade's shield comes back, for the drawing (the window closing): above 0
    while it is bared, 0 while it is shielded."""
    return np.where(shade_bared(pool, idx), np.maximum(pool.aux[idx, 0], 0.0), 0.0)


def shade_hiding(pool: Pool, idx) -> np.ndarray:
    """Whether each Shade is hiding from a sweep: from the warning to the sweep's end, while its
    shield is on and the hole casts a lane for it, it runs for the shadow behind the hole or holds
    it. For the drawing and the sound; False in the open and while it is bared."""
    return (pool.state[idx] & SHADE_HIDING) != 0


def _push_shade(pool: Pool, shades: np.ndarray, shot_vel: np.ndarray, scale: float) -> None:
    """Each hit on a shielded Shade pushes it SHADE_PUSH x scale along the shot, one hit at a time
    (a slot can be struck twice in a step). It is the shield that is pushed: the shield takes the
    part of the push that points at the hole, so no fire from any side can drive a shielded Shade
    in, and beyond SHADE_ROOM past its ring the part that points out, so none can carry it out of
    the arena. A hit on a bared Shade goes through to its hull and does not move it."""
    for k, shot in zip(shades, shot_vel):
        k = int(k)
        speed = math.hypot(shot[0], shot[1])
        if speed < 1e-9 or pool.state[k] & SHADE_BARED:
            continue
        px, pz = shot[0] / speed * SHADE_PUSH * scale, shot[1] / speed * SHADE_PUSH * scale
        x, z = pool.pos[k]
        r = max(math.hypot(x, z), 1e-9)
        inward = -(px * x + pz * z) / r
        if inward > 0.0 or r > SHADE_RING + SHADE_ROOM:            # in, or out from past its room:
            px, pz = px + inward * x / r, pz + inward * z / r     # only the part across the radius stays
        pool.vel[k, 0] += px
        pool.vel[k, 1] += pz


@functools.lru_cache(maxsize=256)
def _lane_half(rs: float, radius: float) -> float:
    """The room a circle of this radius has either side of the axis where the Shade hides, SHADE_RING
    behind the hole (beam.safe_lane, the least over a u either way); 0 where the hole casts no
    lane for it. A pure function of the hole's size, kept so the tracing's table is read once."""
    _, half = pulsar.safe_lane(rs, radius, SHADE_RING - 1.0, SHADE_RING + 1.0)
    return float(half.min()) if half.size else 0.0


def _bare_shade(pool: Pool, k: int, events: list) -> None:
    """Shade k's shield goes: off for BARE_TIME s, its tiredness spent. Already off, it stays off
    BARE_TIME s from now, with no second event."""
    if not pool.state[k] & SHADE_BARED:
        pool.state[k] = (pool.state[k] | SHADE_BARED) & ~SHADE_HIDING      # bared, it has nothing left to hide
        events.append(("shield", float(pool.pos[k, 0]), float(pool.pos[k, 1]), float(SHIELD_DOWN)))
    pool.aux[k] = (BARE_TIME, 0.0)


def giant_bared(pool: Pool, idx) -> np.ndarray:
    """How much of each Giant's armour is gone: 0 with all of it on, 1 when its core is bare."""
    return np.clip(1.0 - pool.aux[idx, 0] / GIANT_ARMOUR, 0.0, 1.0)


def giant_share(pool: Pool, idx) -> np.ndarray:
    """The share of a hit each Giant's core takes: GIANT_SHARE with all its armour on, 1 when bare,
    and low until most plates are gone, so the tides, not the guns alone, decide when it falls."""
    return GIANT_SHARE + (1.0 - GIANT_SHARE) * giant_bared(pool, idx) ** GIANT_SHARE_POWER


def giant_orbit(rs: float, gm: float, peri: float | np.ndarray = GIANT_PERI,
                apo: float = GIANT_APO) -> tuple[np.ndarray, np.ndarray]:
    """The energy and angular momentum, per unit mass, of the orbit from peri (GIANT_PERI, or one
    per Giant) to apo round the hole: at both turning points E = L^2 / (2 r^2) + Phi(r)."""
    peri = np.asarray(peri, dtype=float)
    phi_p = gravity.potential(peri, rs, gm)
    phi_a = float(gravity.potential(apo, rs, gm))
    l2 = np.maximum(2.0 * (phi_a - phi_p) / (1.0 / peri ** 2 - 1.0 / apo ** 2), 0.0)
    return l2 / (2.0 * apo ** 2) + phi_a, np.sqrt(l2)


def _held_periapsis(pool: Pool, idx: np.ndarray) -> np.ndarray:
    """The periapsis each Giant's engines hold (Pool.timer), GIANT_PERI for one made without spawn()."""
    held = pool.timer[idx]
    return np.where(held > 0.0, np.clip(held, GIANT_PERI_MIN, GIANT_PERI), GIANT_PERI)


def _hit_orbiter(pool: Pool, orbiters: np.ndarray, scale: float, rs: float) -> None:
    """Hits on Orbiters. A hit while it is holding lowers R*. Up high the engines hold a clean
    circle, so the body is not kicked: a radial kick there throws the lead of a straight-line
    shot. Across the last FADE units the kick fades in, because that is where the spring itself
    is giving out, and the same hit then shoves the body at the hole. The shot's own direction
    does not (KindStats.knockback is 0). A hit after the engines have failed changes nothing."""
    if orbiters.size == 0:
        return
    orbiters = orbiters[pool.state[orbiters] == ORBITER_HOLD]
    if orbiters.size == 0:
        return
    np.subtract.at(pool.aux[:, 0], orbiters, KNOCK * scale)
    pool.aux[orbiters, 1] = REGAIN_DELAY
    kick = SHOVE * scale * (1.0 - _grip(pool.aux[orbiters, 0], rs))
    if float(np.max(kick)) > 0.0:
        pos = pool.pos[orbiters]
        inward = -pos / np.maximum(gravity.radius(pos), 1e-9)[:, None]
        np.add.at(pool.vel, orbiters, inward * kick[:, None])


def _grip(orbit: np.ndarray, rs: float) -> np.ndarray:
    """1 where the orbit is FADE u or more above the line, 0 on the line. The engines lean on
    the hole's well by this much: at the line there is no well left to lean on."""
    return np.clip((orbit - FAIL_AT * rs) / FADE, 0.0, 1.0)


def _will_be_swallowed(r: float, v_out: float, v_along: float, rs: float, gm: float, thrust: float) -> bool:
    """True if the body cannot be kept outside the swallow radius even thrusting fully outward.

    A short explicit integration with angular momentum held fixed. Quiet orbits return at once.
    This is the ram guard, not the fight's trigger: the fight ends when R* crosses the line."""
    swallow = SWALLOW * rs
    if r <= swallow:
        return True
    if v_out > -4.0 and r > FAIL_AT * rs + 2.5:
        return False
    ang = r * v_along
    rr, vr = float(r), float(v_out)
    dt = 1.0 / 40.0
    for _ in range(60):                      # 1.5 s of the best outward effort
        gap = max(rr - rs, 0.05 * rs)
        accel = -gm / (gap * gap) + (ang * ang) / (rr ** 3) + thrust
        vr += accel * dt
        rr += vr * dt
        if rr <= swallow:
            return True
        if vr > 2.0 and rr > r:
            return False
    return False


def _steer_orbiter(pool: Pool, sel: np.ndarray, ctx: enemies.Context, push: np.ndarray, fire: list) -> None:
    """Hold a circular prograde orbit at R*, easing down to R0 on the way in and climbing back
    after a quiet spell; give out once that orbit is below the innermost stable one, or once the
    body is already going in and full thrust cannot save it."""
    s = enemies.STATS[ORBITER]
    pos, vel = pool.pos[sel], pool.vel[sel]
    r = np.maximum(gravity.radius(pos), 1e-9)
    out = pos / r[:, None]
    along = gravity.prograde(pos)
    v_out = np.einsum("ij,ij->i", vel, out)
    v_along = np.einsum("ij,ij->i", vel, along)
    state = pool.state[sel].copy()
    orbit = pool.aux[sel, 0].copy()
    quiet = np.maximum(pool.aux[sel, 1] - ctx.dt, 0.0)
    line = FAIL_AT * ctx.rs
    holding_now = state == ORBITER_HOLD

    coming = holding_now & (orbit > R0)
    orbit = np.where(coming, np.maximum(R0, orbit - ARRIVE_SPEED * ctx.dt), orbit)
    # Regain never lifts an orbit back through the line: once it is unstable, it stays failed.
    regain = holding_now & ~coming & (quiet <= 0.0) & (orbit >= line)
    orbit = np.where(regain, np.minimum(R0, orbit + REGAIN * ctx.dt), orbit)

    doomed = np.zeros(sel.size, dtype=bool)
    for i in np.flatnonzero(holding_now):
        doomed[i] = _will_be_swallowed(float(r[i]), float(v_out[i]), float(v_along[i]), ctx.rs, ctx.gm, s.thrust)
    fails = holding_now & ((orbit < line) | doomed)
    for k in np.flatnonzero(fails):
        ctx.events.append(("boss", float(pos[k, 0]), float(pos[k, 1]), float(BOSS_FALLS)))
    state = np.where(fails, ORBITER_FALL, state)
    holding = state == ORBITER_HOLD

    thrust = np.zeros_like(pos)
    if holding.any():
        h = holding
        grip = _grip(orbit[h], ctx.rs)
        k_r = K_NEAR + (K_FAR - K_NEAR) * grip
        d_r = D_NEAR + (D_FAR - D_NEAR) * grip
        k_t = KT_NEAR + (KT_FAR - KT_NEAR) * grip
        v_circ = gravity.circular_speed(r[h], ctx.rs, ctx.gm) if ctx.gm > 0.0 else np.zeros(int(h.sum()))
        radial = -k_r * (r[h] - orbit[h]) - d_r * v_out[h]
        tangential = k_t * (v_circ - v_along[h])
        thrust[h] = enemies._clamp(out[h] * radial[:, None] + along[h] * tangential[:, None], s.thrust)
    if (~holding).any():
        thrust[~holding] = -enemies._unit(vel[~holding]) * FALL_PUSH
    push[sel] = thrust
    pool.state[sel] = state
    pool.aux[sel, 0], pool.aux[sel, 1] = orbit, quiet
    enemies._face(pool, sel, vel)

    timer = np.maximum(pool.timer[sel] - ctx.dt, 0.0)
    if ctx.ship_alive:
        to_ship = ctx.ship_pos - pos
        dist = gravity.radius(to_ship)
        shoot = np.flatnonzero(holding & (timer <= 0.0) & (dist < RANGE))
        if shoot.size:
            slug_speed = enemies.SLUG_SPEED * ctx.slug_speed
            lead = ctx.ship_pos + ctx.ship_vel * (dist[shoot] / slug_speed)[:, None]
            aim = enemies._unit(lead - pos[shoot], enemies._unit(to_ship[shoot], np.array([1.0, 0.0])))
            muzzle = pos[shoot] + aim * s.radius
            for (x, z), (vx, vz) in zip(muzzle, aim * slug_speed):     # as the gunner's: its own speed not added
                fire.append(enemies.FireOrder(float(x), float(z), float(vx), float(vz), SLUG))
            timer[shoot] = ctx.rng.uniform(*RELOAD, shoot.size) / ctx.fire_rate
    pool.timer[sel] = timer


def _steer_giant(pool: Pool, sel: np.ndarray, ctx: enemies.Context, push: np.ndarray) -> None:
    """The Giant: plates torn off by the tides, then engines that bring it down from the wall onto
    its long orbit and hold it there, clear of both holes."""
    s = enemies.STATS[GIANT]
    pos, vel = pool.pos[sel], pool.vel[sel]
    _tear(pool, sel, ctx, pos, vel, s.radius)

    r = np.maximum(gravity.radius(pos), 1e-9)
    out = pos / r[:, None]
    along = gravity.prograde(pos)
    v_out = np.einsum("ij,ij->i", vel, out)
    v_along = np.einsum("ij,ij->i", vel, along)
    e_orbit, l_orbit = giant_orbit(ctx.rs, ctx.gm, _held_periapsis(pool, sel))
    l_now = r * v_along
    e_now = gravity.specific_energy(pos, vel, ctx.rs, ctx.gm)
    # On its orbit: angular momentum across the radius, energy along it. Radial thrust changes
    # the energy at v_out times its size, so that term fades out at the turning points.
    tangential = GIANT_K_L * (l_orbit - l_now) / r
    radial = GIANT_K_E * (e_orbit - e_now) * v_out / (np.abs(v_out) + GIANT_V_SOFT)
    # Above its apoapsis (coming in from the wall, or thrown out): down to it, on the orbit's
    # angular momentum, so it reaches the apoapsis on the orbit and falls in from there.
    high = r > GIANT_APO
    if high.any():
        want = -np.clip(GIANT_K_DESCENT * (r[high] - GIANT_APO), GIANT_CROSS, GIANT_DESCENT)
        hold = ctx.gm / (r[high] - ctx.rs) ** 2 - v_along[high] ** 2 / r[high]   # gravity less the swing
        radial[high] = hold + GIANT_K_V * (want - v_out[high])
        tangential[high] = GIANT_K_V * (l_orbit[high] / r[high] - v_along[high])
    steer = out * radial[:, None] + along * tangential[:, None]
    budget = np.full(sel.size, s.thrust)
    cancel = np.zeros_like(pos)
    if ctx.second is not None:
        # The companion's pull on it, cancelled first, as far as the engines reach: its orbit is
        # the hole's alone, and only its tide, which no engine can cancel, is left to act on it.
        pull = gravity.acceleration(pos, ctx.rs, ctx.gm, ctx.second) - gravity.acceleration(pos, ctx.rs, ctx.gm)
        cancel = enemies._clamp(-pull, s.thrust)
        budget -= gravity.radius(cancel)
    thrust = cancel + enemies._clamp(steer, budget)

    # The hole's guard. Coasting, it would swing inside GIANT_GUARD where the effective potential
    # there, L^2 / (2 G^2) + Phi(G), is under its energy (no orbit's barrier peak lies outside
    # 3 r_s, and GIANT_GUARD is outside that), or it is already inside. Its periapsis P then
    # rises fastest along L r / P^2 prograde less its velocity (from E = L^2 / (2 P^2) + Phi(P));
    # P is somewhere below G and below r, so it takes 0.8 of the lesser for it.
    g = GIANT_GUARD
    sinking = (r < g) | (l_now ** 2 / (2.0 * g * g) + gravity.potential(g, ctx.rs, ctx.gm) < e_now)
    if sinking.any():
        peri = 0.8 * np.minimum(r[sinking], g)
        rise = along[sinking] * (l_now[sinking] * r[sinking] / peri ** 2)[:, None] - vel[sinking]
        thrust[sinking] = enemies._unit(rise, along[sinking]) * s.thrust
    if ctx.second is not None:
        # The companion's guard: going straight on (its pull cancelled), it would pass inside
        # GIANT_SHY of it within GIANT_LOOK s, so it thrusts straight away from it at full power.
        c = np.array([ctx.second.x, ctx.second.z])
        c_r = max(math.hypot(ctx.second.x, ctx.second.z), 1e-9)
        c_vel = np.array([-c[1], c[0]]) * (float(gravity.circular_speed(c_r, ctx.rs, ctx.gm)) / c_r)
        away, v_rel = pos - c, vel - c_vel                                  # it goes round prograde
        soon = np.clip(-np.einsum("ij,ij->i", away, v_rel)
                       / np.maximum(np.einsum("ij,ij->i", v_rel, v_rel), 1e-9), 0.0, GIANT_LOOK)
        shy = gravity.radius(away + v_rel * soon[:, None]) < GIANT_SHY
        if shy.any():
            thrust[shy] = enemies._unit(away[shy], out[shy]) * s.thrust
    push[sel] = thrust
    enemies._face(pool, sel, -pos)                    # facing the hole, held by the tides


def _tear(pool: Pool, sel: np.ndarray, ctx: enemies.Context, pos: np.ndarray, vel: np.ndarray,
          body: float) -> None:
    """Strain from the tides, and the plates it tears off (Context.pieces). Each plate leaves from
    an end of the tide's line, the end facing the hole that stretches it harder and then the far
    end by turns, as the big rock of the plate nearest that end."""
    stretch, axis = gravity.tide(pos, ctx.rs, ctx.gm, ctx.second)
    armour = pool.aux[sel, 0].copy()
    strain = pool.aux[sel, 1] + np.maximum(stretch - TEAR_AT, 0.0) * ctx.dt
    plates = pool.state[sel].astype(np.int64)
    for i in np.flatnonzero((strain >= TEAR_STRAIN) & (armour >= 1.0)):
        near = _toward_the_tearer(pos[i], axis[i], ctx)
        while strain[i] >= TEAR_STRAIN and armour[i] >= 1.0:
            strain[i] -= TEAR_STRAIN
            armour[i] -= 1.0
            end = near if int(armour[i]) % 2 else -near       # 10 -> 9 the near end, then the far end
            size = float(ctx.rng.uniform(*PIECE_RADIUS))
            x, z = pos[i] + end * (body + size + 0.2)
            vx, vz = vel[i] + end * PIECE_KICK
            ctx.pieces.append((float(x), float(z), float(vx), float(vz), size))
            plates[i] = _without_plate(int(plates[i]), end, float(pool.angle[sel[i]]))
    strain = np.where(armour >= 1.0, strain, 0.0)
    pool.aux[sel, 0], pool.aux[sel, 1] = armour, strain
    pool.state[sel] = plates


def _toward_the_tearer(p: np.ndarray, axis: np.ndarray, ctx: enemies.Context) -> np.ndarray:
    """The tide's line at p, as the unit vector toward the hole whose own stretch is the harder."""
    to = -p
    if ctx.second is not None:
        r = max(math.hypot(p[0], p[1]), 1e-9)
        d = max(math.hypot(p[0] - ctx.second.x, p[1] - ctx.second.z), 1e-9)
        own = ctx.gm / max(r - ctx.rs, 0.05 * ctx.rs) ** 3
        other = ctx.gm * ctx.second.share / max(d - ctx.second.rs, 0.05 * ctx.second.rs) ** 3
        if other > own:
            to = np.array([ctx.second.x, ctx.second.z]) - p
    return axis if float(axis @ to) >= 0.0 else -axis


def _without_plate(plates: int, end: np.ndarray, heading: float) -> int:
    """plates (Pool.state) with the plate nearest the direction end taken off."""
    best, nearest = -2.0, -1
    for k in range(GIANT_ARMOUR):
        if plates >> k & 1:
            a = heading + 2.0 * math.pi * k / GIANT_ARMOUR
            c = math.cos(a) * float(end[0]) + math.sin(a) * float(end[1])
            if c > best:
                best, nearest = c, k
    return plates & ~(1 << nearest) if nearest >= 0 else plates


def _steer_shade(pool: Pool, sel: np.ndarray, ctx: enemies.Context, push: np.ndarray, fire: list) -> None:
    """The Shade: its shield (back after BARE_TIME, and given out on its own once it is tired
    enough), then its engines: round its ring in the open, and for the shadow lane behind the hole
    from a sweep's warning to its end (_shade_thrust); and slugs at the ship as the Orbiter fires."""
    s = enemies.STATS[SHADE]
    pos, vel = pool.pos[sel], pool.vel[sel]
    beam = ctx.beam
    sweeping = beam is not None and beam.phase == pulsar.SWEEP
    coming = beam is not None and beam.phase in (pulsar.WARN, pulsar.SWEEP)
    lane = coming and _lane_half(float(ctx.rs), float(s.radius)) > 0.0
    for i, k in enumerate(sel):
        k = int(k)
        # The shield: back once BARE_TIME has run out; tired by each sweep it came through unburned
        # (World's burn bares it during the sweep, which spends its tiredness), or by time with no beam.
        state = int(pool.state[k])
        if state & SHADE_BARED:
            pool.aux[k, 0] -= ctx.dt
            if pool.aux[k, 0] <= 0.0:
                state &= ~SHADE_BARED
                pool.aux[k, 0] = 0.0
                ctx.events.append(("shield", float(pos[i, 0]), float(pos[i, 1]), float(SHIELD_UP)))
        else:
            if state & SHADE_SAW_SWEEP and not sweeping:
                pool.aux[k, 1] += 1.0                # a sweep ended and it came through unburned
            if beam is None:
                pool.aux[k, 1] += ctx.dt / SHADE_TIRES_ALONE
            if pool.aux[k, 1] >= SHADE_TIRES:
                pool.state[k] = state
                _bare_shade(pool, k, ctx.events)
                state = int(pool.state[k])
        hiding = lane and not state & SHADE_BARED
        state = (state | SHADE_SAW_SWEEP) if sweeping else (state & ~SHADE_SAW_SWEEP)
        pool.state[k] = (state | SHADE_HIDING) if hiding else (state & ~SHADE_HIDING)
        push[k] = _shade_thrust(pos[i], vel[i], ctx, s.thrust, beam.angle if hiding else None)
    enemies._face(pool, sel, np.where((gravity.radius(vel) > SHADE_TURN)[:, None], vel, 0.0))

    timer = np.maximum(pool.timer[sel] - ctx.dt, 0.0)
    if ctx.ship_alive:
        to_ship = ctx.ship_pos - pos
        dist = gravity.radius(to_ship)
        shoot = np.flatnonzero((timer <= 0.0) & (dist < RANGE))
        if shoot.size:
            slug_speed = enemies.SLUG_SPEED * ctx.slug_speed
            lead = ctx.ship_pos + ctx.ship_vel * (dist[shoot] / slug_speed)[:, None]
            aim = enemies._unit(lead - pos[shoot], enemies._unit(to_ship[shoot], np.array([1.0, 0.0])))
            muzzle = pos[shoot] + aim * s.radius
            for (x, z), (vx, vz) in zip(muzzle, aim * slug_speed):
                fire.append(enemies.FireOrder(float(x), float(z), float(vx), float(vz), SLUG))
            timer[shoot] = ctx.rng.uniform(*RELOAD, shoot.size) / ctx.fire_rate
    pool.timer[sel] = timer


def _shade_thrust(p: np.ndarray, v: np.ndarray, ctx: enemies.Context, most: float,
                  lane: float | None) -> tuple[float, float]:
    """The Shade's thrust at p, moving at v. lane: the angle of the shadow lane behind the hole
    (the way the beam's light travels) while it hides, else None.

    Along its radius it holds the ring, with gravity and its swing round the hole cancelled first,
    and thrust away from the hole has first call on its engines: nothing sideways is spent until
    its distance from the hole is safe. Across it: in the open, the ring's circular speed; hiding,
    a run round the ring to the lane's axis, the quicker way given how it is already moving,
    braking as it comes up, then a soft hold. Within SHADE_SOFT of the axis the pull back toward
    it is at most SHADE_HOLD, so shots from the side can slide it out; from SHADE_FIRM out it is
    whole. Braking is never held back, so it stops in the lane without swinging through it."""
    x, z = float(p[0]), float(p[1])
    r = max(math.hypot(x, z), 1e-9)
    ox, oz = x / r, z / r
    ax, az = -oz, ox                                         # prograde
    v_out = float(v[0]) * ox + float(v[1]) * oz
    v_along = float(v[0]) * ax + float(v[1]) * az
    gap = max(r - ctx.rs, 0.05 * ctx.rs)
    want_out = min(max(-SHADE_K_R * (r - SHADE_RING), -SHADE_DESCENT), SHADE_DESCENT)
    radial = ctx.gm / (gap * gap) - v_along * v_along / r + SHADE_GAIN * (want_out - v_out)
    radial = min(max(radial, -most), most)
    # Holding off the hole (thrust outward) comes first; pulling in from too far out comes after
    # the thrust across, or a Shade spun up past its ring's speed could never slow down again.
    room = math.sqrt(max(most * most - radial * radial, 0.0)) if radial > 0.0 else most
    ahead, fore, back = 0.0, room, room                      # the most thrust prograde, and against it
    if lane is None:
        want = math.sqrt(ctx.gm * r) / gap
    else:
        arc = r * ((lane - math.atan2(z, x) + math.pi) % (2.0 * math.pi) - math.pi)
        other = arc - math.copysign(2.0 * math.pi * r, arc)

        def cost(way: float) -> float:                       # its length, and the turn-round if it means one
            return abs(way) + (v_along * v_along / SHADE_BRAKE if way * v_along < 0.0 else 0.0)

        if cost(other) < cost(arc):
            arc = other
        far = abs(arc)
        slow = SHADE_K_LANE * SHADE_SOFT
        if far <= SHADE_SOFT:
            speed, eases = SHADE_K_LANE * far, SHADE_K_LANE
        else:
            speed = math.sqrt(slow * slow + 2.0 * SHADE_BRAKE * (far - SHADE_SOFT))
            speed, eases = (speed, SHADE_BRAKE / speed) if speed < SHADE_RUN else (SHADE_RUN, 0.0)
        want = math.copysign(speed, arc)
        ahead = -eases * v_along                             # how that speed changes as it closes: no lag behind it
        grip = SHADE_HOLD + (most - SHADE_HOLD) * min(max((far - SHADE_SOFT) / (SHADE_FIRM - SHADE_SOFT), 0.0), 1.0)
        if arc >= 0.0:                                       # toward the axis it pulls softly; it brakes with all it has
            fore = min(room, grip)
        else:
            back = min(room, grip)
    across = min(max(ahead + SHADE_GAIN * (want - v_along), -back), fore)
    if radial < 0.0:
        radial = max(radial, -math.sqrt(max(most * most - across * across, 0.0)))
    return ox * radial + ax * across, oz * radial + az * across


# ------------------------------------------------------------ the second weapons (phase 4, step 1)
# How each boss takes the shove pulse and the light-path lance, shaped as burn is. The pulse's
# helper built shove and the lance's helper lanced (docs/briefs/weapons.md, Parts A and B).

# The pulse's share for each boss, for each u/s of the push it would give an enemy of knockback 1
# there (pulse.PUSH, 8 u/s, at the ship itself, falling to none at its reach). A pulse helps as a
# few hits do; it never settles a fight (tests/test_pulse.py; the bosses' checks with --weapon
# pulse). Proposals the user judges in play.
ORBITER_PULSE = 0.075       # u its orbit drops: 0.6 u, four hits' worth (KNOCK), from a pulse at the ship itself
GIANT_PULSE = 0.00625       # u the periapsis it holds drops: 0.05 u, five hits' worth (GIANT_KNOCK), at the ship
SHADE_PULSE = 0.75          # u/s its shield is pushed: 6 u/s, three hits' worth (SHADE_PUSH), at the ship


def shove(pool: Pool, idx: np.ndarray, push: np.ndarray,
          told: list[tuple[str, float, float, float]]) -> np.ndarray:
    """A shove pulse burst with bosses idx inside its reach (pulse.burst). push: an (n, 2) array,
    the velocity change the pulse gives an enemy of knockback 1 where each boss is (straight away
    from the ship, stronger the closer). Returns the velocity change each boss takes, (n, 2), which
    the pulse adds. told: (World.EVENT_KINDS entry, x, z, value) for World to raise, as burn's
    events are (none here).

    A plain push would only be undone by their engines, so each boss takes the pulse by its own
    fight's rule, as it takes a hit, in step with how hard the pulse pushes where it is:
    - the Orbiter, while its engines hold: the orbit it holds drops by ORBITER_PULSE for each u/s,
      whichever way the pulse points (as a hit's knock is), and its climb back waits again. Its
      body is not moved: up high a kick would only throw the pilot's aim.
    - the Giant: the periapsis it holds drops by GIANT_PULSE for each u/s, no lower than
      GIANT_PERI_MIN, so the tides come sooner, a little. Its body is not moved.
    - the Shade, shielded: its shield is pushed along the pulse by SHADE_PULSE of it, by
      _push_shade's rules: the shield takes the part that points at the hole, and past SHADE_ROOM
      beyond its ring the part that points out too. From beside the lane that slides it toward
      the light, about as three hits do, and its engines pull it back as from any push. Bared, it
      is not moved."""
    idx = np.asarray(idx)
    push = np.asarray(push, dtype=float).reshape(-1, 2)
    out = np.zeros((idx.size, 2))
    hard = np.hypot(push[:, 0], push[:, 1])
    kind = pool.kind[idx]
    orbiters = (kind == ORBITER) & (pool.state[idx] == ORBITER_HOLD)
    if orbiters.any():
        np.subtract.at(pool.aux[:, 0], idx[orbiters], ORBITER_PULSE * hard[orbiters])
        pool.aux[idx[orbiters], 1] = REGAIN_DELAY
    giants = kind == GIANT
    if giants.any():
        g = idx[giants]
        pool.timer[g] = _held_periapsis(pool, g)        # a Giant made without spawn() holds GIANT_PERI
        np.subtract.at(pool.timer, g, GIANT_PULSE * hard[giants])
        pool.timer[g] = np.maximum(pool.timer[g], GIANT_PERI_MIN)
    for i in np.flatnonzero((kind == SHADE) & ~shade_bared(pool, idx)):
        px, pz = push[i] * SHADE_PULSE
        x, z = pool.pos[idx[i]]
        r = max(math.hypot(x, z), 1e-9)
        inward = -(px * x + pz * z) / r
        if inward > 0.0 or r > SHADE_RING + SHADE_ROOM:            # in, or out from past its room:
            px, pz = px + inward * x / r, pz + inward * z / r     # only the part across the radius stays
        out[i] = (px, pz)
    return out


# The lance's numbers for the bosses (proposals), here beside lanced: its helper owns only this part
# of the file, and lance.py imports this module, so they can't live there.
LANCE_KNOCK = 0.25          # of a hit's KNOCK the Orbiter's orbit drops for each hit point the lance would take:
                            # a whole lance (8 points) held on it knocks it as 2 hits do, 0.3 u of the 15 or so
                            # the fight is
LANCE_SHADE = 0.5           # of the lance's damage a bared Shade's hull takes: a whole lance, 4 of its 85 points


def lanced(pool: Pool, idx: np.ndarray, damage: np.ndarray,
           told: list[tuple[str, float, float, float]]) -> np.ndarray:
    """The lance crosses bosses idx this step (World._collide_lance). damage: the hit points a
    step of it takes off an enemy, one for each boss. Returns the hit points each boss loses.
    told: (World.EVENT_KINDS entry, x, z, value) for World to raise, as burn's events are (the
    lance raises none).

    Each boss takes it by its own rule, so the lance helps and never settles a fight:
    - The Orbiter, whose hit points are endless, is knocked as hits knock it: the orbit it holds
      drops by KNOCK x LANCE_KNOCK for each hit point of damage, and its climb back waits
      (REGAIN_DELAY), while its engines hold. The damage comes back as given, so it flashes. The
      shove a hit gives it near the line is the guns' alone.
    - The Giant's core takes the share its plates let through (giant_share), as a shot's does. Its
      orbit isn't knocked: that is the guns' too.
    - A Shade takes LANCE_SHADE of it, and only while it is bared (shade_bared). Nothing here
      touches its shield or moves it: the lance is light, but only the pulsar's sweep strips the
      shield, or the fight would have a way round it."""
    idx = np.asarray(idx)
    out = np.array(damage, dtype=float).reshape(-1).copy()
    kind = pool.kind[idx]
    shade = kind == SHADE
    out[shade] *= LANCE_SHADE * shade_bared(pool, idx[shade])
    giant = kind == GIANT
    out[giant] *= giant_share(pool, idx[giant])
    orbiter = (kind == ORBITER) & (pool.state[idx] == ORBITER_HOLD)
    if orbiter.any():
        np.subtract.at(pool.aux[:, 0], idx[orbiter], KNOCK * LANCE_KNOCK * out[orbiter])
        pool.aux[idx[orbiter], 1] = REGAIN_DELAY
    return out
