"""The shove pulse, a second weapon (weapons.PULSE): a ring that bursts from the ship and shoves
everything near it straight away. (docs/plans/phase-4.md, "The shove pulse";
docs/briefs/weapons.md, Part A)

On a press World calls burst() once. Inside the reach:
- an enemy's velocity changes by PUSH x its kind's knockback, straight away from the ship, in
  full at the ship and falling in a straight line to nothing at the reach (kicks);
- a boss takes only what bosses.shove gives it, so each boss decides;
- a rock's changes by ROCK_PUSH over its radius, falling the same way, so big rocks barely move;
- enemy slugs are wiped out.
It does no damage of its own: its job is the shove (into the hole, into the pulsar's sweep, or
just away).

What a shove is worth (tools/check_pulse.py measures it): an enemy's engine and its drag undo
a shove within a second or two, so the pulse buys room, not distance, unless the hole is behind
the enemy. Close to the hole an enemy's engine can't hold it up, and only its speed keeps it out;
a little farther off the engine just holds. There a shove at the hole decides it.

wanted() is the autopilot's test of when to press: the plan's three cases, each narrowed to
where a pulse changes what happens, and a fourth, an enemy about to ram the ship (reason() names
the case). For the plan's third it flies the enemy
on for a moment, with the shove and without (_goes_in), and presses when only the shove sends it
in. It reads the shove from kicks(), as burst() does, so the two can't differ.

    pulse.burst(ship_pos, pulse.reach(world.boons), world.enemies, world.rocks, world.bullets, told)
    pulse.wanted(world, act)     # the autopilot: press now?
    pulse.reason(world)          # which case, or "" (tools/check_pulse.py counts them)
"""
from __future__ import annotations

import math

import numpy as np

from . import bosses, gravity
from .enemies import STATS
from .kinds import BOSS_KINDS, BRUTE, DRONE
from .pool import Pool

# Every number is a proposal the user judges in play.
REACH = 9.0          # u: how far from the ship the ring reaches, before the upgrades' Boons.pulse_reach
PUSH = 8.0           # u/s an enemy of knockback 1 is shoved at the ship itself; none at the reach
ROCK_PUSH = 12.0     # u/s a rock of radius 1 u is shoved at the ship itself; a rock takes this over its radius
ROCK_LEAST = 0.25    # u: the smallest radius a rock's shove is worked out for, so a crumb isn't thrown at any speed
# The autopilot's use of it (wanted)
CROWD = 3            # enemies close in that are worth a charge...
CROWD_REACH = 0.6    # ...counted within this share of the reach: farther out the shove is too weak to clear room
AGAIN = 0.5          # s after a burst before it wants another, so one crowd doesn't take both charges
SLUG_SOON = 0.15     # s: a slug is worth a charge when, flying straight on, it would hit the ship within this...
SLUG_MISS = 0.5      # ...passing no farther than this past touching it (u, on top of both radii)
RAM_SOON = 0.25      # s: an enemy is worth one when, flying straight on, it would ram the ship within this...
RAM_MISS = 0.3       # ...passing no farther than this past touching it (u, on top of both radii)
BETWEEN = 0.9        # an enemy is "between the ship and the hole" within this cosine of the line to the hole...
KNOCK_IN = 18.0      # ...and close enough to knock in when it is within this many r_s of the hole...
KNOCK_LEAST = 4.0    # ...and the shove would add this much speed toward the hole, u/s, or more
KNOCK_KINDS = (DRONE, BRUTE)    # the kinds it tries: those that fly straight at the ship, as _goes_in flies them
KNOCK_TRY = 2        # the most enemies it flies on a step, the hardest shoved first
KNOCK_LOOK = 2.5     # s it flies an enemy on, to see whether the hole takes it
KNOCK_STEP = 1 / 30  # s: the step of that flight

# The cases wanted() presses for, as reason() names them
SLUG, RAM, CROWDED, KNOCK = "slug", "ram", "crowd", "knock"


def reach(boons) -> float:
    """How far the ring reaches in a run with these Boons (upgrades.Boons), u."""
    return REACH * boons.pulse_reach


def _shove(pos: np.ndarray, at: np.ndarray, far: float) -> tuple[np.ndarray, np.ndarray]:
    """For bodies at pos, a pulse at `at` reaching `far`: which are inside the reach, and for
    those the shove's direction times its strength there (1 at the ship, 0 at the reach)."""
    d = pos - at
    dist = np.hypot(d[:, 0], d[:, 1])
    near = dist < far
    d, dist = d[near], dist[near]
    away = np.where(dist[:, None] > 1e-9, d / np.maximum(dist, 1e-9)[:, None], np.array([0.0, -1.0]))
    return near, away * (1.0 - dist / far)[:, None]


def kicks(at, far: float, enemies: Pool) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """What a pulse at `at` reaching `far` would do to the live enemies, without doing it: the
    slots inside the reach, the change of velocity each would take (u/s), and which of them are
    bosses. A boss's row is the push an enemy of knockback 1 would take there, which is what
    bosses.shove is handed. burst() adds these, and wanted() reads them, so the two can't differ."""
    at = np.asarray(at, dtype=float)
    ei = enemies.live()
    if ei.size == 0:
        return ei, np.zeros((0, 2)), np.zeros(0, dtype=bool)
    near, push = _shove(enemies.pos[ei], at, far)
    ei = ei[near]
    boss = np.isin(enemies.kind[ei], BOSS_KINDS)
    knock = np.array([1.0 if b else STATS[int(k)].knockback for k, b in zip(enemies.kind[ei], boss)])
    return ei, push * (PUSH * knock)[:, None], boss


def burst(at, far: float, enemies: Pool, rocks: Pool, bullets: Pool,
          told: list[tuple[str, float, float, float]]) -> None:
    """A pulse bursts at `at` (the ship), reaching `far` u: shove the enemies and the rocks inside
    it away, and wipe out the slugs there. Nothing loses a hit point. told: (World.EVENT_KINDS
    entry, x, z, value) for World to raise, which only a boss's hook adds to (bosses.shove)."""
    at = np.asarray(at, dtype=float)
    ei, push, boss = kicks(at, far, enemies)
    if ei.size:
        enemies.vel[ei[~boss]] += push[~boss]
        if boss.any():                    # a boss decides what a shove does to it
            enemies.vel[ei[boss]] += bosses.shove(enemies, ei[boss], push[boss], told)
    ri = rocks.live()
    if ri.size:
        near, push = _shove(rocks.pos[ri], at, far)
        ri = ri[near]
        rocks.vel[ri] += push * (ROCK_PUSH / np.maximum(rocks.radius[ri], ROCK_LEAST))[:, None]
    bi = bullets.live()
    if bi.size:
        d = bullets.pos[bi] - at
        bullets.kill(bi[np.hypot(d[:, 0], d[:, 1]) < far])


def _coming(world, pool: Pool, idx: np.ndarray, far: float, soon: float, miss: float) -> bool:
    """Whether any of pool's bodies idx inside the reach, flying straight on as the ship does,
    would touch the ship within `soon` s (or pass within `miss` u of touching it)."""
    if idx.size == 0:
        return False
    d = pool.pos[idx] - world.ship.pos[0]
    near = np.hypot(d[:, 0], d[:, 1]) < far
    if not near.any():
        return False
    d, idx = d[near], idx[near]
    v = pool.vel[idx] - world.ship.vel[0]
    closing = -np.einsum("ij,ij->i", d, v)                   # u^2/s: positive while the gap shrinks
    speed2 = np.maximum(np.einsum("ij,ij->i", v, v), 1e-9)
    when = np.clip(closing / speed2, 0.0, soon)              # its nearest moment within `soon`
    gap = d + v * when[:, None]
    touch = pool.radius[idx] + world.tuning.ship_radius + miss
    return bool(((closing > 0.0) & (np.hypot(gap[:, 0], gap[:, 1]) < touch)).any())


def _goes_in(world, k: int, kick: tuple[float, float]) -> bool:
    """Whether the hole takes enemy k within KNOCK_LOOK, flown on from here with `kick` added to
    its velocity: a rough flight, in plain floats, under the hole's pull, its kind's drag and its
    whole thrust straight at the ship, which flies straight on: a drone's steering, and near enough
    a brute's (KNOCK_KINDS). Inside the innermost stable orbit it is
    counted as gone. The companion's pull isn't counted."""
    stats = STATS[int(world.enemies.kind[k])]
    thrust = stats.thrust * world.tuning.enemy_speed_scale
    keep = math.exp(-stats.drag * KNOCK_STEP)
    rs, gm = float(world.rs), float(world.gm)
    gone = max(float(world.swallow_radius), gravity.ISCO * rs)
    x, z = (float(c) for c in world.enemies.pos[k])
    vx, vz = (float(c) for c in world.enemies.vel[k])
    vx, vz = vx + kick[0], vz + kick[1]
    sx, sz = (float(c) for c in world.ship.pos[0])
    svx, svz = (float(c) for c in world.ship.vel[0])
    for _ in range(round(KNOCK_LOOK / KNOCK_STEP)):
        r = math.hypot(x, z)
        if r <= gone:
            return True
        pull = -gm / ((r - rs) ** 2 * r)
        tx, tz = sx - x, sz - z
        far = max(math.hypot(tx, tz), 1e-9)
        vx = (vx + (pull * x + thrust * tx / far) * KNOCK_STEP) * keep
        vz = (vz + (pull * z + thrust * tz / far) * KNOCK_STEP) * keep
        x, z = x + vx * KNOCK_STEP, z + vz * KNOCK_STEP
        sx, sz = sx + svx * KNOCK_STEP, sz + svz * KNOCK_STEP
    return math.hypot(x, z) <= gone


def _knocks_in(world, p: np.ndarray, far: float) -> bool:
    """Whether a pulse now would send an enemy into the hole that isn't going in by itself: one
    between the ship and the hole (within BETWEEN of the line, nearer the hole than the ship, and
    within KNOCK_IN r_s of it), of KNOCK_KINDS, shoved at the hole by KNOCK_LEAST or more, that the hole takes
    with the shove and not without it (_goes_in). The KNOCK_TRY hardest shoved are tried."""
    r = math.hypot(float(p[0]), float(p[1]))
    if r < 1e-9:
        return False
    ei, push, boss = kicks(p, far, world.enemies)
    ei, push = ei[~boss], push[~boss]
    if ei.size == 0:
        return False
    pos = world.enemies.pos[ei]
    d = pos - p
    dist = np.maximum(np.hypot(d[:, 0], d[:, 1]), 1e-9)
    from_hole = np.maximum(np.hypot(pos[:, 0], pos[:, 1]), 1e-9)
    inward = -np.einsum("ij,ij->i", push, pos) / from_hole   # the shove's speed toward the hole
    line = (-(d @ p) / (r * dist) > BETWEEN) & (from_hole < r) & (from_hole < KNOCK_IN * world.rs) \
        & (inward >= KNOCK_LEAST) & np.isin(world.enemies.kind[ei], KNOCK_KINDS)
    if not line.any():
        return False
    ei, push, inward = ei[line], push[line], inward[line]
    for j in np.argsort(-inward, kind="stable")[:KNOCK_TRY]:
        k = int(ei[j])
        if _goes_in(world, k, (float(push[j, 0]), float(push[j, 1]))) and not _goes_in(world, k, (0.0, 0.0)):
            return True
    return False


def reason(world) -> str:
    """Why the autopilot would press the pulse this step: SLUG (an enemy slug about to hit the
    ship), RAM (an enemy, not a boss, about to ram it: a pulse moves no boss's body), CROWDED
    (CROWD or more enemies within CROWD_REACH of the reach), KNOCK (an enemy between the ship and
    the hole that the shove would send in), or "" for no press. Never within AGAIN of the last
    burst. It doesn't look at the charges: the autopilot does."""
    if world.pulse_at is not None and world.time - world.pulse_at[2] < AGAIN:
        return ""
    p = world.ship.pos[0]
    far = reach(world.boons)
    if _coming(world, world.bullets, world.bullets.live(), far, SLUG_SOON, SLUG_MISS):
        return SLUG
    ei = world.enemies.live()
    if ei.size == 0:
        return ""
    if _coming(world, world.enemies, ei[~np.isin(world.enemies.kind[ei], BOSS_KINDS)], far, RAM_SOON, RAM_MISS):
        return RAM
    d = world.enemies.pos[ei] - p
    dist = np.hypot(d[:, 0], d[:, 1])
    if not (dist < far).any():
        return ""
    if int((dist < CROWD_REACH * far).sum()) >= CROWD:
        return CROWDED
    return KNOCK if _knocks_in(world, p, far) else ""


def wanted(world, act) -> bool:
    """The autopilot's test: is a pulse worth a charge this step? act is the Actions it is about
    to fly (unused here; the lance's test reads its aim). Yes in reason()'s cases."""
    return reason(world) != ""
