"""The debris belt, sector 2's hazard: a stream of rocks sharing one orbit around the hole.

Shots break the rocks, a big one into smaller ones and a small one into dust. A big rock hurts
the ship or an enemy that runs into it, and breaks. A small one only knocks the ship aside.
The enemies' slugs stop on a rock. A gentle herding push holds the stream on its orbit while
the hole grows under it: each rock is sprung back to its own radius in the belt, on the circular
orbit that goes with that radius. Without a push, the hole's growth over the sector pulls a ring
laid at 34 u in to 21-26 u.

World keeps the rocks in World.rocks, a Pool of ROCK_CAP whose kind is kinds.ROCK_BIG or
ROCK_SMALL, and moves them under gravity with everything else. A rock's aux is its home radius
(aux[0], 0 meaning the belt's radius) and a shape seed (aux[1]).

Sector 4's Giant sheds pieces of its armour (bosses.py): big rocks whose home radius is FREE. No
herd holds them: they move under gravity alone, and so do the small rocks they break into.

How World uses this module:
    debris.lay(rocks, rng, rs, gm, avoid)     # the belt's sector opens (World._run_director)
    debris.refill(rocks, rng, rs, gm, avoid)  # each later wave of that sector starts
    debris.tear(rocks, rng, pieces)           # a boss shed pieces this step (Context.pieces)
    debris.push(rocks, rs, gm)                # each step: the herding push (u/s^2); gravity is World's
    debris.solid(rocks)                       # the rocks that can hit the ship, enemies and slugs now
    debris.strike(rocks, idx, rng, damage)    # rocks idx were hit: returns those that broke
    debris.clear(rocks, rng)                  # the belt's (or the Giant's) sector is over: the rocks crumble away

Anything that changes play draws from the world's play generator (rng), so runs repeat. Every
number here is a proposal the user judges in play.
"""
from __future__ import annotations

import math
from typing import NamedTuple

import numpy as np

from . import gravity
from .kinds import ROCK_BIG, ROCK_SMALL
from .pool import Pool

ROCK_CAP = 192              # the most rocks at once, fragments included
BELT_RADIUS = 34.0          # u from the hole: the middle of the belt's orbit
BELT_SPREAD = 1.15          # u: homes lie within twice this of the belt (biased a little outward)
STREAM_ARC = 1.15 * math.pi  # radians of the orbit the clusters cover; the rest is open
CLUSTERS = 3                # groups of rocks, with a wide gap between groups
PER_CLUSTER = 4
BIG_ROCKS = CLUSTERS * PER_CLUSTER   # laid when the sector opens, and topped back up to
PACK = 0.18                 # radians between the rocks of one cluster
REFILL_SPREAD = 0.22        # radians: a new rock comes in this close (either way) to one already there
BIG_RADIUS = (1.45, 1.95)   # u, chosen per rock
SMALL_RADIUS = (0.42, 0.66)
HP = {ROCK_BIG: 3.0, ROCK_SMALL: 1.0}   # the player's shots to break one
FRAGMENTS = (2, 3)          # small rocks a big one breaks into (fewest, most)
FRAGMENT_KICK = 2.2         # u/s along the orbit, either way, on top of the parent's motion
FRAGMENT_RADIAL = 1.0       # u/s radially, either way: enough to see them part, not to flood the lane
FRAGMENT_LIFE = (6.0, 10.0) # s: a fragment crumbles on its own, so the lanes don't fill with gravel
GRACE = 0.70                # s: a new fragment can be shot but hits nothing else yet
ROCK_DAMAGE = 1             # hull a big rock takes from the ship, or hit points from an enemy
SMALL_KNOCK = 22.0          # u/s a small rock adds to the ship, away from the rock; it costs no hull
AVOID = 6.0                 # u: no rock is laid this close to the ship
# The herding push (u/s^2). The spring aims at the rock's own home radius, so the belt keeps its
# thickness instead of being pulled into a line. The along-orbit term aims at the circular speed
# where the rock is, so a knock drifts back instead of spiralling. The spring is weak.
HERD_SPRING = 0.14          # for each u off the rock's home radius
HERD_DAMP = 0.50            # for each u/s of radial speed
HERD_ORBIT = 0.45           # for each u/s off the circular speed where the rock is
CLEAR_TIME = (0.3, 1.5)     # s: when the sector is over, each rock crumbles within this
_HOME_UNSET = 5.0           # an aux radius below this was never set: herd toward BELT_RADIUS...
FREE = -1.0                 # ...except below 0: a rock no herd holds (the Giant's pieces)


class Broken(NamedTuple):
    """A rock that broke: where, how fast it was moving, and its kind (kinds.ROCK_KINDS)."""
    x: float
    z: float
    vx: float
    vz: float
    kind: int


def _homes(rng: np.random.Generator, n: int) -> np.ndarray:
    """Where each rock is herded to. Spread through the belt, never down into the inner lane."""
    raw = rng.normal(0.45, 0.80, n)
    return BELT_RADIUS + np.clip(raw, -1.05, 2.0 * BELT_SPREAD)


def _stream_angles(rng: np.random.Generator) -> np.ndarray:
    """BIG_ROCKS angles in CLUSTERS groups inside one arc of STREAM_ARC. The ends of the arc are
    fixed, so the open part of the orbit is exactly the rest of the circle."""
    span = (PER_CLUSTER - 1) * PACK
    gap = (STREAM_ARC - CLUSTERS * span) / (CLUSTERS - 1)
    a0 = float(rng.uniform(0.0, 2.0 * math.pi))
    angles = []
    cursor = 0.0
    for _ in range(CLUSTERS):
        base = np.arange(PER_CLUSTER) * PACK
        jitter = rng.uniform(-0.03, 0.03, PER_CLUSTER)
        jitter[0] = 0.0
        jitter[-1] = 0.0
        angles.append(a0 + cursor + np.clip(base + jitter, 0.0, span))
        cursor += span + gap
    return np.concatenate(angles)


def lay(rocks: Pool, rng: np.random.Generator, rs: float, gm: float, avoid=None) -> None:
    """Lay the belt: BIG_ROCKS big rocks in clusters along STREAM_ARC of the orbit at BELT_RADIUS,
    each at the circular speed for its own distance, none within AVOID of avoid (the ship's place,
    or None). Any rocks left from before go."""
    rocks.kill(rocks.live())
    _place_big(rocks, rng, _stream_angles(rng), rs, gm, avoid)


def refill(rocks: Pool, rng: np.random.Generator, rs: float, gm: float, avoid=None) -> int:
    """A later wave of the belt's sector starts: big rocks drift back into the stream until there
    are BIG_ROCKS again (fewer if the pool is full or the ship is in the way), each within
    REFILL_SPREAD of a rock already there, so the stream keeps its place and its gaps. With no
    rocks left, the belt is laid afresh. Returns how many came."""
    idx = rocks.live()
    if idx.size == 0:
        lay(rocks, rng, rs, gm, avoid)
        return rocks.count()
    n = min(BIG_ROCKS - int((rocks.kind[idx] == ROCK_BIG).sum()), rocks.capacity - idx.size)
    if n <= 0:
        return 0
    beside = rng.choice(idx, n)
    a = np.arctan2(rocks.pos[beside, 1], rocks.pos[beside, 0]) + rng.uniform(-REFILL_SPREAD, REFILL_SPREAD, n)
    return _place_big(rocks, rng, a, rs, gm, avoid)


def _place_big(rocks: Pool, rng: np.random.Generator, a: np.ndarray, rs: float, gm: float, avoid) -> int:
    """Big rocks at angles a on the belt, each at the circular speed for its distance, none within AVOID of avoid."""
    n = a.size
    home = _homes(rng, n)
    radius = rng.uniform(*BIG_RADIUS, n)
    angle = rng.uniform(0.0, 2.0 * math.pi, n)
    seed = rng.uniform(0.05, 2.0 * math.pi, n)
    pos = np.stack([home * np.cos(a), home * np.sin(a)], axis=1)
    keep = np.ones(n, dtype=bool)
    if avoid is not None:
        keep = gravity.radius(pos - np.asarray(avoid, dtype=float)) > AVOID + radius
    speed = gravity.circular_speed(home, rs, gm) if gm > 0.0 else np.zeros(n)
    vel = gravity.prograde(pos) * speed[:, None]
    aux = np.stack([home, seed], axis=1)
    k = int(keep.sum())
    return int(rocks.spawn(k, pos=pos[keep], vel=vel[keep], angle=angle[keep], radius=radius[keep],
                           hp=HP[ROCK_BIG], kind=ROCK_BIG, aux=aux[keep]).size)


def tear(rocks: Pool, rng: np.random.Generator, pieces) -> int:
    """Pieces a boss shed (Context.pieces: x, z, vx, vz, radius each) join the rocks as big rocks
    that no herd holds (FREE), as many as the pool has room for. Like a fragment, a new piece hits
    nothing for GRACE seconds, so it clears the body it left. Returns how many came."""
    if not pieces:
        return 0
    p = np.asarray(pieces, dtype=float).reshape(-1, 5)
    n = p.shape[0]
    aux = np.stack([np.full(n, FREE), rng.uniform(0.05, 2.0 * math.pi, n)], axis=1)
    return int(rocks.spawn(n, pos=p[:, 0:2], vel=p[:, 2:4], angle=rng.uniform(0.0, 2.0 * math.pi, n),
                           radius=p[:, 4], hp=HP[ROCK_BIG], kind=ROCK_BIG, aux=aux).size)


def herded(rocks: Pool, idx: np.ndarray) -> np.ndarray:
    """Which of rocks idx a herd holds to the belt: all but the FREE ones."""
    return rocks.aux[idx, 0] >= 0.0


def push(rocks: Pool, rs: float, gm: float) -> np.ndarray:
    """The herding push on every live rock, as a (capacity, 2) array in u/s^2 (zero for free
    slots). Rocks inside the innermost stable orbit get none: they are falling in. Nor do FREE
    rocks: no herd holds them."""
    out = np.zeros((rocks.capacity, 2))
    idx = rocks.live()
    if idx.size == 0 or gm <= 0.0:
        return out
    pos, vel = rocks.pos[idx], rocks.vel[idx]
    r = np.maximum(gravity.radius(pos), 1e-9)
    ok = (r > gravity.ISCO * rs) & herded(rocks, idx)
    if not ok.any():
        return out
    idx, pos, vel, r = idx[ok], pos[ok], vel[ok], r[ok]
    outward = pos / r[:, None]
    along = gravity.prograde(pos)
    v_out = np.einsum("ij,ij->i", vel, outward)
    v_along = np.einsum("ij,ij->i", vel, along)
    home = rocks.aux[idx, 0]
    home = np.where(home > _HOME_UNSET, home, BELT_RADIUS)
    radial = -HERD_SPRING * (r - home) - HERD_DAMP * v_out
    # Circular speed where the rock is now, so a knock doesn't turn into a spiral. The spring,
    # not the speed, is what walks it back to its home in the belt.
    tangential = HERD_ORBIT * (gravity.circular_speed(r, rs, gm) - v_along)
    out[idx] = outward * radial[:, None] + along * tangential[:, None]
    return out


def solid(rocks: Pool) -> np.ndarray:
    """The live rocks that can hit the ship, an enemy or a slug: all but fragments younger than GRACE."""
    idx = rocks.live()
    return idx[rocks.age[idx] >= GRACE]


def strike(rocks: Pool, idx, rng: np.random.Generator, damage: float = 1.0) -> list[Broken]:
    """Rocks idx (an index may repeat) each take damage; np.inf breaks them outright. A rock that
    breaks is removed, and a big one leaves FRAGMENTS small ones on its orbit (as many as the pool
    has room for). They share its home radius, so they fall back into the stream, and they crumble
    after FRAGMENT_LIFE. Returns the rocks that broke, for World's events and sparks."""
    idx = np.asarray(idx, dtype=np.intp)
    if idx.size == 0:
        return []
    np.subtract.at(rocks.hp, idx, damage)
    rocks.flash[idx] = 0.22
    gone = np.unique(idx[rocks.hp[idx] <= 0.0])
    broken = [Broken(float(rocks.pos[k, 0]), float(rocks.pos[k, 1]), float(rocks.vel[k, 0]),
                     float(rocks.vel[k, 1]), int(rocks.kind[k])) for k in gone]
    homes = rocks.aux[gone, 0].copy()
    rocks.kill(gone)
    for b, home in zip(broken, homes):
        if b.kind != ROCK_BIG:
            continue
        n = int(rng.integers(FRAGMENTS[0], FRAGMENTS[1] + 1))
        pos0 = np.array([b.x, b.z], dtype=float)
        dist = max(float(np.hypot(b.x, b.z)), 1e-9)
        outward = pos0 / dist
        along = gravity.prograde(pos0[None, :])[0]
        side = rng.uniform(-1.0, 1.0, n)
        rad = rng.uniform(-FRAGMENT_RADIAL, FRAGMENT_RADIAL, n)
        along_off = rng.uniform(-0.55, 0.55, n)
        pos = pos0 + along * along_off[:, None] + outward * rng.uniform(-0.35, 0.35, n)[:, None]
        vel = np.array([b.vx, b.vz]) + along * (side * FRAGMENT_KICK)[:, None] + outward * rad[:, None]
        jitter = rng.uniform(-0.35, 0.35, n)
        if home < 0.0:
            homes = np.full(n, FREE)         # a FREE rock's fragments are free too
        else:
            if home <= _HOME_UNSET:
                home = BELT_RADIUS
            homes = home + jitter
        aux = np.stack([homes, rng.uniform(0.05, 2.0 * math.pi, n)], axis=1)
        rocks.spawn(n, pos=pos, vel=vel, angle=rng.uniform(0.0, 2.0 * math.pi, n),
                    radius=rng.uniform(*SMALL_RADIUS, n), life=rng.uniform(*FRAGMENT_LIFE, n),
                    hp=HP[ROCK_SMALL], kind=ROCK_SMALL, aux=aux)
    return broken


def clear(rocks: Pool, rng: np.random.Generator) -> None:
    """The belt's sector is over: every rock crumbles away (World._age removes it) within CLEAR_TIME."""
    idx = rocks.live()
    if idx.size:
        rocks.life[idx] = rocks.age[idx] + rng.uniform(*CLEAR_TIME, idx.size)
