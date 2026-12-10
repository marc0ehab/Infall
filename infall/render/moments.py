"""Brief happenings that the black-hole shader draws. Looks only, like fx.py: nothing here
changes the game.

- Flares: where an enemy (or the ship) falls into the hole, the gas at the disk's inner edge at
  that angle lights up blue-white. The shader carries the hot clump round with the orbit and
  draws it out into an arc as it cools and fades; the photon ring flashes with it. What falls
  into the companion (sector 4) lights nothing: it has no disk. An enemy the tides tore apart
  (a "torn" event, sim/tear.py) lights the longest and brightest flare of its kind, unless the
  companion tore it. The strengths and the rise and fade are the simulation's (sim/flares.py),
  which keeps the same flares for the heat, so the look and the rule can't drift apart.
- The feeding glow: each of those swallows also feeds the disk. A feeding level rises by the
  flare's strength and falls away over a couple of seconds, and the whole disk is brighter by it,
  through the same uniform as the ripple's flash (the stronger of the two wins). One swallow
  shows a little; swallows close together stack, up to a cap under the ripple's own flash.
- The ripple: when a cleared wave makes the hole grow, a ring of gravitational waves spreads
  out from it across the play area, with the "hole grows" sound. Where its crest
  passes, what is on the plane is pushed out and back; the disk and the photon ring flare.
- The shock wave: when the shove pulse bursts (sim/pulse.py), the plane's picture round the burst
  is pushed outward for a moment, at the front the pulse's ring marks (render/weapons.py). It has a
  slot of its own in the shader, centred on the burst and not on the hole, and one runs at a time.

The game feeds it each frame's events with the picture's clock (Game.disk_time, which stops
while paused), and passes uniforms() to Renderer.render(). Ages are measured on that clock,
so a pause freezes a flare too.
"""
from __future__ import annotations

import math

from ..sim import companion, flares, pulse, tear, waves
from ..sim.flares import SHIP_STRENGTH, STRENGTH    # by what fell in; kept by the simulation, for the heat
from ..sim.kinds import WEAPON_PULSE
from ..sim.world import Event, World
from . import weapons as weapon_look

FLARES = 4                  # the shader's uFlares[] holds this many; the newest are kept
FLARE_RADIUS = 3.0          # r_s: the gas that lights up, at the disk's inner edge
FLARE_LIFE = flares.LIFE    # seconds after which a swallow's flare is dropped; it has faded long before. A torn
                            # enemy's, which fades more slowly, is kept as many of its own fades (flares.lasts)
FLARE_RISE = flares.RISE    # seconds to its brightest (the shader's flareGlow() uses the same)
FLARE_FADE = flares.FADE    # seconds for a swallow's light to fall to 1/e (likewise). A torn enemy's fades over
                            # flares.TORN_FADE: the shader gets how much more slowly (uFlareLinger, linger())
RING_FLASH = 0.5            # how much brighter the photon ring is per unit of flare light
FEED_FLASH = 0.12           # the disk is this much brighter per unit of feeding level (a drone's swallow is 1)...
FEED_CAP = 0.5              # ...and by this at most: under the ripple's flash at its peak (0.55). With the flash
                            # held at this at every moment tools/check_brightness.py measures, its rules pass
FEED_RISE = 0.3             # s a swallow's share of the level takes to come up, so the disk doesn't jump
FEED_FADE = 2.0             # s for it to fall to 1/e once the feeding stops
FEED_LIFE = 12.0            # s after which a swallow is dropped: it is under 0.3% of itself by then

RIPPLE_DELAY = 0.8          # s after the wave is cleared: with the "hole grows" sound (audio.cues.RULES)
RIPPLE_SPEED = 30.0         # u/s: it crosses the arena (60 u) in two seconds
RIPPLE_WIDTH = 3.0          # u
RIPPLE_RISE = 0.15          # s
RIPPLE_FADE = 1.6           # s for it to fall to 1/e
RIPPLE_LIFE = 3.5           # s, after which it is gone...
RIPPLE_END = 1.0            # ...having eased down to nothing over this last stretch (s)
DISK_FLASH = 0.6            # the disk is this much brighter at the ripple's strongest
GROW_RING_FLASH = 1.2       # and the photon ring this much

SHOCK_PUSH = 1.0            # u: how far the shock wave's front pushes the plane's picture outward at its strongest
SHOCK_WIDTH = 1.5           # u: the front's width (the push falls away over this, either side of it)
SHOCK_CORE = 1.6            # widths: nearer the burst than this the push eases to nothing (the shader's SHOCK_CORE)
SHOCK_RISE = 0.12           # the share of the ring's time (weapons.RING_TIME) the push takes to come up
SHOCK_OFF = (0.0, 0.0, -1.0, 1.0)   # uShock with no shock wave; uShockPush is 0 then, which is what switches it off


def _rise_and_fade(age: float, rise: float, fade: float) -> float:
    if age < 0.0:
        return 0.0
    x = min(age / rise, 1.0)
    return x * x * (3.0 - 2.0 * x) * math.exp(-age / fade)


def flare_life(age: float, fade: float = FLARE_FADE) -> float:
    """How bright a flare is at an age (s), 0 to 1: a quick rise, then a slow fade over `fade`
    (a swallow's by default). The simulation's own curve (flares.life)."""
    return flares.life(age, fade)


def _fade_of(flare: tuple) -> float:
    """A flare's own fade (s): its fourth entry, or a swallow's for one kept without (older tools)."""
    return flare[3] if len(flare) > 3 else FLARE_FADE


def linger(fade: float) -> float:
    """The shader's uFlareLinger for a flare with this fade (1/s): its light is a swallow's times
    exp(age x this). Exactly 0 for a swallow's own fade, which leaves the shader's sum as it was."""
    return 0.0 if fade == FLARE_FADE else 1.0 / FLARE_FADE - 1.0 / fade


def feeding_glow(level: float) -> float:
    """How much brighter the disk is at a feeding level: FEED_FLASH for each unit, up to FEED_CAP."""
    return min(FEED_FLASH * max(level, 0.0), FEED_CAP)


def ripple_strength(age: float) -> float:
    """How strong the ripple is at an age (s), 0 to 1. Over its last RIPPLE_END it eases down to
    nothing, so the disk's and the ring's flash don't drop off in one frame when it ends (they
    were still 7% and 13% up). Before that stretch it is exactly the rise and fade."""
    if age >= RIPPLE_LIFE:
        return 0.0
    x = min((RIPPLE_LIFE - age) / RIPPLE_END, 1.0)
    return _rise_and_fade(age, RIPPLE_RISE, RIPPLE_FADE) * (x * x * (3.0 - 2.0 * x))


def shock_strength(age: float) -> float:
    """How strong the shock wave is at an age (s), 0 to 1: up quickly, then down to nothing as
    the pulse's ring reaches its reach (weapons.RING_TIME). 0 before the burst and after."""
    u = age / weapon_look.RING_TIME
    if not 0.0 < u < 1.0:
        return 0.0
    x = min(u / SHOCK_RISE, 1.0)
    return x * x * (3.0 - 2.0 * x) * (1.0 - u) ** 1.5


def shock_push(dist: float, front: float, push: float, width: float = SHOCK_WIDTH) -> float:
    """How far the shader pushes the plane's picture outward at a distance from the burst, with
    the front at this radius and pushing this far (blackhole.frag's shockLookup, in any one unit)."""
    d = (dist - front) / width
    x = min(max(dist / (SHOCK_CORE * width), 0.0), 1.0)
    return push * math.exp(-0.5 * d * d) * x * x * (3.0 - 2.0 * x)


def shock(x: float, z: float, age: float, reach: float, rs: float = 1.0) -> dict:
    """The shader's uniforms for a pulse that burst at (x, z) (u) age seconds ago and reaches
    `reach` u: its front where the pulse's ring is (weapons.ring_radius). Off before the burst and
    once the ring is gone. rs: the hole's size (u), since the shader measures in r_s."""
    s = shock_strength(age)
    if s <= 0.0:
        return {"uShock": SHOCK_OFF, "uShockPush": 0.0}
    return {"uShock": (x / rs, z / rs, weapon_look.ring_radius(age, reach) / rs, SHOCK_WIDTH / rs),
            "uShockPush": SHOCK_PUSH * s / rs}


def quiet() -> dict:
    """The uniforms for no happenings at all."""
    out: dict = {f"uFlares[{i}]": (0.0, -1.0, 0.0, FLARE_RADIUS) for i in range(FLARES)}
    out.update({f"uFlareLinger[{i}]": 0.0 for i in range(FLARES)})
    out["uRingFlash"] = 0.0
    out["uRipple"] = (-1.0, 0.0, 1.0)
    out["uDiskFlash"] = 0.0
    out["uShock"] = SHOCK_OFF
    out["uShockPush"] = 0.0
    return out


class Moments:
    def __init__(self):
        self.flares: list[tuple] = []     # (angle at birth, born at, strength, fade); with no fade, a swallow's
        self.meals: list[tuple[float, float]] = []               # what the disk was fed: (born at, strength)
        self.ripple_born: float | None = None                    # when the latest ripple starts
        self.pulse: tuple[float, float, float, float] | None = None    # the last pulse: x, z (u), born at, its reach (u)

    def reset(self) -> None:
        self.flares.clear()
        self.meals.clear()
        self.ripple_born = None
        self.pulse = None

    def feed(self, events: list[Event], now: float, world: World | None = None) -> None:
        """Take note of this frame's events. now: the picture's clock. world: for whether a
        cleared wave makes the hole grow (no ripple without it), whether the companion took
        what fell in or tore what was torn (no flare then and no feeding: it has no disk), and
        where a pulse burst and how far it reaches (no shock wave without it)."""
        second = world.second if world is not None else None
        if world is not None and world.pulse_at is None:         # a new weapon in its place: nothing of it stays
            self.pulse = None
        for e in events:
            if e.kind in ("swallow", "player_swallowed") and companion.took(second, e.x, e.z):
                continue
            if e.kind == "torn" and world is not None and tear.by_companion(second, e.x, e.z, world.rs, world.gm):
                continue
            if e.kind in ("swallow", "torn", "player_swallowed"):
                strength, fade = flares.of(e.kind, e.value)
                self.flares.append((math.atan2(e.z, e.x), now, strength, fade))
                self.meals.append((now, strength))
            elif e.kind == "wave_clear" and world is not None and world.tuning.waves and \
                    waves.grows_after(int(e.value), world.tuning.hole_growth_scale):
                self.ripple_born = now + RIPPLE_DELAY
            elif e.kind == "weapon" and int(e.value) == WEAPON_PULSE and world is not None and \
                    world.pulse_at is not None:
                self.pulse = (world.pulse_at[0], world.pulse_at[1], now, pulse.reach(world.boons))
        self.flares = [f for f in self.flares if now - f[1] < flares.lasts(_fade_of(f))][-FLARES:]
        self.meals = [m for m in self.meals if now - m[0] < FEED_LIFE]

    def feeding(self, now: float) -> float:
        """The feeding level at now: each swallow's strength, up over FEED_RISE and away over FEED_FADE."""
        return sum(strength * _rise_and_fade(now - born, FEED_RISE, FEED_FADE) for born, strength in self.meals)

    def uniforms(self, now: float, rs: float = 1.0) -> dict:
        """The black-hole shader's uniforms for what is happening at now. rs: the hole's size
        now (u), since the shader measures in r_s."""
        out = quiet()
        flash = 0.0
        for i, flare in enumerate(self.flares):
            angle, born, strength = flare[:3]
            age = max(now - born, 0.0)
            out[f"uFlares[{i}]"] = (angle, age, strength, FLARE_RADIUS)
            out[f"uFlareLinger[{i}]"] = linger(_fade_of(flare))
            flash += RING_FLASH * strength * flare_life(age, _fade_of(flare))
        if self.ripple_born is not None:
            age = now - self.ripple_born
            s = ripple_strength(age)
            if s > 0.0:
                out["uRipple"] = (RIPPLE_SPEED * age / rs, s, RIPPLE_WIDTH / rs)
                out["uDiskFlash"] = DISK_FLASH * s
                flash += GROW_RING_FLASH * s
        if self.meals:                                           # the disk, fed: the stronger of this and the ripple's
            out["uDiskFlash"] = max(out["uDiskFlash"], feeding_glow(self.feeding(now)))
        if self.pulse is not None:
            x, z, born, reach = self.pulse
            out.update(shock(x, z, now - born, reach, rs))
        out["uRingFlash"] = flash
        return out
