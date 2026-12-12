"""The game world: the hole, the player's ship, enemies, shots and particles, one step at a time.

World.step(actions) advances everything by one fixed step (tuning.DT). It uses no clock, no
OpenGL and no window, and all randomness comes from generators seeded at the start, so the
same seed and the same actions always give the same game. The renderer only reads the pools
and the events of the last step.

The waves come from waves.Director, in sectors when Tuning.campaign is on (sectors.py), how each
enemy kind flies from enemies.steer (the bosses from bosses.py), the debris belt's rocks from
debris.py, the pulsar's beam from beam.py, the companion hole from companion.py, the second
weapon's charges from weapons.py and what it does from pulse.py and lance.py, and which
circles touch from collide.pairs. Clearing the campaign's last sector wins the run (World.won,
sectors.wins), unless Tuning.endless sends the sectors round again.

Two rules of phase 4 stay off until the user turns them on: the tides' tear (Tuning.tear,
tear.py), and the heat of the disk's flares (Tuning.heat, flares.py). World.flares holds the
flares either way; nothing reads them while the heat is off.
"""
from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass

import numpy as np

from . import (beam, bosses, collide, companion, debris, enemies, flares, gravity, lance, pulse, sectors, tear,
               upgrades, waves, weapons)
from .actions import Actions
from .kinds import (BOSS_ARRIVES, BOSS_FALLS, BOSS_KINDS, ROCK_BIG, SHADE, WEAPON_CHARGED, WEAPON_EMPTY, WEAPON_LANCE,
                    WEAPON_PULSE, WON_JUMPED, WON_WAITING)
from .pool import Pool
from .tuning import ARCADE, DT, ORBITAL, Tuning

# Particle kinds; the renderer picks colour, size and fading for each
SPARK, EXHAUST, FLASH, DEBRIS = 0, 1, 2, 3
REFILL_DONE = 1e-9       # s: a refill counted down to this is done (8 s in steps of 1/120 leaves a crumb either way)

EVENT_KINDS = (
    "shot",              # the player fired
    "hit",               # a player's shot struck an enemy or a rock
    "kill",              # an enemy was destroyed (value: its kind)
    "swallow",           # an enemy fell into the hole (value: its kind)
    "spawn",             # an enemy arrived (value: its kind)
    "enemy_fire",        # an enemy fired (value: the shot's kind)
    "player_hit",        # the ship was damaged (value: hull left)
    "player_died",       # the hull ran out
    "player_swallowed",  # the ship fell into the hole
    "respawn",           # a new ship
    "extra_life",        # (value: lives now)
    "wave_start",        # (value: the wave)
    "wave_clear",        # (value: the wave)
    "game_over",
    "sector_start",      # the campaign: a sector opens, just before its first wave_start (value: the run's sector number)
    "sector_clear",      # the campaign: a sector's last wave was cleared, just after its wave_clear (value: the same)
    "upgrade",           # the campaign: a card was taken (value: its place in upgrades.CARDS; the six upgrades first)
    "boss",              # a boss came in or is beaten (value: kinds.BOSS_ARRIVES or BOSS_FALLS), where it is
    "rock_break",        # a rock of the debris belt broke (value: its kind, kinds.ROCK_KINDS)
    "beam",              # the pulsar's beam warns or sweeps (value: kinds.BEAM_WARNS or BEAM_SWEEPS), where it comes in
    "beam_hit",          # the pulsar's beam burned an enemy (value: its kind); a burned ship is a player_hit
    "shield",            # the Shade's shield burned off or came back (value: kinds.SHIELD_DOWN or SHIELD_UP), where it is
    "won",               # the campaign's last sector was cleared: the run is won and over (World.won); where the ship
                         # was (value: kinds.WON_JUMPED, or WON_WAITING if no ship was out to jump clear)
    "weapon",            # the second weapon, at the ship (value: kinds.WEAPON_PULSE or WEAPON_LANCE as it fires,
                         # WEAPON_CHARGED as a charge comes back, WEAPON_EMPTY for a press with none ready)
    "torn",              # the tides tore an enemy apart (sim/tear.py; value: its kind), where it was torn. It
                         # counts as a swallow in every way but its event
)


@dataclass
class Event:
    """Something that happened during the last step, for sound and effects. kind is one of EVENT_KINDS."""
    kind: str
    x: float
    z: float
    value: float = 0.0
    points: int = 0      # what it scored (kill, swallow, torn, wave_clear)


class World:
    def __init__(self, seed: int = 0, tuning: Tuning | None = None):
        self.tuning = t = tuning or Tuning()
        self.seed = seed
        self.rng = np.random.default_rng(seed)               # anything that changes play
        self.fx_rng = np.random.default_rng([seed, 1])       # particles only
        first = sectors.first_wave(t.start_sector) if t.campaign else 1
        if t.campaign and t.start_at_boss:                   # --boss: the sector's last wave, its boss's
            first += sectors.WAVES_PER_SECTOR - 1
        # A run started at a later sector (--sector) has the hole as the waves before would have grown
        # it. The sandbox's hole starts as set; if N turns the waves on, it grows to the sector's.
        self.rs = t.rs * waves.hole_growth(first, t.hole_growth_scale) if t.waves and first > 1 else t.rs
        self.time = 0.0
        self.steps = 0
        self.ship = Pool(1)
        self.enemies = Pool(t.enemy_cap)
        self.shots = Pool(512)                               # the player's
        self.bullets = Pool(512)                             # the enemies'
        self.particles = Pool(t.particle_cap)
        self.rocks = Pool(debris.ROCK_CAP)                   # the debris belt's, in its sector
        self.pools = (self.ship, self.enemies, self.shots, self.bullets, self.particles, self.rocks)
        self.beam = beam.Beam(t.enemy_cap)                   # the pulsar's, in its sector
        self.companion = companion.Companion()               # the second hole, in its sector
        self.director = waves.Director(self.rng, t.arena_radius, first_wave=first, size=t.wave_size_scale,
                                       gap=t.group_gap_scale, campaign=t.campaign,
                                       open_sector=t.campaign and t.start_at_boss)
        self.events: list[Event] = []
        self.score = 0
        self.kills = 0
        self.swallowed = 0
        self.deaths = 0
        self.lives = t.lives                      # ships left, counting the one flying
        self.game_over = False                    # the run is over: lost, or won
        self.won = False                          # it was won: the campaign's last sector cleared (sectors.wins)
        self.chain = 0                            # kills since the ship was last hit
        self.next_extra_life = t.extra_life_every
        self.taken: list[str] = []                # the cards taken this run, the weapon's too (keys, in order)
        self.offers: tuple[str, ...] = ()         # between sectors: the cards on offer until one is picked
        self.boons = upgrades.NONE                # what the cards taken do (upgrades.Boons)
        self.weapon: str | None = None            # the second weapon taken (weapons.KEYS), or None
        self.charges = 0                          # its whole charges ready
        self.refill = 0.0                         # seconds until the next charge comes back (0 when full)
        self.weapon_held = False                  # its button as it was last step (a press is held now, not then)
        self.lance_left = 0.0                     # seconds the live lance has left (0: none)
        self.lance_points = np.zeros((0, 2))      # the lance's path as last traced, from the ship's nose, an
                                                  # (n, 2) array; empty in a step that traced none
        self.lance_status = ""                    # how that path ended (lance.ENDS or lance.FALLS); "" with none
        self.pulse_at: tuple[float, float, float] | None = None   # the last pulse's burst: (x, z, world time)
        self.flares: list[tuple[float, float, float]] = []    # the disk's live flares (sim/flares.py), each
                                                  # (born at, in world time; its strength; its fade, s)
        self.charged_at: float | None = None      # world time a spent charge last came back, and of the last
        self.empty_at: float | None = None        # press with none ready: when the HUD's meter flashes
        self.hull = t.hull
        self.aim = np.array([0.0, -1.0])          # unit vector; starts pointing north
        self.thrust = np.zeros(2)                 # the ship's thrust this step (u/s^2), for drawing
        self.fire_cooldown = 0.0
        self.invulnerable = 0.0
        self.respawn_timer = 0.0
        self._respawn()
        if t.weapon is not None:                  # tools and demos: the run starts with it
            self.give_weapon(t.weapon)

    # ------------------------------------------------------------ derived values
    @property
    def gm(self) -> float:
        t = self.tuning
        return gravity.gm_of(self.rs, t.light_speed, t.gravity_scale)

    @property
    def swallow_radius(self) -> float:
        return self.tuning.swallow_factor * self.rs

    @property
    def near_radius(self) -> float:
        return self.tuning.near_factor * self.rs

    @property
    def second(self) -> gravity.Second | None:
        """The companion as a second hole for gravity's functions, or None while it is away."""
        return companion.second(self.companion, self.rs, self.tuning)

    @property
    def player_alive(self) -> bool:
        return bool(self.ship.alive[0])

    @property
    def max_hull(self) -> int:
        """A new ship's hull points: the difficulty's, plus the upgrades'."""
        return self.tuning.hull + self.boons.hull

    @property
    def multiplier(self) -> int:
        t = self.tuning
        return 1 + min(self.chain // t.chain_per_level, t.max_multiplier - 1)

    def set_rs(self, rs: float) -> None:
        self.rs = max(0.05, float(rs))

    def digest(self) -> str:
        """A fingerprint of the whole state, for checking that runs repeat exactly."""
        h = hashlib.sha1()
        for pool in self.pools:
            if pool is self.rocks and not pool.alive.any():
                continue                         # no belt: the digest is what it was before there were rocks
            for a in (pool.alive, pool.pos, pool.vel, pool.angle, pool.age, pool.hp,
                      pool.state, pool.timer, pool.aux):
                h.update(np.ascontiguousarray(a).tobytes())
        d = self.director
        h.update(np.array([self.rs, self.time, self.score, self.hull, self.swallowed, self.lives, self.chain,
                           d.wave, d.timer, d.pending, float(self.game_over)]).tobytes())
        h.update(d.state.encode())
        if self.taken or self.offers:            # only once there is something, so older digests stay as recorded
            h.update(f"{','.join(self.taken)}/{','.join(self.offers)}".encode())
        if self.beam.phase != beam.OFF:          # only in the pulsar's sector, for the same reason
            h.update(self.beam.numbers().tobytes())
            h.update(self.beam.burned.tobytes())
        if self.companion.on or companion.active(self.companion):     # only in the companion's sector
            h.update(self.companion.numbers().tobytes())
        if self.won:                             # only once it is, for the same reason
            h.update(b"won")
        if self.weapon is not None:              # only once one is taken, for the same reason (charged_at
            h.update(self.weapon.encode())       # and empty_at only time the HUD's flashes, so they stay out)
            h.update(np.array([self.charges, self.refill, float(self.weapon_held), self.lance_left,
                               -1.0 if self.pulse_at is None else self.pulse_at[2]]).tobytes())
        if tear.on(self.tuning):                 # a rule's state only while that rule is on, for the same reason
            h.update(b"tear")
            h.update(self.enemies.strain.tobytes())
        if flares.heat_on(self.tuning):
            h.update(b"heat")
            h.update(np.array(self.flares, dtype=float).tobytes())
        return h.hexdigest()

    def context(self) -> enemies.Context:
        """What the enemies may know this step."""
        t = self.tuning
        return enemies.Context(dt=DT, time=self.time, rs=self.rs, gm=self.gm,
                               arena_radius=t.arena_radius, ship_pos=self.ship.pos[0].copy(),
                               ship_vel=self.ship.vel[0].copy(), ship_alive=self.player_alive, rng=self.rng,
                               speed=t.enemy_speed_scale, fire_rate=t.gunner_fire_scale,
                               slug_speed=t.slug_speed_scale, second=self.second,
                               beam=self.beam if self.beam.phase != beam.OFF else None)

    def spawn_enemy(self, kind: int, x: float, z: float) -> int | None:
        """Bring in one enemy (the director's orders, and the sandbox keys). While the companion is
        in, a boss comes in across the hole from it, at the same distance, not into its pull."""
        if kind in BOSS_KINDS and companion.active(self.companion):
            a = self.companion.angle + math.pi
            r = math.hypot(x, z)
            x, z = r * math.cos(a), r * math.sin(a)
        k = enemies.spawn(self.enemies, kind, (x, z), self.context())
        if k is not None:
            self.beam.burned[k] = False          # a new enemy in an old slot hasn't been burned this sweep
            self.events.append(Event("spawn", x, z, kind))
            if kind in BOSS_KINDS:
                self.events.append(Event("boss", x, z, BOSS_ARRIVES))
        return k

    # ------------------------------------------------------------ the step
    def step(self, act: Actions) -> None:
        t = self.tuning
        self.events.clear()
        for pool in self.pools:
            pool.remember()

        if act.pick is not None and self.offers:
            self._take(act.pick)
        ship_push = self._control_ship(act)
        self._use_weapon(act)
        if t.waves and not self.game_over:
            self._run_director()
        if self.beam.phase != beam.OFF:
            for name, x, z, value in beam.update(self.beam, DT, self.rng, t.arena_radius):
                self.events.append(Event(name, x, z, value))
        if self.companion.on or companion.active(self.companion):
            companion.update(self.companion, DT, self.rs, self.gm)
        ctx = self.context()
        enemy_push, fire = enemies.steer(self.enemies, ctx)
        for name, x, z, value in ctx.events:
            self.events.append(Event(name, x, z, value))
        if ctx.pieces:                           # the Giant's armour, torn off by the tides
            debris.tear(self.rocks, self.rng, ctx.pieces)
        self._enemy_fire(fire)
        rock_push = debris.push(self.rocks, self.rs, self.gm) if self.rocks.alive.any() else None
        self._move([(self.ship, ship_push, 1.0, self._ship_swallowed),
                    (self.enemies, enemy_push, 1.0, self._enemies_swallowed),
                    (self.shots, None, t.shot_gravity, self.shots.kill),
                    (self.bullets, None, t.bullet_gravity, self.bullets.kill),
                    (self.particles, None, 1.0, self.particles.kill),
                    (self.rocks, rock_push, 1.0, self.rocks.kill)])      # a swallowed rock doesn't feed the hole
        if tear.on(t):                           # after the move: what a hole swallowed this step is swallowed, not torn
            torn = tear.build(self.enemies, self.rs, self.gm, self.second, DT)
            if torn.size:
                self._enemies_swallowed(torn, "torn")
        self._drag(ctx)
        self._collide()
        if self.flares:
            self._heat()
        self._age()
        if t.waves:
            self._grow_hole()
        self.time += DT
        self.steps += 1

    def _control_ship(self, act: Actions) -> np.ndarray:
        t = self.tuning
        self.fire_cooldown = max(0.0, self.fire_cooldown - DT)
        self.invulnerable = max(0.0, self.invulnerable - DT)
        if act.aim is not None:
            a = np.asarray(act.aim, dtype=float)
            n = math.hypot(a[0], a[1])
            if n > 1e-6:
                self.aim = a / n
        if not self.player_alive:
            self.thrust[:] = 0.0
            if not self.game_over:
                self.respawn_timer -= DT
                if self.respawn_timer <= 0.0:
                    self._respawn()
            return np.zeros((1, 2))

        move = np.asarray(act.move, dtype=float)
        m = math.hypot(move[0], move[1])
        if m > 1.0:
            move = move / m
            m = 1.0
        self.thrust = move * (t.boost_thrust * self.boons.boost if act.boost else t.thrust)
        pos, vel = self.ship.pos[0], self.ship.vel[0]
        push = self.thrust.copy()
        r = math.hypot(pos[0], pos[1])
        if r > t.arena_radius:                       # the soft wall
            push -= pos / r * (r - t.arena_radius) * t.wall_push
        self.ship.angle[0] = math.atan2(self.aim[1], self.aim[0])

        if m > 0.1:                                  # exhaust
            back = -move / m
            n = 3 if act.boost else 1
            jitter = self.fx_rng.normal(0.0, 3.0, (n, 2))
            speed = (35.0 if act.boost else 22.0) + 8.0 * self.fx_rng.random(n)
            self.particles.spawn(n, pos=pos + back * 0.9, vel=vel + back * speed[:, None] + jitter,
                                 life=0.25 + 0.2 * self.fx_rng.random(n), kind=EXHAUST)
        if act.fire and self.fire_cooldown <= 0.0:
            b = self.boons
            self.fire_cooldown = t.fire_interval * b.fire_interval
            v = vel + self.aim * t.shot_speed
            muzzle = pos + self.aim * 1.3
            side = np.array([-self.aim[1], self.aim[0]]) * upgrades.TWIN_GAP
            for k in range(b.guns):                # side by side, across the aim line
                off = (k - 0.5 * (b.guns - 1)) * 2.0
                self.shots.spawn(1, pos=muzzle + side * off if b.guns > 1 else muzzle, vel=v,
                                 angle=math.atan2(v[1], v[0]), radius=t.shot_radius, life=t.shot_life * b.shot_life)
            self.events.append(Event("shot", pos[0], pos[1]))
        return push[None, :]

    def _run_director(self) -> None:
        t = self.tuning
        orders = self.director.update(DT, self.enemies.count(), hold=bool(self.offers))   # the pick holds the break
        for name, wave in self.director.events:
            points = self._points(t.wave_clear_bonus * wave) if name == "wave_clear" else 0
            self._award(points)
            self.events.append(Event(name, 0.0, 0.0, wave, points))
            ship = self.ship.pos[0] if self.player_alive else None
            if name == "sector_start" and sectors.at(wave) is sectors.DEBRIS:     # wave: here the sector's number
                debris.lay(self.rocks, self.rng, self.rs, self.gm, ship)
            if name == "sector_start" and sectors.at(wave) is sectors.PULSAR:
                beam.start(self.beam, self.rng)
            if name == "sector_start" and sectors.at(wave) is sectors.COMPANION:
                # It comes in on the far side of the hole from the ship (north, with no ship: a new
                # ship comes in due south).
                angle = math.atan2(ship[1], ship[0]) + math.pi if ship is not None else -0.5 * math.pi
                companion.start(self.companion, angle)
            if (name == "wave_start" and t.campaign and sectors.sector_of(wave) is sectors.DEBRIS
                    and sectors.wave_in_sector(wave) > 1):
                debris.refill(self.rocks, self.rng, self.rs, self.gm, ship)
            if name == "sector_clear":
                won = sectors.wins(t, wave)
                if not won:                                  # the run goes on: a card for the next sector (the
                                                             # weapons, for a run without one: nothing drawn)
                    self.offers = upgrades.offers(self.rng, self.taken)
                if sectors.at(wave) is sectors.DEBRIS:
                    debris.clear(self.rocks, self.rng)
                if sectors.at(wave) is sectors.PULSAR:
                    beam.stop(self.beam)
                if sectors.at(wave) is sectors.COMPANION:
                    companion.stop(self.companion)
                    debris.clear(self.rocks, self.rng)       # what is left of the Giant's armour
                if won:
                    self._win()
        for o in orders:
            self.spawn_enemy(o.kind, o.x, o.z)

    def _win(self) -> None:
        """The campaign's last sector is cleared (sectors.wins): the run is won, and over. The ship
        jumps clear in a flash and leaves the world, so nothing can take a ship after the win; then
        the run ends as a lost one does, with "won" in place of "game_over"."""
        x, z = self.ship.pos[0]
        jumped = self.player_alive          # a ship waiting to come back has nothing to jump clear
        if jumped:
            self._burst(x, z, self.ship.vel[0], 40, 30.0, EXHAUST, 0.3, 0.9)
            self._burst(x, z, self.ship.vel[0], 3, 0.0, FLASH, 0.3, 0.45)
            self.ship.kill(0)
        self.won = True
        self.game_over = True
        self.events.append(Event("won", float(x), float(z), float(WON_JUMPED if jumped else WON_WAITING)))

    def _take(self, pick: int) -> None:
        """The player picked offers[pick]: it lasts the run. An armour upgrade mends the ship too.
        A weapon card arms the ship, its charges full, in place of any weapon it had (as
        give_weapon does); a more-charge card starts the new charge filling, and a quicker-charge
        card shortens the refill that is running."""
        if not 0 <= pick < len(self.offers):
            return
        key = self.offers[pick]
        self.offers = ()
        if key in upgrades.WEAPONS:
            self.taken = self._taken_with(key)
        else:
            self.taken.append(key)
        before = self.boons
        self.boons = upgrades.boons_of(self.taken)
        if self.player_alive:
            self.hull += self.boons.hull - before.hull
        if key in upgrades.WEAPONS:
            self._arm(key)
        elif self.weapon is not None:
            if self.charges < weapons.most_charges(self.weapon, self.boons):
                whole = weapons.refill_time(self.weapon, self.boons)
                self.refill = min(self.refill, whole) if self.refill > 0.0 else whole
        self.events.append(Event("upgrade", 0.0, 0.0, upgrades.index_of(key)))

    # ------------------------------------------------------------ the second weapon
    def give_weapon(self, weapon: str) -> None:
        """Arm the ship with this second weapon (weapons.KEYS), its charges full, in place of any
        it had: the sandbox's keys, Tuning.weapon, tests and demos. World.taken follows, as if its
        card had been taken: the other weapon's card and improvements go, and this one's joins if
        it isn't there. No event, and nothing drawn from the generators."""
        if weapon not in upgrades.WEAPONS:
            raise ValueError(f"no such weapon: {weapon!r}")
        self.taken = self._taken_with(weapon)
        before = self.boons
        self.boons = upgrades.boons_of(self.taken)
        if self.player_alive:
            self.hull += self.boons.hull - before.hull
        self._arm(weapon)

    def _taken_with(self, weapon: str) -> list[str]:
        """World.taken with this weapon's card in place of the other's: the other weapon's card and
        improvements go, and this one's card joins at the end if it isn't there yet."""
        gone = {w for w in upgrades.WEAPONS if w != weapon}
        gone |= {c.key for w in gone for c in upgrades.IMPROVEMENTS[w]}
        taken = [key for key in self.taken if key not in gone]
        if weapon not in taken:
            taken.append(weapon)
        return taken

    def _arm(self, weapon: str) -> None:
        """This weapon is the ship's from now, its charges full and nothing of the last one live."""
        self.weapon = weapon
        self.charges = weapons.most_charges(weapon, self.boons)
        self.refill = 0.0
        self.lance_left = 0.0
        self.lance_points = np.zeros((0, 2))
        self.lance_status = ""
        self.pulse_at = None
        self.charged_at = self.empty_at = None

    def _use_weapon(self, act: Actions) -> None:
        """The second weapon's step: its refill runs on, and a press of its button (held now, not
        last step) fires it, or clicks dry with no charge ready. A press while the lance still burns
        does nothing at all: one lance at a time, and no charge spent on it. Nothing fires with no
        weapon, with the ship gone or once the run is over; the button is still remembered, so one
        held through any of those isn't a press when it ends."""
        pressed = act.weapon and not self.weapon_held
        self.weapon_held = bool(act.weapon)
        if self.weapon is None or self.game_over:
            return
        self._refill(DT)
        if not pressed or not self.player_alive or self.lance_left > 0.0:
            return
        x, z = (float(v) for v in self.ship.pos[0])
        if self.charges <= 0:
            self.empty_at = self.time
            self.events.append(Event("weapon", x, z, WEAPON_EMPTY))
            return
        if self.refill <= 0.0:                       # it was full: this charge starts to come back
            self.refill = weapons.refill_time(self.weapon, self.boons)
        self.charges -= 1
        if self.weapon == weapons.PULSE:
            told: list[tuple[str, float, float, float]] = []
            pulse.burst(self.ship.pos[0], pulse.reach(self.boons), self.enemies, self.rocks, self.bullets, told)
            self.pulse_at = (x, z, self.time)
            self.events.append(Event("weapon", x, z, WEAPON_PULSE))
            for name, ex, ez, value in told:
                self.events.append(Event(name, ex, ez, value))
        else:
            self.lance_left = lance.TIME             # _collide_lance traces it and burns with it, from this step on
            self.events.append(Event("weapon", x, z, WEAPON_LANCE))

    def _refill(self, seconds: float) -> None:
        """Take this many seconds off the wait for the next charge: a step's own, or an enemy the
        hole took (weapons.SWALLOW_REFILL). When a charge comes back the next one starts to fill,
        with whatever was left over, if any is still spent. Nothing once the run is over, though
        the hole still takes enemies behind the game-over screen."""
        if self.weapon is None or self.game_over or self.refill <= 0.0:
            return
        most = weapons.most_charges(self.weapon, self.boons)
        self.refill -= seconds
        while self.refill <= REFILL_DONE and self.charges < most:
            self.charges += 1
            self.charged_at = self.time
            x, z = (float(v) for v in self.ship.pos[0])
            self.events.append(Event("weapon", x, z, WEAPON_CHARGED))
            self.refill = self.refill + weapons.refill_time(self.weapon, self.boons) if self.charges < most else 0.0
        if self.charges >= most:
            self.refill = 0.0

    def _collide_lance(self) -> None:
        """The live lance, traced again from the ship's nose along the aim as it is now
        (lance.trace): every enemy its path crosses loses this step's share of its damage
        (lance.step_damage), a boss what bosses.lanced says. A kill scores as a shot's does. There
        are no hit events: it burns for its whole time, 120 steps a second. With no lance live,
        no ship to fire it, or the run over, there is no path."""
        if self.lance_left <= 0.0 or not self.player_alive or self.game_over:
            self.lance_left = 0.0
            if len(self.lance_points):
                self.lance_points = np.zeros((0, 2))
                self.lance_status = ""
            return
        self.lance_points, self.lance_status = lance.trace(self)
        self.lance_left -= DT
        if self.lance_left < 0.5 * DT:               # counted down in steps: no crumb of a step is left over
            self.lance_left = 0.0
        ei = self.enemies.live()
        if ei.size == 0:
            return
        hit = ei[lance.crossed(self.lance_points, self.enemies.pos[ei], self.enemies.radius[ei])]
        if hit.size == 0:
            return
        damage = np.full(hit.size, lance.step_damage(self.boons))
        told: list[tuple[str, float, float, float]] = []
        boss = np.isin(self.enemies.kind[hit], BOSS_KINDS)
        if boss.any():
            damage[boss] = bosses.lanced(self.enemies, hit[boss], damage[boss], told)
        self.enemies.hp[hit] -= damage
        self.enemies.flash[hit[damage > 0.0]] = 0.08
        for name, x, z, value in told:
            self.events.append(Event(name, x, z, value))
        for k in hit[self.enemies.hp[hit] <= 0.0]:
            self._kill_enemy(int(k))

    def _enemy_fire(self, fire: list[enemies.FireOrder]) -> None:
        for f in fire:
            b = enemies.BULLETS[f.kind]
            self.bullets.spawn(1, pos=(f.x, f.z), vel=(f.vx, f.vz), angle=math.atan2(f.vz, f.vx),
                               radius=b.radius, life=b.life, kind=f.kind)
            self.events.append(Event("enemy_fire", f.x, f.z, f.kind))

    def _move(self, groups) -> None:
        """Move every live body of every pool in one gravity call.

        groups: (pool, push array or None, gravity scale, what to call with swallowed indices).
        """
        parts = [(pool, pool.live(), push, scale, on_swallow) for pool, push, scale, on_swallow in groups]
        parts = [p for p in parts if p[1].size]
        if not parts:
            return
        pos = np.concatenate([pool.pos[idx] for pool, idx, *_ in parts])
        vel = np.concatenate([pool.vel[idx] for pool, idx, *_ in parts])
        push = np.concatenate([np.zeros((idx.size, 2)) if push is None else push[idx]
                               for _, idx, push, _, _ in parts])
        gm = np.concatenate([np.full(idx.size, self.gm * scale) for _, idx, _, scale, _ in parts])
        pos, vel, swallowed = gravity.move(pos, vel, push, DT, self.rs, gm, self.near_radius,
                                           self.tuning.substeps, self.swallow_radius, self.second)
        start = 0
        for pool, idx, _, _, on_swallow in parts:
            end = start + idx.size
            pool.pos[idx], pool.vel[idx] = pos[start:end], vel[start:end]
            if swallowed[start:end].any():
                on_swallow(idx[swallowed[start:end]])
            start = end

    def _drag(self, ctx: enemies.Context) -> None:
        t = self.tuning
        if self.player_alive and t.flight in (ARCADE, ORBITAL):
            pos, vel = self.ship.pos[:1], self.ship.vel[:1]
            r = float(gravity.radius(pos)[0])
            if t.flight == ARCADE:
                target, rate = np.zeros((1, 2)), t.arcade_drag
            elif r > t.orbital_assist_min * self.rs:
                target = gravity.prograde(pos) * gravity.circular_speed(r, self.rs, self.gm)
                rate = t.orbital_drag
            else:
                target, rate = None, 0.0
            if target is not None:
                self.ship.vel[:1] = target + (vel - target) * math.exp(-rate * DT)
        enemies.drag(self.enemies, ctx)

    def _collide_beam(self) -> None:
        """The pulsar's beam, sweeping: it burns each enemy it touches where it is at least
        beam.THRESHOLD strong, once a sweep: ENEMY_DAMAGE hit points (a kill that scores
        nothing) and a shove along the beam. A boss takes its burn in its own way (bosses.burn:
        the Shade's shield burns off instead). The ship's burn is _ship_against_beam."""
        ei = self.enemies.live()
        if ei.size == 0:
            return
        s = beam.strength(self.beam, self.enemies.pos[ei], self.rs, self.enemies.radius[ei])
        hit = ei[(s >= beam.THRESHOLD) & ~self.beam.burned[ei]]
        if hit.size == 0:
            return
        self.beam.burned[hit] = True
        self.enemies.vel[hit] += beam.direction(self.beam) * beam.SHOVE
        damage = np.full(hit.size, beam.ENEMY_DAMAGE)
        told: list[tuple[str, float, float, float]] = []
        boss = np.isin(self.enemies.kind[hit], BOSS_KINDS)
        if boss.any():
            damage[boss] = bosses.burn(self.enemies, hit[boss], told)
        self.enemies.hp[hit] -= damage
        self.enemies.flash[hit] = 0.08
        for k in hit:
            x, z = self.enemies.pos[k]
            self._burst(x, z, self.enemies.vel[k] * 0.1, 6, 14.0, SPARK, 0.15, 0.35)
            self.events.append(Event("beam_hit", x, z, int(self.enemies.kind[k])))
        for name, x, z, value in told:
            self.events.append(Event(name, x, z, value))
        for k in hit[self.enemies.hp[hit] <= 0.0]:
            self._kill_enemy(int(k), scored=False)

    def _ship_against_beam(self) -> bool:
        """The ship in the pulsar's beam, where it is at least beam.THRESHOLD strong: it loses
        SHIP_DAMAGE hull and is pushed along the beam. True if it was burned (then nothing else
        hits it this step)."""
        s = beam.strength(self.beam, self.ship.pos[:1], self.rs, self.tuning.ship_radius)
        if s[0] < beam.THRESHOLD:
            return False
        x, z = self.ship.pos[0]
        self._burst(x, z, self.ship.vel[0] * 0.1, 8, 16.0, SPARK, 0.15, 0.4)
        self._damage(beam.SHIP_DAMAGE, beam.direction(self.beam))
        return True

    def _collide(self) -> None:
        si, ei = self.shots.live(), self.enemies.live()
        if si.size and ei.size:
            i, j = collide.pairs(self.shots.pos[si], self.shots.radius[si], self.enemies.pos[ei],
                                 self.enemies.radius[ei])
            if i.size:
                i, j = collide.nearest_per_a(i, j, self.shots.pos[si], self.enemies.pos[ei])
                shots, hit = si[i], ei[j]                 # each shot strikes one enemy
                damage = enemies.hit(self.enemies, hit, self.shots.vel[shots], self.boons.knockback, rs=self.rs)
                self.shots.kill(shots)
                np.subtract.at(self.enemies.hp, hit, damage)      # 1 a hit, less through the Giant's armour
                self.enemies.flash[hit] = 0.08
                for s in shots:
                    x, z = self.shots.pos[s]
                    self._burst(x, z, self.shots.vel[s] * 0.1, 6, 18.0, SPARK, 0.15, 0.35)
                    self.events.append(Event("hit", x, z))
                for k in np.unique(hit[self.enemies.hp[hit] <= 0.0]):
                    self._kill_enemy(int(k))
        if self.rocks.alive.any():
            self._collide_rocks()
        sweeping = self.beam.phase == beam.SWEEP
        if sweeping:
            self._collide_beam()
        if self.lance_left > 0.0 or len(self.lance_points):
            self._collide_lance()
        if not self.player_alive or self.invulnerable > 0.0:
            return
        me, my_r = self.ship.pos[:1], np.array([self.tuning.ship_radius])
        ei = self.enemies.live()
        if ei.size:
            i, j = collide.pairs(me, my_r, self.enemies.pos[ei], self.enemies.radius[ei])
            if i.size:
                i, j = collide.nearest_per_a(i, j, me, self.enemies.pos[ei])
                k = int(ei[j[0]])
                stats = enemies.STATS[int(self.enemies.kind[k])]
                away = self._unit(self.ship.pos[0] - self.enemies.pos[k])
                if stats.survives_contact:
                    self.enemies.vel[k] -= away * 10.0
                else:
                    self._kill_enemy(k, scored=False)
                self._damage(stats.contact_damage, away)
                return
        if self.rocks.alive.any() and self._ship_against_rocks(me, my_r):
            return
        if sweeping and self._ship_against_beam():
            return
        bi = self.bullets.live()
        if bi.size:
            i, j = collide.pairs(me, my_r, self.bullets.pos[bi], self.bullets.radius[bi])
            if i.size:
                i, j = collide.nearest_per_a(i, j, me, self.bullets.pos[bi])
                b = int(bi[j[0]])
                self.bullets.kill(b)
                self._damage(enemies.BULLETS[int(self.bullets.kind[b])].damage, self._unit(self.bullets.vel[b]))

    def _collide_rocks(self) -> None:
        """The debris belt: the player's shots chip and break rocks; slugs stop on them; an enemy
        that runs into one loses ROCK_DAMAGE hit points (a kill that scores nothing), a boss none,
        and breaks it.
        The ship's own crash is _ship_against_rocks, which _collide calls with the other hazards
        that spare a ship just hit."""
        rocks = self.rocks
        si, ri = self.shots.live(), rocks.live()
        if si.size and ri.size:
            i, j = collide.pairs(self.shots.pos[si], self.shots.radius[si], rocks.pos[ri], rocks.radius[ri])
            if i.size:
                i, j = collide.nearest_per_a(i, j, self.shots.pos[si], rocks.pos[ri])
                shots = si[i]
                self.shots.kill(shots)
                for s in shots:
                    x, z = self.shots.pos[s]
                    self._burst(x, z, self.shots.vel[s] * 0.15, 9, 24.0, SPARK, 0.12, 0.32)
                    self.events.append(Event("hit", x, z))
                self._broken(debris.strike(rocks, ri[j], self.rng))
        bi, ri = self.bullets.live(), debris.solid(rocks)
        if bi.size and ri.size:
            i, _ = collide.pairs(self.bullets.pos[bi], self.bullets.radius[bi], rocks.pos[ri], rocks.radius[ri])
            if i.size:
                self.bullets.kill(bi[np.unique(i)])
        ei, ri = self.enemies.live(), debris.solid(rocks)
        if ei.size and ri.size:
            i, j = collide.pairs(self.enemies.pos[ei], self.enemies.radius[ei], rocks.pos[ri], rocks.radius[ri])
            if i.size:
                i, j = collide.nearest_per_a(i, j, self.enemies.pos[ei], rocks.pos[ri])   # one rock each
                hit = ei[i]
                hurt = float(debris.ROCK_DAMAGE) * ~np.isin(self.enemies.kind[hit], BOSS_KINDS)   # not a boss
                np.subtract.at(self.enemies.hp, hit, hurt)
                self.enemies.flash[hit] = 0.08
                self._broken(debris.strike(rocks, np.unique(ri[j]), self.rng, math.inf))
                for k in np.unique(hit[self.enemies.hp[hit] <= 0.0]):
                    self._kill_enemy(int(k), scored=False)

    def _ship_against_rocks(self, me: np.ndarray, my_r: np.ndarray) -> bool:
        """The ship (circle me, my_r) against the rocks. A rock it runs into breaks outright. A big
        one costs ROCK_DAMAGE hull; a small one only knocks the ship aside. True if it hit one
        (then nothing else hits it this step)."""
        ri = debris.solid(self.rocks)
        if ri.size == 0:
            return False
        i, j = collide.pairs(me, my_r, self.rocks.pos[ri], self.rocks.radius[ri])
        if i.size == 0:
            return False
        i, j = collide.nearest_per_a(i, j, me, self.rocks.pos[ri])
        k = int(ri[j[0]])
        kind = int(self.rocks.kind[k])
        away = self._unit(self.ship.pos[0] - self.rocks.pos[k])
        self._broken(debris.strike(self.rocks, [k], self.rng, math.inf))
        if kind != ROCK_BIG:
            self.ship.vel[0] += away * debris.SMALL_KNOCK
            return True
        self._damage(debris.ROCK_DAMAGE, away)
        return True

    def _broken(self, broken: list[debris.Broken]) -> None:
        """Sparks, a bright fleck, and an event for each rock that broke."""
        for b in broken:
            big = b.kind == ROCK_BIG
            self._burst(b.x, b.z, (b.vx, b.vz), 22 if big else 9, 28.0 if big else 16.0, SPARK, 0.22, 0.7)
            self._burst(b.x, b.z, (b.vx, b.vz), 2 if big else 1, 0.0, FLASH, 0.12, 0.18)
            self.events.append(Event("rock_break", b.x, b.z, b.kind))

    def _age(self) -> None:
        for pool in self.pools:
            idx = pool.live()
            if idx.size == 0:
                continue
            pool.age[idx] += DT
            pool.flash[idx] = np.maximum(pool.flash[idx] - DT, 0.0)
            pool.kill(idx[pool.age[idx] >= pool.life[idx]])
        far = 2.0 * self.tuning.arena_radius            # anything this far out is never coming back into view
        for pool in (self.shots, self.bullets, self.particles, self.rocks):
            idx = pool.live()
            if idx.size:
                pool.kill(idx[gravity.radius(pool.pos[idx]) > far])

    def _grow_hole(self) -> None:
        """Ease the hole toward this wave's size: it grows during the intermission after a wave."""
        target = self.tuning.rs * waves.hole_growth(self.director.wave, self.tuning.hole_growth_scale)
        step = self.tuning.hole_growth_rate * DT
        if abs(target - self.rs) <= step:
            self.rs = target
        else:
            self.rs += math.copysign(step, target - self.rs)

    # ------------------------------------------------------------ happenings
    @staticmethod
    def _unit(v) -> np.ndarray:
        n = math.hypot(v[0], v[1])
        return np.asarray(v, dtype=float) / n if n > 1e-9 else np.array([0.0, -1.0])

    def _points(self, base: float) -> int:
        """A score after the difficulty's factor (Pilot's is 1, so it changes nothing)."""
        return int(round(base * self.tuning.score_scale))

    def _award(self, points: int) -> None:
        self.score += int(points)
        while self.score >= self.next_extra_life:
            self.lives += 1
            self.next_extra_life += self.tuning.extra_life_every
            x, z = self.ship.pos[0]
            self.events.append(Event("extra_life", x, z, self.lives))

    def _burst(self, x, z, vel, n, speed, kind, life_lo, life_hi) -> None:
        a = self.fx_rng.uniform(0.0, 2.0 * math.pi, n)
        s = speed * np.sqrt(self.fx_rng.uniform(0.05, 1.0, n))
        v = np.asarray(vel, dtype=float) + np.stack([np.cos(a), np.sin(a)], axis=1) * s[:, None]
        self.particles.spawn(n, pos=(x, z), vel=v, angle=a, life=self.fx_rng.uniform(life_lo, life_hi, n), kind=kind)

    def _kill_enemy(self, k: int, scored: bool = True) -> None:
        kind = int(self.enemies.kind[k])
        x, z = self.enemies.pos[k]
        size = self.enemies.radius[k]
        self._burst(x, z, self.enemies.vel[k], int(30 * size + 10), 18.0 + 4.0 * size, SPARK, 0.3, 0.9)
        self._burst(x, z, self.enemies.vel[k], 1, 0.0, FLASH, 0.18, 0.18)
        self.enemies.kill(k)
        if kind in BOSS_KINDS:                   # a boss beaten by being shot through (the Giant's core)
            self.events.append(Event("boss", x, z, BOSS_FALLS))
        points = 0
        if scored:
            self.kills += 1
            points = self._points(enemies.STATS[kind].score * self.multiplier)
            self._award(points)
            self.chain += 1
        self.events.append(Event("kill", x, z, kind, points))

    def _enemies_swallowed(self, idx: np.ndarray, event: str = "swallow") -> None:
        """These enemies fell into a hole, or (event "torn") were torn apart by the tides, which counts
        the same in every way but the event's kind: the score times swallow_bonus, the chain,
        World.swallowed, the weapon's refill, the hole's growth and the disk's flare."""
        t = self.tuning
        for k in idx:
            kind = int(self.enemies.kind[k])
            x, z = self.enemies.pos[k]
            points = self._points(int(enemies.STATS[kind].score * t.swallow_bonus) * self.multiplier)
            if kind == SHADE:                    # beaten by the hole (the Orbiter's fall comes from bosses.steer)
                self.events.append(Event("boss", x, z, BOSS_FALLS))
            self.events.append(Event(event, x, z, kind, points))
            self._flare(event, float(x), float(z), kind)
            self._award(points)
            self.chain += 1
        self.enemies.kill(idx)
        self.swallowed += idx.size
        self._refill(weapons.SWALLOW_REFILL * idx.size)      # luring them in pays twice: the weapon charges sooner
        self.rs += t.feed_growth * idx.size

    def _flare(self, event: str, x: float, z: float, value: float = 0.0) -> None:
        """Light the disk's flare for what a hole just took at (x, z) (flares.of), if the main hole
        took it: the companion has no disk. A swallow goes to the nearer hole (companion.took), a tear
        to the hole whose own tide is the larger there (tear.by_companion)."""
        if event == "torn":
            if tear.by_companion(self.second, x, z, self.rs, self.gm):
                return
        elif companion.took(self.second, x, z):
            return
        strength, fade = flares.of(event, value)
        self.flares.append((self.time, strength, fade))

    def _heat(self) -> None:
        """Drop the flares that have faded. Then the heat, while its rule is on (flares.heat_on) and
        the flares' light is at least flares.HEAT_FLOOR: every enemy of the waves' kinds within
        flares.HEAT_REACH r_s of the main hole loses HEAT_RATE hit points a second for each unit of
        that light. The ship and the bosses take none. A kill scores as a shot's does; there are no
        hit events."""
        now = self.time
        self.flares = [f for f in self.flares if now - f[0] < flares.lasts(f[2])]
        if not self.flares or not flares.heat_on(self.tuning):
            return
        light = flares.light(self.flares, now)
        if light < flares.HEAT_FLOOR:
            return
        hit = flares.heated(self.enemies, self.rs)
        if hit.size == 0:
            return
        self.enemies.hp[hit] -= flares.HEAT_RATE * light * DT
        self.enemies.flash[hit] = flares.HEAT_FLASH
        for k in hit[self.enemies.hp[hit] <= 0.0]:
            self._kill_enemy(int(k))

    def _damage(self, amount: int, push_dir: np.ndarray) -> None:
        t = self.tuning
        self.ship.vel[0] += push_dir * 25.0
        self.invulnerable = t.invulnerable_time
        self.chain = 0
        if not t.invincible:
            self.hull -= amount
        x, z = self.ship.pos[0]
        self.events.append(Event("player_hit", x, z, self.hull))
        if self.hull <= 0:
            self._burst(x, z, self.ship.vel[0], 120, 30.0, SPARK, 0.5, 1.4)
            self._burst(x, z, self.ship.vel[0], 3, 0.0, FLASH, 0.3, 0.4)
            self._player_dies("player_died")

    def _ship_swallowed(self, idx: np.ndarray) -> None:
        x, z = self.ship.pos[0]
        self._flare("player_swallowed", float(x), float(z))
        self._player_dies("player_swallowed")

    def _player_dies(self, kind: str) -> None:
        x, z = self.ship.pos[0]
        self.ship.kill(0)
        self.deaths += 1
        self.lives -= 1
        self.chain = 0
        self.events.append(Event(kind, x, z))
        if self.lives > 0:
            self.respawn_timer = self.tuning.respawn_time
        else:
            self.game_over = True
            self.events.append(Event("game_over", x, z))

    def _respawn(self) -> None:
        t = self.tuning
        pos = np.array([0.0, t.respawn_radius])       # due south of the hole
        if companion.active(self.companion):          # or, in the companion's sector, across the hole from it
            a = self.companion.angle + math.pi
            pos = np.array([math.cos(a), math.sin(a)]) * t.respawn_radius
        speed = float(gravity.circular_speed(t.respawn_radius, self.rs, self.gm)) if self.gm > 0 else 0.0
        vel = gravity.prograde(pos[None, :])[0] * speed
        self.ship.spawn(1, pos=pos, vel=vel, angle=math.atan2(self.aim[1], self.aim[0]), radius=t.ship_radius)
        self.hull = self.max_hull
        self.invulnerable = 2.0 * t.invulnerable_time
        self.events.append(Event("respawn", pos[0], pos[1]))
