"""Checks the Shade, sector 3's boss (09-12-2026). Plan, Contract, Shown and Fight test what its
fight must keep (docs/briefs/shade.md, "The contract"). Rules tests the fight's own rules (how it
hides in the hole's shadow, is knocked out into the light and tires), Hole that the hole never
takes it while it is shielded, and Pilot the autopilot's Shade pilot.

Run from the project folder:
    .venv\\Scripts\\python.exe -m unittest tests.test_shade -v
"""
import dataclasses
import math
import pathlib
import sys
import unittest

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from infall import screens  # noqa: E402
from infall.sim import beam, bosses, enemies, sectors  # noqa: E402
from infall.sim.actions import Actions  # noqa: E402
from infall.sim.autopilot import autopilot  # noqa: E402
from infall.sim.kinds import (BOSS_ARRIVES, BOSS_FALLS, BOSS_KINDS, GIANT, ORBITER, SHADE,  # noqa: E402
                              SHIELD_DOWN, SHIELD_UP)
from infall.sim.tuning import DT, Tuning  # noqa: E402
from infall.sim.world import Event, World  # noqa: E402

RS = 2.2        # the hole's size on Pilot through most of sector 3


def sandbox(seed: int = 1) -> World:
    w = World(seed=seed, tuning=Tuning(waves=False, invincible=True))
    w.set_rs(RS)
    return w


def shade(w: World, x: float = 40.0, z: float = 0.0) -> int:
    k = w.spawn_enemy(SHADE, x, z)
    assert k is not None
    return k


def shoot(test: unittest.TestCase, w: World, k: int) -> float:
    """One shot into enemy k from just beside it, stepped once. Returns the hit points it took off."""
    w.enemies.vel[k] = 0.0
    x, z = (float(v) for v in w.enemies.pos[k])
    hp = float(w.enemies.hp[k])
    w.shots.spawn(1, pos=(x, z - 2.3), vel=(0.0, 80.0), radius=w.tuning.shot_radius, life=1.0)
    w.step(Actions())
    test.assertIn("hit", [e.kind for e in w.events])        # it struck: none taken off is the shield's doing
    return hp - float(w.enemies.hp[k])


def shields(events) -> list[int]:
    return [int(e.value) for e in events if e.kind == "shield"]


class Plan(unittest.TestCase):
    def test_sector_3_and_its_returns_close_on_the_shade(self):
        self.assertIn(SHADE, BOSS_KINDS)
        self.assertIs(sectors.PULSAR.boss, SHADE)
        self.assertEqual(sectors.boss_of(15), SHADE)
        self.assertEqual(sectors.boss_of(35), SHADE)              # sector 7, the pulsar again in endless
        for wave in (11, 14, 16):
            self.assertNotEqual(sectors.boss_of(wave), SHADE, f"wave {wave}")


class Contract(unittest.TestCase):
    def test_it_arrives_as_a_boss_shielded(self):
        w = sandbox()
        k = shade(w)
        self.assertEqual([(e.kind, e.value) for e in w.events[-2:]], [("spawn", SHADE), ("boss", BOSS_ARRIVES)])
        self.assertFalse(bosses.shade_bared(w.enemies, [k])[0])
        self.assertEqual(float(bosses.shade_shield(w.enemies, [k])[0]), 1.0)

    def test_the_shield_takes_every_hit_until_it_is_burned_off(self):
        w = sandbox()
        k = shade(w)
        for _ in range(3):
            self.assertEqual(shoot(self, w, k), 0.0)
        told = []
        self.assertEqual(bosses.burn(w.enemies, np.array([k]), told).tolist(), [0.0])
        self.assertEqual([(name, value) for name, _, _, value in told], [("shield", SHIELD_DOWN)])
        self.assertTrue(bosses.shade_bared(w.enemies, [k])[0])
        self.assertEqual(float(bosses.shade_shield(w.enemies, [k])[0]), 0.0)
        self.assertEqual(shoot(self, w, k), 1.0)                  # bared, each hit takes a point

    def test_one_shield_down_per_bare_and_one_shield_up_when_it_is_back(self):
        w = sandbox()
        k = shade(w)
        told = []
        bosses.burn(w.enemies, np.array([k]), told)
        bosses.burn(w.enemies, np.array([k]), told)               # burned again while bared: no second event
        self.assertEqual(len(told), 1)
        seen = []
        for _ in range(int(60.0 / DT)):
            w.step(Actions())
            seen += shields(w.events)
            if seen:
                break
            self.assertTrue(bosses.shade_bared(w.enemies, [k])[0])
        self.assertEqual(seen, [SHIELD_UP])
        self.assertFalse(bosses.shade_bared(w.enemies, [k])[0])
        self.assertGreater(float(bosses.shade_shield(w.enemies, [k])[0]), 0.0)
        self.assertEqual(shoot(self, w, k), 0.0)

    def test_the_bare_window_counts_down_to_the_shield(self):
        w = sandbox()
        k = shade(w)
        self.assertEqual(float(bosses.shade_bare_left(w.enemies, [k])[0]), 0.0)
        bosses.burn(w.enemies, np.array([k]), [])
        left = [float(bosses.shade_bare_left(w.enemies, [k])[0])]
        self.assertGreater(left[0], 0.0)
        while bosses.shade_bared(w.enemies, [k])[0]:
            w.step(Actions())
            left.append(float(bosses.shade_bare_left(w.enemies, [k])[0]))
            self.assertLess(len(left), int(60.0 / DT))
        self.assertTrue(all(b < a for a, b in zip(left, left[1:])))       # down every step...
        self.assertEqual(left[-1], 0.0)                                    # ...to none as the shield is back
        self.assertAlmostEqual(left[0], (len(left) - 1) * DT, delta=2 * DT)   # and it was the time left

    def test_a_sweep_that_catches_it_burns_its_shield_off_and_nothing_else(self):
        w = sandbox()
        k = shade(w)
        hp = float(w.enemies.hp[k])
        beam.start(w.beam, w.rng)
        seen = []
        for _ in range(int(30.0 / DT)):
            b = w.beam
            if b.phase == beam.SWEEP and abs(b.offset) < 20.0:
                # in the band's middle, well before the hole, where its light comes straight
                w.enemies.pos[k] = beam.direction(b) * -20.0 + beam.across(b) * b.offset
                w.enemies.vel[k] = 0.0
            w.step(Actions())
            seen += [(e.kind, int(e.value)) for e in w.events if e.kind in ("beam_hit", "shield")]
            if ("shield", SHIELD_DOWN) in seen:
                break
        self.assertEqual(seen, [("beam_hit", SHADE), ("shield", SHIELD_DOWN)])
        self.assertTrue(bosses.shade_bared(w.enemies, [k])[0])
        self.assertTrue(w.enemies.alive[k])
        self.assertEqual(float(w.enemies.hp[k]), hp)

    def test_the_other_bosses_burn_as_any_enemy(self):
        w = sandbox()
        ks = [w.spawn_enemy(ORBITER, 40.0, 0.0), w.spawn_enemy(GIANT, -40.0, 0.0)]
        told = []
        self.assertEqual(bosses.burn(w.enemies, np.array(ks), told).tolist(), [beam.ENEMY_DAMAGE] * 2)
        self.assertEqual(told, [])

    def test_a_shot_through_shade_pays_its_score_after_the_beaten_banner_event(self):
        w = sandbox()
        k = shade(w)
        bosses.burn(w.enemies, np.array([k]), [])
        w.enemies.hp[k] = 1.0
        shoot(self, w, k)
        kinds = [(e.kind, int(e.value)) for e in w.events if e.kind in ("boss", "kill")]
        self.assertEqual(kinds, [("boss", BOSS_FALLS), ("kill", SHADE)])
        self.assertFalse(w.enemies.alive[k])
        self.assertEqual([e.points for e in w.events if e.kind == "kill"], [enemies.STATS[SHADE].score])

    def test_the_hole_taking_it_beats_it(self):
        w = sandbox()
        k = shade(w)
        w.enemies.pos[k] = (0.8 * w.swallow_radius, 0.0)
        w.enemies.vel[k] = 0.0
        w.step(Actions())
        kinds = [(e.kind, int(e.value)) for e in w.events if e.kind in ("boss", "swallow")]
        self.assertEqual(kinds, [("boss", BOSS_FALLS), ("swallow", SHADE)])
        self.assertFalse(w.enemies.alive[k])

    def test_its_shield_gives_out_in_the_end_with_no_beam(self):
        w = sandbox()
        k = shade(w)
        seen = []
        for _ in range(int(60.0 / DT)):
            w.step(Actions())
            seen += shields(w.events)
            if seen:
                break
        self.assertEqual(seen, [SHIELD_DOWN])
        self.assertTrue(bosses.shade_bared(w.enemies, [k])[0])

    def test_it_knows_the_beam_only_while_the_beam_is_on(self):
        w = sandbox()
        self.assertIsNone(w.context().beam)
        beam.start(w.beam, w.rng)
        self.assertIs(w.context().beam, w.beam)
        beam.stop(w.beam)
        self.assertIsNone(w.context().beam)

    def test_runs_repeat(self):
        def run():
            w = sandbox(seed=4)
            shade(w)
            beam.start(w.beam, w.rng)
            for _ in range(int(25.0 / DT)):
                w.step(autopilot(w))
            return w.digest()

        self.assertEqual(run(), run())

    def test_nothing_outside_bosses_reads_its_pool_fields(self):
        """It is read through shade_bared, shade_shield, shade_bare_left and shade_hiding (the
        brief's contract), never through its state bits."""
        root = pathlib.Path(__file__).resolve().parents[1] / "infall"
        for path in root.rglob("*.py"):
            if path.name == "bosses.py" and path.parent.name == "sim":
                continue
            text = path.read_text(encoding="utf-8")
            for name in ("SHADE_BARED", "SHADE_SAW_SWEEP", "SHADE_HIDING"):
                self.assertNotIn(name, text, f"{path.relative_to(root.parent)} reads {name}")


class Shown(unittest.TestCase):
    def test_its_beaten_banner_says_how(self):
        w = World(seed=1, tuning=Tuning(start_sector=3))
        m = screens.Messages()
        m.feed([Event("spawn", 60.0, 0.0, float(SHADE)), Event("boss", 60.0, 0.0, float(BOSS_ARRIVES))], w, 1.0)
        m.feed([Event("boss", 3.0, 4.0, float(BOSS_FALLS))], w, 2.0)
        does, why = screens.BEATEN[SHADE]
        self.assertIn((f"THE SHADE {does}", why), [(b.text, b.sub) for b in m.banners])

    def test_its_wave_is_named_for_it(self):
        w = World(seed=1, tuning=Tuning(start_sector=3))
        m = screens.Messages()
        m.feed([Event("wave_start", 0.0, 0.0, 15.0)], w, 1.0)
        self.assertEqual((m.banners[-1].text, m.banners[-1].sub), ("WAVE 15", "BOSS: THE SHADE"))


def park(w: World) -> None:
    """The ship out of the fight: far past the wall, where the Shade does not fire at it."""
    w.ship.pos[0] = (0.0, 300.0)
    w.ship.vel[0] = 0.0


def to_light(b: beam.Beam) -> float:
    """Seconds until the band's middle is on the axis through the hole (below 0 once it is past)."""
    share = abs(b.start) / abs(b.end - b.start)
    if b.phase == beam.WARN:
        return b.timer + beam.SWEEP_TIME * share
    return b.timer - beam.SWEEP_TIME * (1.0 - share)


def in_lane(w: World, k: int) -> bool:
    """Whether Shade k is in the hole's shadow as the beam is turned now: behind the hole, and nearer
    the axis than the room beam.safe_lane gives a body of its size there."""
    p = w.enemies.pos[k]
    radius = enemies.STATS[SHADE].radius
    along, half = beam.safe_lane(w.rs, radius, w.rs, w.tuning.arena_radius)
    u, v = float(p @ beam.direction(w.beam)), float(p @ beam.across(w.beam))
    return bool(along.size and along[0] <= u <= along[-1] and abs(v) < float(np.interp(u, along, half)))


def from_the_side(w: World, k: int, scale: float = 1.0) -> None:
    """One of the player's shots about to strike Shade k across the lane, from the side the sweep
    stops on, so it pushes the Shade toward the coming light."""
    b = w.beam
    side = beam.across(b) * (1.0 if b.end >= b.start else -1.0)
    w.shots.spawn(1, pos=w.enemies.pos[k] + side * 3.0, vel=-side * w.tuning.shot_speed,
                  radius=w.tuning.shot_radius, life=1.0)


class Rules(unittest.TestCase):
    """The fight's own rules (bosses.py's SHADE section): how it flies, hides, is knocked out and tires."""

    def hidden_world(self, rs: float = RS, seed: int = 1) -> tuple[World, int]:
        """A Shade with the beam on, the ship parked, stepped until it holds the lane with a sweep's
        light still most of a second off."""
        w = sandbox(seed)
        w.set_rs(rs)
        k = shade(w)
        beam.start(w.beam, w.rng)
        for _ in range(int(40.0 / DT)):
            park(w)
            w.step(Actions())
            if w.beam.phase in (beam.WARN, beam.SWEEP) and to_light(w.beam) > 1.2 and in_lane(w, k) \
                    and float(np.hypot(*w.enemies.vel[k])) < 1.5:
                return w, k
        self.fail("it never came to rest in the lane ahead of a sweep")

    def test_in_the_open_it_holds_its_ring(self):
        w = sandbox()
        k = shade(w)
        for _ in range(int(40.0 / DT)):
            w.step(Actions())
        self.assertAlmostEqual(math.hypot(*w.enemies.pos[k]), bosses.SHADE_RING, delta=2.0)
        self.assertFalse(bosses.shade_hiding(w.enemies, [k])[0])      # no beam, nothing to hide from
        (x, z), (vx, vz) = w.enemies.pos[k], w.enemies.vel[k]
        self.assertGreater(x * vz - z * vx, 0.0)                      # prograde, as the hole's orbits turn

    def test_bared_for_bare_time_and_tired_out_with_no_beam_every_so_often(self):
        w = sandbox()
        k = shade(w)
        downs, ups = [], []
        for _ in range(int(40.0 / DT)):
            w.step(Actions())
            for e in w.events:
                if e.kind == "shield":
                    (downs if int(e.value) == SHIELD_DOWN else ups).append(w.time)
        alone = bosses.SHADE_TIRES * bosses.SHADE_TIRES_ALONE
        self.assertAlmostEqual(downs[0], alone, delta=0.05)
        self.assertAlmostEqual(ups[0] - downs[0], bosses.BARE_TIME, delta=0.05)
        self.assertAlmostEqual(downs[1] - ups[0], alone, delta=0.05)

    def test_its_shield_wears_as_it_tires(self):
        w = sandbox()
        k = shade(w)
        worn = []
        for _ in range(int((bosses.SHADE_TIRES * bosses.SHADE_TIRES_ALONE - 0.5) / DT)):
            w.step(Actions())
            worn.append(float(bosses.shade_shield(w.enemies, [k])[0]))
        self.assertTrue(all(b <= a for a, b in zip(worn, worn[1:])))
        self.assertLess(worn[-1], 0.2)
        self.assertGreater(worn[-1], 0.0)

    def test_it_hides_from_every_sweep_at_each_levels_hole(self):
        """Unshot, it is in the shadow when the light passes and is never burned: every catch in
        play is the player's doing. The holes are sector 3's on Cadet (1.6, 1.84) and above."""
        for rs in (1.6, 1.84, 2.2, 2.5):
            with self.subTest(rs=rs):
                w = sandbox(seed=3)
                w.set_rs(rs)
                k = shade(w)
                beam.start(w.beam, w.rng)
                sweeps, before = 0, w.beam.phase
                while sweeps < 3:
                    park(w)
                    w.enemies.aux[k, 1] = 0.0                 # never tired: only the light could bare it
                    crossing = w.beam.phase == beam.SWEEP and abs(to_light(w.beam)) < 0.5 * DT
                    w.step(Actions())
                    now = w.beam.phase
                    hiding = bool(bosses.shade_hiding(w.enemies, [k])[0])
                    self.assertEqual(hiding, now in (beam.WARN, beam.SWEEP))
                    if crossing:
                        self.assertTrue(in_lane(w, k))
                    self.assertEqual([e.kind for e in w.events if e.kind in ("beam_hit", "shield")], [])
                    sweeps += before == beam.SWEEP and now != beam.SWEEP
                    before = now
                    self.assertLess(w.time, 60.0)

    def test_pushed_out_of_the_lane_as_the_light_passes_it_is_bared(self):
        w, k = self.hidden_world()
        hp = float(w.enemies.hp[k])
        seen, shot = [], 0.0
        while w.beam.phase in (beam.WARN, beam.SWEEP) and not seen:
            park(w)
            shot += DT
            if shot >= w.tuning.fire_interval:             # the ship's own rate of fire, every shot landing
                shot = 0.0
                from_the_side(w, k)
            w.step(Actions())
            seen += [(e.kind, int(e.value)) for e in w.events if e.kind in ("beam_hit", "shield")]
        self.assertEqual(seen, [("beam_hit", SHADE), ("shield", SHIELD_DOWN)])
        self.assertFalse(in_lane(w, k))
        self.assertTrue(bosses.shade_bared(w.enemies, [k])[0])
        self.assertFalse(bosses.shade_hiding(w.enemies, [k])[0])      # bared, it stops hiding
        self.assertEqual(float(w.enemies.hp[k]), hp)                  # the shield took every one of those hits

    def test_a_few_stray_hits_do_not_push_it_out(self):
        w, k = self.hidden_world()
        seen, shot = [], 0.0
        while w.beam.phase in (beam.WARN, beam.SWEEP):
            park(w)
            w.enemies.aux[k, 1] = 0.0
            shot += DT
            if shot >= 0.5:                                # two hits a second: its engines hold the lane
                shot = 0.0
                from_the_side(w, k)
            w.step(Actions())
            seen += [e.kind for e in w.events if e.kind in ("beam_hit", "shield")]
        self.assertEqual(seen, [])

    def test_the_fight_ends_with_the_beam_on_when_no_sweep_catches_it(self):
        w = sandbox(seed=2)
        k = shade(w)
        beam.start(w.beam, w.rng)
        sweeps, before, seen = 0, w.beam.phase, []
        while not seen:
            park(w)
            w.step(Actions())
            self.assertNotIn("beam_hit", [e.kind for e in w.events])
            seen += shields(w.events)
            sweeps += before == beam.SWEEP and w.beam.phase != beam.SWEEP
            before = w.beam.phase
            self.assertLess(w.time, 120.0)
        self.assertEqual(seen, [SHIELD_DOWN])                 # it tired: no sweep burned it
        self.assertEqual(sweeps, int(bosses.SHADE_TIRES))
        self.assertEqual(shoot(self, w, k), 1.0)

    def test_its_hit_points_stay_between_bares(self):
        w = sandbox()
        k = shade(w)
        bosses.burn(w.enemies, np.array([k]), [])
        self.assertEqual(shoot(self, w, k), 1.0)
        hp = float(w.enemies.hp[k])
        while bosses.shade_bared(w.enemies, [k])[0]:
            w.step(Actions())
        self.assertEqual(float(w.enemies.hp[k]), hp)

    def test_a_hit_pushes_its_shield_but_never_toward_the_hole(self):
        w = sandbox()
        k = shade(w, 30.0, 0.0)
        pool, sel = w.enemies, np.array([k])
        for shot, scale, bared, want in (
                ((0.0, 80.0), 1.0, False, (0.0, bosses.SHADE_PUSH)),          # across its radius: all of it
                ((0.0, 80.0), 2.0, False, (0.0, 2.0 * bosses.SHADE_PUSH)),    # the upgrades' knockback
                ((80.0, 0.0), 1.0, False, (bosses.SHADE_PUSH, 0.0)),          # away from the hole: all of it
                ((-80.0, 0.0), 1.0, False, (0.0, 0.0)),                       # at the hole: the shield takes it
                ((-80.0, 80.0), 1.0, False, (0.0, bosses.SHADE_PUSH / math.sqrt(2.0))),   # only the part across
                ((0.0, 80.0), 1.0, True, (0.0, 0.0))):                        # bared: it goes through, and moves nothing
            with self.subTest(shot=shot, scale=scale, bared=bared):
                pool.vel[k] = 0.0
                pool.state[k] = bosses.SHADE_BARED if bared else 0
                took = bosses.hit(pool, sel, np.array([shot]), scale, rs=w.rs)
                self.assertEqual(took.tolist(), [1.0 if bared else 0.0])
                np.testing.assert_allclose(pool.vel[k], want, atol=1e-12)
        pool.vel[k] = 0.0
        pool.state[k] = 0
        bosses.hit(pool, np.array([k, k]), np.array([(0.0, 80.0), (0.0, 80.0)]), 1.0, rs=w.rs)   # twin guns
        np.testing.assert_allclose(pool.vel[k], (0.0, 2.0 * bosses.SHADE_PUSH), atol=1e-12)

    def test_with_no_shadow_to_hide_in_it_stays_on_its_ring(self):
        """A hole too small to cast a lane for it (the sandbox's): it flies on, and a sweep burns it."""
        w = sandbox()
        w.set_rs(1.0)
        self.assertEqual(beam.safe_lane(1.0, enemies.STATS[SHADE].radius, 1.0, 30.0)[0].size, 0)
        k = shade(w)
        beam.start(w.beam, w.rng)
        seen = []
        for _ in range(int(60.0 / DT)):
            park(w)
            w.step(Actions())
            self.assertFalse(bosses.shade_hiding(w.enemies, [k])[0])
            self.assertTrue(np.isfinite(w.enemies.pos[k]).all() and np.isfinite(w.enemies.vel[k]).all())
            seen += [(e.kind, int(e.value)) for e in w.events if e.kind in ("beam_hit", "shield")]
        self.assertTrue(w.enemies.alive[k])
        self.assertAlmostEqual(math.hypot(*w.enemies.pos[k]), bosses.SHADE_RING, delta=3.0)
        self.assertIn(("beam_hit", SHADE), seen)
        self.assertIn(("shield", SHIELD_DOWN), seen)


class Hole(unittest.TestCase):
    """Shielded, the hole never takes it: against shots from any side, the beam's shove and a ram."""

    HOLES = (2.2, 2.5)          # Pilot's in sector 3, and the largest any level's grows to
    struck = 0                  # the shots that struck it while watch() looked on
    farthest = 0.0              # the farthest from the hole it went while watch() looked on

    def held(self, rs: float) -> tuple[World, int]:
        w, k = Rules.hidden_world(self, rs)
        return w, k

    def watch(self, w: World, k: int, seconds: float, each=None) -> float:
        """Step on with the Shade kept shielded and never tired; returns its closest approach to the
        hole (and keeps its farthest in self.farthest)."""
        nearest = math.inf
        self.farthest = 0.0
        for n in range(int(seconds / DT)):
            park(w)
            w.enemies.aux[k, 1] = 0.0
            if each is not None:
                each(n)
            w.step(Actions())
            self.struck += sum(e.kind == "hit" for e in w.events)
            self.assertTrue(w.enemies.alive[k], f"taken {n * DT:.2f} s in")
            self.assertFalse(bosses.shade_bared(w.enemies, [k])[0])
            self.assertEqual([e.kind for e in w.events if e.kind in ("swallow", "boss")], [])
            r = math.hypot(*w.enemies.pos[k])
            nearest = min(nearest, r)
            self.farthest = max(self.farthest, r)
        return nearest

    def hover_floor(self, w: World) -> float:
        """Inside this its engines could no longer hold it against the hole's pull, standing still."""
        return w.rs + math.sqrt(w.gm / enemies.STATS[SHADE].thrust)

    def test_fire_from_behind_it_in_the_lane_toward_the_hole(self):
        for rs in self.HOLES:
            with self.subTest(rs=rs):
                w, k = self.held(rs)

                def fire(n, w=w, k=k):
                    if n % 5 == 0:                         # twice the ship's rate, each hit knocking four times as hard
                        inward = -w.enemies.pos[k] / math.hypot(*w.enemies.pos[k])
                        for side in (-0.4, 0.4):           # twin guns
                            across = np.array([-inward[1], inward[0]]) * side
                            w.shots.spawn(1, pos=w.enemies.pos[k] - inward * 3.0 + across, vel=inward * 80.0,
                                          radius=w.tuning.shot_radius, life=1.0)

                w.boons = dataclasses.replace(w.boons, knockback=4.0)
                self.struck = 0
                self.assertGreater(self.watch(w, k, 12.0, fire), bosses.SHADE_RING - 1.0)
                self.assertGreater(self.struck, 500)

    def test_fire_from_every_side_in_the_open(self):
        w = sandbox(seed=5)
        w.set_rs(2.5)
        k = shade(w)
        rng = np.random.default_rng(7)
        w.boons = dataclasses.replace(w.boons, knockback=2.0)              # HEAVY SHOTS
        for _ in range(int(6.0 / DT)):
            w.step(Actions())                              # down from the wall to its ring

        def fire(n):
            if n % 5:                                      # twice the ship's rate, as TWIN GUNS fire, every shot landing
                return
            a = rng.uniform(0.0, 2.0 * math.pi)
            way = np.array([math.cos(a), math.sin(a)])
            w.shots.spawn(1, pos=w.enemies.pos[k] - way * 3.0, vel=way * 80.0, radius=w.tuning.shot_radius, life=1.0)

        self.struck = 0
        self.assertGreater(self.watch(w, k, 30.0, fire), self.hover_floor(w) + 3.0)
        self.assertGreater(self.struck, 600)
        self.assertLess(self.farthest, w.tuning.arena_radius)             # nor is it driven off the field, ever

    def test_steady_fire_from_the_holes_side_never_carries_it_off_the_field(self):
        """Twin heavy rapid shots from between it and the hole, every one landing, at the rate a ship
        fires them (a review of 09-12-2026: it drifted out past the wall). More than SHADE_ROOM past
        its ring the shield takes the outward push too, and its engines bring it back."""
        for rs in self.HOLES:
            with self.subTest(rs=rs):
                w, k = self.held(rs)

                def fire(n, w=w, k=k):
                    if n % 9 == 0:                         # RAPID FIRE's interval, 0.072 s, to the step
                        out = w.enemies.pos[k] / math.hypot(*w.enemies.pos[k])
                        for side in (-0.4, 0.4):           # twin guns
                            across = np.array([-out[1], out[0]]) * side
                            w.shots.spawn(1, pos=w.enemies.pos[k] - out * 3.0 + across, vel=out * 80.0,
                                          radius=w.tuning.shot_radius, life=1.0)

                w.boons = dataclasses.replace(w.boons, knockback=2.0)                  # HEAVY SHOTS
                self.struck = 0
                self.watch(w, k, 8.0, fire)
                self.assertGreater(self.struck, 200)                # of the 214 fired
                self.assertLess(self.farthest, bosses.SHADE_RING + bosses.SHADE_ROOM + 10.0)

    def test_the_beams_shove_and_a_ram_together_from_inside_the_lane(self):
        for rs in self.HOLES:
            with self.subTest(rs=rs):
                w, k = self.held(rs)
                inward = -w.enemies.pos[k] / math.hypot(*w.enemies.pos[k])
                w.enemies.vel[k] += inward * (beam.SHOVE + 10.0)          # World's two shoves, both at the hole
                self.assertGreater(self.watch(w, k, 6.0), self.hover_floor(w) + 3.0)

    def test_ram_after_ram_at_the_hole(self):
        for rs in self.HOLES:
            with self.subTest(rs=rs):
                w, k = self.held(rs)
                every = int(w.tuning.invulnerable_time / DT)             # as often as a ship can ram it

                def ram(n, w=w, k=k):
                    if n % every == 0:
                        w.enemies.vel[k] -= w.enemies.pos[k] / math.hypot(*w.enemies.pos[k]) * 10.0

                self.assertGreater(self.watch(w, k, 15.0, ram), self.hover_floor(w) + 3.0)

    def test_a_real_ram_from_outside_shoves_it_ten_and_it_holds(self):
        w, k = self.held(2.5)
        out = w.enemies.pos[k] / math.hypot(*w.enemies.pos[k])
        w.ship.pos[0] = w.enemies.pos[k] + out * 2.5                      # touching it, on the side away from the hole
        w.ship.vel[0] = 0.0
        w.invulnerable = 0.0
        before = w.enemies.vel[k].copy()
        w.step(Actions())
        self.assertIn("player_hit", [e.kind for e in w.events])
        self.assertLess(float((w.enemies.vel[k] - before) @ out), -8.0)   # World's shove, at the hole
        self.assertGreater(self.watch(w, k, 6.0), self.hover_floor(w) + 3.0)


class Pilot(unittest.TestCase):
    """The autopilot's Shade pilot (autopilot._fight_shade)."""

    def test_with_no_shade_alive_it_leaves_the_actions_as_they_are(self):
        """Sector 3 up to the Shade's wave, the beam sweeping: the same Actions, so the same run."""
        w = World(seed=2, tuning=Tuning(invincible=True, start_sector=3))
        for _ in range(int(45.0 / DT)):
            self.assertFalse((w.enemies.kind[w.enemies.live()] == SHADE).any())
            act = autopilot(w)
            self.assertEqual(act, autopilot(w, shade=False))
            w.step(act)
        self.assertNotEqual(w.beam.phase, beam.OFF)
        w = sandbox()                                       # and with another boss alive
        w.spawn_enemy(ORBITER, 40.0, 0.0)
        for _ in range(int(5.0 / DT)):
            act = autopilot(w)
            self.assertEqual(act, autopilot(w, shade=False))
            w.step(act)
        w, k = Rules.hidden_world(self)                     # and a beaten Shade's slot, still marked hiding:
        self.assertTrue(bosses.shade_hiding(w.enemies, [k])[0])          # the pilot reads live slots only
        w.enemies.kill(np.array([k]))
        for _ in range(int(3.0 / DT)):
            act = autopilot(w)
            self.assertEqual(act, autopilot(w, shade=False))
            w.step(act)

    def test_the_beam_blind_pilot_has_no_shade_pilot(self):
        w = sandbox()
        k = shade(w)
        beam.start(w.beam, w.rng)
        bosses.burn(w.enemies, np.array([k]), [])
        w.spawn_enemy(ORBITER, 0.0, 44.0)                   # a nearer target for the plain pilot
        self.assertEqual(autopilot(w, beam=False), autopilot(w, beam=False, shade=False))
        self.assertNotEqual(autopilot(w).aim, autopilot(w, shade=False).aim)

    def test_it_aims_at_a_bared_shade_and_leaves_a_shielded_one_in_the_open_alone(self):
        w = sandbox()
        k = shade(w)
        w.spawn_enemy(ORBITER, 0.0, 44.0)
        self.assertEqual(autopilot(w), autopilot(w, shade=False))        # shielded, in the open
        bosses.burn(w.enemies, np.array([k]), [])
        act = autopilot(w)
        to_shade = w.enemies.pos[k] - w.ship.pos[0]
        self.assertGreater(float(np.asarray(act.aim) @ to_shade), 0.9 * float(np.hypot(*act.aim) * np.hypot(*to_shade)))
        self.assertTrue(act.fire)

    def test_it_knocks_a_hiding_shade_out_into_the_light(self):
        """The pilot alone, in the sandbox, against a Shade that never tires: the light catches it."""
        w = sandbox(seed=1)
        w.set_rs(2.5)
        k = shade(w)
        beam.start(w.beam, w.rng)
        caught = 0
        for _ in range(int(60.0 / DT)):
            w.enemies.aux[k, 1] = 0.0
            w.enemies.hp[k] = enemies.STATS[SHADE].hp
            w.step(autopilot(w))
            caught += ("shield", SHIELD_DOWN) in [(e.kind, int(e.value)) for e in w.events]
        self.assertGreaterEqual(caught, 2)


class Fight(unittest.TestCase):
    def beaten_in(self, **pilot) -> float:
        """Seconds from the Shade's arrival to its end, the autopilot (with these arguments) flying
        sector 3 on seed 1, invincible."""
        w = World(seed=1, tuning=Tuning(invincible=True, start_sector=3))
        arrived = None
        for _ in range(int(400.0 / DT)):
            w.step(autopilot(w, **pilot))
            kinds = [(e.kind, int(e.value)) for e in w.events]
            if arrived is None and ("boss", BOSS_ARRIVES) in kinds:
                arrived = w.time
            if ("kill", SHADE) in kinds or ("swallow", SHADE) in kinds:
                self.assertIsNotNone(arrived)
                return w.time - arrived
        self.fail("the Shade was not beaten in 400 s")

    def test_the_autopilot_beats_it(self):
        self.assertLess(self.beaten_in(), 150.0)                       # check_shade's line for every seed

    def test_the_plain_autopilot_beats_it(self):
        """Without its Shade pilot, so the Shade is never knocked out: its tiring still ends the fight."""
        self.assertLess(self.beaten_in(shade=False), 240.0)


if __name__ == "__main__":
    unittest.main()
