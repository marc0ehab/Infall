"""Tests for the four enemy kinds, written from docs/briefs/enemies.md alone.

A second, independent reading of the brief: these tests never looked at infall/sim/enemies.py or
tests/test_enemies.py. They use only the public names the brief lists (STATS, BULLETS, Context,
FireOrder, spawn, steer, drag, hit), plus World where the brief talks about contact and shots.

Run from the project folder:
    .venv\\Scripts\\python.exe -m unittest tests.test_spec_enemies -v
"""
from __future__ import annotations

import math
import pathlib
import random
import sys
import time
import unittest

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from infall.sim import enemies, gravity  # noqa: E402
from infall.sim.actions import Actions  # noqa: E402
from infall.sim.kinds import (BRUTE, DART, DART_CRUISE, DART_DASH, DART_RECOVER, DART_WINDUP, DRONE,  # noqa: E402
                              ENEMY_KINDS, GUNNER, SLUG)
from infall.sim.pool import Pool  # noqa: E402
from infall.sim.tuning import DT, STEP_RATE, Tuning  # noqa: E402
from infall.sim.world import World  # noqa: E402

# ---- numbers the brief gives (one table, so a change to the brief is a change in one place) ----
ARENA = 60.0                 # arena_radius
ENTRY_RADIUS = 64.0          # "Enemies enter at about 64 u"
COME_BACK_MARGIN = 6.0       # farther than arena_radius + 6 from the hole: inward thrust
LIGHT = 90.0                 # c in u/s; GM = c^2 r_s / 2

DRONE_THRUST = 18.0

DART_RING = 22.0             # cruise circle around the ship
DART_CRUISE_FRACTION = 0.25  # of its thrust
DART_CRUISE_TIMER = (1.5, 3.5)
DART_ENGAGE_RANGE = 35.0
DART_WINDUP_TIME = 0.6
DART_DASH_TIME = 0.35
DART_RECOVER_TIME = 1.2
DART_DASH_SPEED = 50.0       # the speed used to predict where the ship will be
DART_HOLE_RING = 30.0        # cruise ring around the hole when the ship is gone

GUNNER_R_RANGE = (18.0, 40.0)
GUNNER_MIN_R_RS = 6.0
GUNNER_FIRST_TIMER = (2.0, 3.0)
GUNNER_NEXT_TIMER = (1.8, 2.8)
GUNNER_RANGE = 45.0
SLUG_SPEED = 30.0
GUNNER_SETTLE_TIME = 12.0
GUNNER_SETTLE_BAND = 2.0
GUNNER_HOLD_TIME = 20.0

BRUTE_CHARGE_RANGE = 14.0
BRUTE_CHARGE_FACTOR = 1.6
BRUTE_CHARGE_TIME = 1.0
BRUTE_COOLDOWN_TIME = 2.0
BRUTE_COOLDOWN_FACTOR = 0.5

TIMING_TARGET_MS = 1.0       # the brief's goal; the test fails only above the limit below
TIMING_LIMIT_MS = 3.0

# Margins I picked where the brief gives none. A state change can land one step either side of its
# nominal time, so durations get two steps of slack.
TIME_SLACK = 2.5 * DT
UNIT_TOL = 1e-6
THRUST_TOL = 1e-6
DRAG_TOL = 2e-4              # exp(-k dt) versus its first-order form differ by ~3e-5; allow both


def unit(v) -> np.ndarray:
    v = np.asarray(v, dtype=float)
    return v / math.hypot(v[0], v[1])


def cosine(a, b) -> float:
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)))


def angle_gap(a: float, b: float) -> float:
    return abs((a - b + math.pi) % (2.0 * math.pi) - math.pi)


class Fired:
    """One shot an enemy asked for, with what the world looked like when it was asked."""

    def __init__(self, t, order, enemy_pos, ship_pos, ship_vel):
        self.t, self.order = t, order
        self.enemy_pos, self.ship_pos, self.ship_vel = enemy_pos, ship_pos, ship_vel


class Bench:
    """A tiny stand-in for World: the enemy pool, a ship that is just numbers, and the same
    per-step order as World (steer, one gravity move, drag). No collisions, so a test can leave an
    enemy alone and watch only its behaviour."""

    def __init__(self, seed=0, rs=1.0, gravity_on=True, ship_pos=(0.0, 40.0), ship_vel=(0.0, 0.0),
                 ship_alive=True, capacity=128, ship_fn=None):
        self.pool = Pool(capacity)
        self.rs = rs
        self.gm = gravity.gm_of(rs, LIGHT, 1.0 if gravity_on else 0.0)
        self.rng = np.random.default_rng(seed)
        self.time = 0.0
        self.ship_pos = np.array(ship_pos, dtype=float)
        self.ship_vel = np.array(ship_vel, dtype=float)
        self.ship_alive = ship_alive
        self.ship_fn = ship_fn                      # t -> (pos, vel), for a ship that circles
        self.fires: list[Fired] = []
        self.push = np.zeros((capacity, 2))
        self.pre_pos = self.pool.pos.copy()
        self.pre_vel = self.pool.vel.copy()
        self.pre_ship_pos = self.ship_pos.copy()
        self.pre_ship_vel = self.ship_vel.copy()

    def ctx(self) -> enemies.Context:
        return enemies.Context(dt=DT, time=self.time, rs=self.rs, gm=self.gm, arena_radius=ARENA,
                               ship_pos=self.ship_pos.copy(), ship_vel=self.ship_vel.copy(),
                               ship_alive=self.ship_alive, rng=self.rng)

    def add(self, kind, x, z, vx=0.0, vz=0.0) -> int:
        k = enemies.spawn(self.pool, kind, (float(x), float(z)), self.ctx())
        assert k is not None, "the pool was full"
        k = int(k)
        self.pool.pos[k] = (x, z)
        self.pool.prev_pos[k] = (x, z)
        self.pool.vel[k] = (vx, vz)
        return k

    def steer(self):
        return enemies.steer(self.pool, self.ctx())

    def step(self) -> None:
        if self.ship_fn is not None:
            self.ship_pos, self.ship_vel = (np.array(a, dtype=float) for a in self.ship_fn(self.time))
        ctx = self.ctx()
        pool = self.pool
        self.pre_pos, self.pre_vel = pool.pos.copy(), pool.vel.copy()
        self.pre_ship_pos, self.pre_ship_vel = self.ship_pos.copy(), self.ship_vel.copy()
        push, fire = enemies.steer(pool, ctx)
        self.push = push
        for f in fire:
            self.fires.append(Fired(self.time, f, self.pre_pos.copy(), self.pre_ship_pos, self.pre_ship_vel))
        idx = pool.live()
        if idx.size:
            pos, vel, swallowed = gravity.move(pool.pos[idx], pool.vel[idx], push[idx], DT, self.rs, self.gm,
                                               6.0 * self.rs, 8, 1.5 * self.rs)
            pool.pos[idx], pool.vel[idx] = pos, vel
            pool.age[idx] += DT
            pool.kill(idx[swallowed])
        enemies.drag(pool, ctx)
        if self.ship_fn is None:
            self.ship_pos = self.ship_pos + self.ship_vel * DT
        self.time += DT

    def run(self, seconds: float) -> None:
        for _ in range(int(round(seconds * STEP_RATE))):
            self.step()


def mixed_bench(n=128, seed=0, ring=(10.0, 62.0), **kw) -> Bench:
    """n enemies, the four kinds in turn, scattered around the hole."""
    b = Bench(seed=seed, capacity=max(n, 1), **kw)
    place = np.random.default_rng(1000 + seed)
    for i in range(n):
        r, a = place.uniform(*ring), place.uniform(0.0, 2.0 * math.pi)
        k = b.add(ENEMY_KINDS[i % 4], r * math.cos(a), r * math.sin(a), *place.normal(0.0, 4.0, 2))
        if b.pool.kind[k] == DART:
            b.pool.state[k] = int(place.integers(0, 4))
            b.pool.timer[k] = place.uniform(0.1, 1.0)
            ang = place.uniform(0.0, 2.0 * math.pi)
            b.pool.aux[k] = (math.cos(ang), math.sin(ang))
    return b


# ---------------------------------------------------------------------------------------------
class Stats(unittest.TestCase):
    def test_the_numbers_in_the_brief(self):
        expect = {   # kind: (radius, hp, score, contact_damage, survives_contact, knockback, thrust, drag)
            DART: (0.9, 1, 150, 1, False, 2.0, 150.0, 0.9),
            GUNNER: (1.3, 4, 250, 1, False, 1.5, 24.0, 0.5),
            BRUTE: (2.2, 16, 600, 2, True, 1.6, 9.0, 0.3),
        }
        for kind, (rad, hp, score, dmg, survives, knock, thrust, drag) in expect.items():
            s = enemies.STATS[kind]
            with self.subTest(kind=kind):
                self.assertAlmostEqual(s.radius, rad)
                self.assertAlmostEqual(s.hp, hp)
                self.assertAlmostEqual(s.score, score)
                self.assertEqual(s.contact_damage, dmg)
                self.assertEqual(bool(s.survives_contact), survives)
                self.assertAlmostEqual(s.knockback, knock)
                self.assertAlmostEqual(s.thrust, thrust)
                self.assertAlmostEqual(s.drag, drag)
        drone = enemies.STATS[DRONE]
        self.assertAlmostEqual(drone.thrust, DRONE_THRUST)
        self.assertAlmostEqual(drone.drag, 0.6)

    def test_every_kind_has_stats_and_the_slug_has_bullet_stats(self):
        for kind in ENEMY_KINDS:
            self.assertIn(kind, enemies.STATS)
        b = enemies.BULLETS[SLUG]
        self.assertGreater(b.radius, 0.0)
        self.assertGreater(b.life, 0.0)
        self.assertGreater(b.damage, 0)


class Spawning(unittest.TestCase):
    def test_spawn_sets_kind_radius_and_hp_from_stats(self):
        for kind in ENEMY_KINDS:
            with self.subTest(kind=kind):
                b = Bench()
                k = enemies.spawn(b.pool, kind, (ENTRY_RADIUS, 0.0), b.ctx())
                self.assertIsNotNone(k)
                k = int(k)
                s = enemies.STATS[kind]
                self.assertTrue(b.pool.alive[k])
                self.assertEqual(int(b.pool.kind[k]), kind)
                self.assertAlmostEqual(float(b.pool.radius[k]), s.radius)
                self.assertAlmostEqual(float(b.pool.hp[k]), s.hp)
                self.assertEqual(b.pool.count(), 1)
                np.testing.assert_allclose(b.pool.pos[k], (ENTRY_RADIUS, 0.0), atol=1e-9)

    def test_spawn_returns_none_when_the_pool_is_full(self):
        b = Bench(capacity=4)
        for _ in range(4):
            self.assertIsNotNone(enemies.spawn(b.pool, DRONE, (ENTRY_RADIUS, 0.0), b.ctx()))
        self.assertIsNone(enemies.spawn(b.pool, DRONE, (ENTRY_RADIUS, 0.0), b.ctx()))
        self.assertEqual(b.pool.count(), 4)

    def test_enemies_enter_moving_inward(self):
        for kind in ENEMY_KINDS:
            for angle in (0.0, 1.0, 2.5, 4.0):
                with self.subTest(kind=kind, angle=angle):
                    b = Bench()
                    pos = np.array([ENTRY_RADIUS * math.cos(angle), ENTRY_RADIUS * math.sin(angle)])
                    k = int(enemies.spawn(b.pool, kind, tuple(pos), b.ctx()))
                    self.assertLess(float(b.pool.vel[k] @ pos), 0.0)

    def test_gunner_orbit_radius_is_random_in_range_and_at_least_6_rs(self):
        for rs in (1.0, 4.0):
            lo = max(GUNNER_R_RANGE[0], GUNNER_MIN_R_RS * rs)
            b = Bench(rs=rs, seed=3, capacity=200)
            radii = []
            for _ in range(200):
                k = int(enemies.spawn(b.pool, GUNNER, (ENTRY_RADIUS, 0.0), b.ctx()))
                radii.append(float(b.pool.aux[k, 0]))
            with self.subTest(rs=rs):
                self.assertGreaterEqual(min(radii), lo - 1e-9)
                self.assertLessEqual(max(radii), GUNNER_R_RANGE[1] + 1e-9)
                span = GUNNER_R_RANGE[1] - lo
                self.assertLess(min(radii), lo + 0.3 * span)          # it really is random across the range
                self.assertGreater(max(radii), GUNNER_R_RANGE[1] - 0.3 * span)

    def test_gunner_and_dart_start_with_their_timers(self):
        b = Bench(seed=5, capacity=200)
        g, d = [], []
        for _ in range(100):
            g.append(float(b.pool.timer[int(enemies.spawn(b.pool, GUNNER, (ENTRY_RADIUS, 0.0), b.ctx()))]))
            k = int(enemies.spawn(b.pool, DART, (ENTRY_RADIUS, 0.0), b.ctx()))
            d.append(float(b.pool.timer[k]))
            self.assertEqual(int(b.pool.state[k]), DART_CRUISE)
        self.assertGreaterEqual(min(g), GUNNER_FIRST_TIMER[0] - 1e-9)
        self.assertLessEqual(max(g), GUNNER_FIRST_TIMER[1] + 1e-9)
        self.assertGreater(max(g) - min(g), 0.5)
        self.assertGreaterEqual(min(d), DART_CRUISE_TIMER[0] - 1e-9)
        self.assertLessEqual(max(d), DART_CRUISE_TIMER[1] + 1e-9)
        self.assertGreater(max(d) - min(d), 1.0)

    def test_randomness_comes_only_from_ctx_rng(self):
        def spawn_some(seed, global_seed):
            random.seed(global_seed)
            np.random.seed(global_seed)
            b = Bench(seed=seed)
            for kind in (GUNNER, DART, GUNNER, DART):
                enemies.spawn(b.pool, kind, (ENTRY_RADIUS, 0.0), b.ctx())
            return b.pool.aux.copy(), b.pool.timer.copy()
        a1, t1 = spawn_some(8, 1)
        a2, t2 = spawn_some(8, 999)           # same ctx rng seed, different global generators
        a3, t3 = spawn_some(9, 1)             # different ctx rng seed
        np.testing.assert_array_equal(a1, a2)
        np.testing.assert_array_equal(t1, t2)
        self.assertFalse(np.array_equal(t1, t3))


class SteerContract(unittest.TestCase):
    def test_shape_zeros_for_free_slots_and_finite(self):
        b = mixed_bench(n=40, seed=2, ring=(8.0, 60.0))
        b.pool.kill([3, 10, 11])
        free = ~b.pool.alive
        for _ in range(50):
            push, fire = b.steer()
            self.assertEqual(push.shape, (b.pool.capacity, 2))
            self.assertTrue(np.isfinite(push).all())
            self.assertTrue((push[free] == 0.0).all())
            b.step()

    def test_steer_leaves_pos_vel_and_hp_alone(self):
        b = mixed_bench(n=40, seed=4, ring=(8.0, 60.0))
        for _ in range(240):                           # long enough for darts to change state
            before = {n: getattr(b.pool, n).copy() for n in ("pos", "vel", "hp", "alive", "kind", "radius")}
            b.steer()
            for name, arr in before.items():
                np.testing.assert_array_equal(getattr(b.pool, name), arr, err_msg=name)
            b.step()

    def test_only_gunners_fire_and_only_slugs(self):
        no_gunners = Bench(ship_pos=(0.0, 0.0))
        for i, kind in enumerate((DRONE, DART, BRUTE) * 4):
            a = 0.5 * i
            no_gunners.add(kind, 25.0 * math.cos(a), 25.0 * math.sin(a))
        no_gunners.run(15.0)
        self.assertEqual(no_gunners.fires, [])

        with_gunners = mixed_bench(n=24, seed=6, ring=(15.0, 35.0), ship_pos=(0.0, 0.0))
        with_gunners.run(10.0)
        self.assertGreater(len(with_gunners.fires), 0)
        for f in with_gunners.fires:
            self.assertEqual(f.order.kind, SLUG)
            self.assertTrue(all(math.isfinite(v) for v in (f.order.x, f.order.z, f.order.vx, f.order.vz)))


class Drone(unittest.TestCase):
    def test_full_thrust_straight_at_the_ship(self):
        b = Bench(ship_pos=(-5.0, 30.0), gravity_on=False)
        k = b.add(DRONE, 20.0, 10.0, 3.0, -2.0)       # its own velocity must not matter
        push, _ = b.steer()
        expect = DRONE_THRUST * unit((-5.0 - 20.0, 30.0 - 10.0))
        np.testing.assert_allclose(push[k], expect, atol=THRUST_TOL)

    def test_without_a_ship_it_heads_for_minus_0_3_times_its_position(self):
        b = Bench(ship_alive=False)
        k = b.add(DRONE, 25.0, -15.0)
        push, _ = b.steer()
        expect = DRONE_THRUST * unit((-0.3 * 25.0 - 25.0, -0.3 * -15.0 + 15.0))
        np.testing.assert_allclose(push[k], expect, atol=THRUST_TOL)

    def test_drone_ignores_a_moving_ship_lead(self):
        # "Exactly the stand-in": it points at where the ship is, not where it will be.
        b = Bench(ship_pos=(0.0, 30.0), ship_vel=(40.0, 0.0), gravity_on=False)
        k = b.add(DRONE, 0.0, 0.0)
        push, _ = b.steer()
        np.testing.assert_allclose(push[k], (0.0, DRONE_THRUST), atol=THRUST_TOL)


class EveryKind(unittest.TestCase):
    def test_coming_back_inward_thrust_beyond_arena_plus_6(self):
        for kind in ENEMY_KINDS:
            with self.subTest(kind=kind):
                b = Bench(ship_alive=False)
                k = b.add(kind, ARENA + COME_BACK_MARGIN + 4.0, 0.0)
                push, _ = b.steer()
                self.assertLess(push[k, 0], -1e-3)

    def test_a_brute_inside_that_distance_coasts_and_outside_it_is_pushed_back(self):
        b = Bench(ship_alive=False)
        near = b.add(BRUTE, ARENA + COME_BACK_MARGIN - 1.0, 0.0)
        far = b.add(BRUTE, 0.0, ARENA + COME_BACK_MARGIN + 3.0)
        inside = b.add(BRUTE, -30.0, 0.0)
        push, _ = b.steer()
        self.assertLess(np.linalg.norm(push[near]), 1e-9)
        self.assertLess(np.linalg.norm(push[inside]), 1e-9)
        self.assertLess(push[far, 1], -1e-3)

    def test_gunners_do_not_fire_without_a_ship(self):
        b = Bench(ship_alive=False)
        b.add(GUNNER, 25.0, 0.0, 0.0, 12.0)
        b.run(12.0)                                   # far longer than any timer
        self.assertEqual(b.fires, [])

    def test_a_dart_without_a_ship_cruises_around_a_30_u_ring_around_the_hole(self):
        b = Bench(ship_alive=False)
        k = b.add(DART, ENTRY_RADIUS, 0.0, -10.0, 0.0)
        radii = []
        for i in range(int(25 * STEP_RATE)):
            b.step()
            self.assertTrue(b.pool.alive[k], "the dart fell in")
            if i > 10 * STEP_RATE:
                radii.append(float(np.hypot(*b.pool.pos[k])))
        # The brief says only "around a ring 30 u from the hole"; the band is my pick.
        self.assertGreater(np.median(radii), 22.0)
        self.assertLess(np.median(radii), 38.0)

    def test_gunner_and_brute_heading_point_at_the_ship(self):
        # (The brief doesn't say where a drone faces, so only the two kinds that say "toward the ship".)
        b = Bench(ship_pos=(10.0, -20.0), gravity_on=False)
        g = b.add(GUNNER, 30.0, 0.0, 0.0, 5.0)
        d = b.add(BRUTE, -30.0, 5.0, 2.0, 2.0)
        b.steer()
        for k in (g, d):
            want = math.atan2(-20.0 - b.pool.pos[k, 1], 10.0 - b.pool.pos[k, 0])
            self.assertLess(angle_gap(float(b.pool.angle[k]), want), 0.02)

    def test_gunner_heading_follows_its_velocity_without_a_ship(self):
        b = Bench(ship_alive=False)
        k = b.add(GUNNER, 25.0, 0.0, 3.0, 12.0)
        b.steer()
        self.assertLess(angle_gap(float(b.pool.angle[k]), math.atan2(12.0, 3.0)), 0.05)


# ---------------------------------------------------------------------------------------------
class Dart(unittest.TestCase):
    def test_cycle_cruise_windup_dash_recover_cruise_within_10_s(self):
        b = Bench(gravity_on=False, ship_pos=(0.0, 40.0))
        k = b.add(DART, 0.0, 20.0)                      # 20 u from the ship, no gravity
        runs = []                                       # [state, steps, start time, timer on entering]
        dash_speed, windup_aux, windup_pushes, dash_pushes, recover_pushes = [], [], [], [], []
        log = []
        for _ in range(int(10.0 * STEP_RATE)):
            b.step()
            s = int(b.pool.state[k])
            if not runs or runs[-1][0] != s:
                runs.append([s, 0, b.time - DT, float(b.pool.timer[k])])
            runs[-1][1] += 1
            speed = float(np.hypot(*b.pool.vel[k]))
            aux = b.pool.aux[k].copy()
            log.append((s, aux, float(b.pool.angle[k]), speed, b.push[k].copy(), b.pre_vel[k].copy(),
                        float(np.hypot(*b.pre_vel[k]))))
            if s == DART_DASH:
                dash_speed.append(speed)
        states = [r[0] for r in runs]
        self.assertGreaterEqual(len(states), 5, f"states seen: {states}")
        self.assertEqual(states[:5], [DART_CRUISE, DART_WINDUP, DART_DASH, DART_RECOVER, DART_CRUISE],
                         f"states seen: {states}")

        cruise, windup, dash, recover = runs[0], runs[1], runs[2], runs[3]
        self.assertGreaterEqual(cruise[1] * DT, DART_CRUISE_TIMER[0] - TIME_SLACK)
        self.assertLessEqual(cruise[1] * DT, DART_CRUISE_TIMER[1] + TIME_SLACK)
        self.assertAlmostEqual(windup[1] * DT, DART_WINDUP_TIME, delta=TIME_SLACK)
        self.assertAlmostEqual(dash[1] * DT, DART_DASH_TIME, delta=TIME_SLACK)
        self.assertAlmostEqual(recover[1] * DT, DART_RECOVER_TIME, delta=TIME_SLACK)
        self.assertLess(runs[4][2], 10.0)
        # the timer is set on entering a state and counts down
        for run, length in ((windup, DART_WINDUP_TIME), (dash, DART_DASH_TIME), (recover, DART_RECOVER_TIME)):
            self.assertLessEqual(run[3], length + 1e-9)
            self.assertGreaterEqual(run[3], length - TIME_SLACK)
        self.assertGreaterEqual(runs[4][3], DART_CRUISE_TIMER[0] - TIME_SLACK)
        self.assertLessEqual(runs[4][3], DART_CRUISE_TIMER[1] + 1e-9)

        thrust = enemies.STATS[DART].thrust
        aux_first = None
        first_cycle = int((runs[3][2] + DART_RECOVER_TIME) * STEP_RATE) + 2        # a second wind-up aims anew
        for s, aux, ang, speed, push, pre_v, pre_speed in log[:first_cycle]:
            if s == DART_WINDUP:
                if aux_first is None:
                    aux_first = aux
                self.assertAlmostEqual(float(np.linalg.norm(aux)), 1.0, delta=UNIT_TOL)
                np.testing.assert_allclose(aux, aux_first, atol=1e-9)        # locked: it doesn't track the ship
                self.assertLess(angle_gap(ang, math.atan2(aux[1], aux[0])), 0.01)
                self.assertLessEqual(float(np.linalg.norm(push)), thrust + THRUST_TOL)
                if pre_speed > 3.0:
                    self.assertLess(float(push @ pre_v), 0.0)             # brakes against its velocity
            elif s == DART_DASH:
                np.testing.assert_allclose(push, thrust * aux, atol=THRUST_TOL)
                self.assertLess(angle_gap(ang, math.atan2(aux[1], aux[0])), 0.01)
            elif s == DART_RECOVER:
                self.assertLess(float(np.linalg.norm(push)), 1e-9)
        self.assertGreater(max(dash_speed), 40.0)                         # "a dash adds about 50 u/s"
        self.assertLess(max(dash_speed), 80.0)

    def test_dash_goes_where_the_windup_aimed(self):
        b = Bench(gravity_on=False, ship_pos=(0.0, 40.0))
        k = b.add(DART, 0.0, 20.0)
        aux_at, last_dash_vel, recovered = None, None, False
        for _ in range(int(10 * STEP_RATE)):
            b.step()
            s = int(b.pool.state[k])
            if s == DART_WINDUP and aux_at is None:
                aux_at = b.pool.aux[k].copy()
            if s == DART_DASH and not recovered:
                last_dash_vel = b.pool.vel[k].copy()
            if s == DART_RECOVER:
                recovered = True                                            # only the first dash counts
        self.assertIsNotNone(aux_at)
        self.assertIsNotNone(last_dash_vel)
        self.assertGreater(cosine(last_dash_vel, aux_at), 0.95)

    def test_windup_aims_at_where_the_ship_will_be(self):
        for ship_vel in ((0.0, 0.0), (20.0, 0.0), (-15.0, 10.0)):
            with self.subTest(ship_vel=ship_vel):
                b = Bench(gravity_on=False, ship_pos=(0.0, 40.0), ship_vel=ship_vel)
                k = b.add(DART, 0.0, 15.0)
                b.pool.state[k], b.pool.timer[k] = DART_CRUISE, 0.0        # the timer has just run out
                for _ in range(20):
                    b.step()
                    if int(b.pool.state[k]) == DART_WINDUP:
                        break
                self.assertEqual(int(b.pool.state[k]), DART_WINDUP, "never started the wind-up")
                dart, ship, v = b.pre_pos[k], b.pre_ship_pos, b.pre_ship_vel
                dist = float(np.linalg.norm(ship - dart))
                want = unit(ship + v * (dist / DART_DASH_SPEED) - dart)
                self.assertGreater(cosine(b.pool.aux[k], want), 0.999)
                first = b.pool.aux[k].copy()
                for _ in range(int(0.4 * STEP_RATE)):
                    b.step()
                    self.assertEqual(int(b.pool.state[k]), DART_WINDUP)
                    np.testing.assert_allclose(b.pool.aux[k], first, atol=1e-9)

    def test_it_waits_while_the_ship_is_out_of_range_or_gone(self):
        far = Bench(gravity_on=False, ship_pos=(0.0, 60.0))
        k = far.add(DART, 0.0, 0.0)
        far.pool.timer[k] = 0.1
        far.run(0.4)                                                        # still far away: >35 u
        self.assertEqual(int(far.pool.state[k]), DART_CRUISE)

        gone = Bench(gravity_on=False, ship_alive=False, ship_pos=(0.0, 10.0))
        k = gone.add(DART, 0.0, 0.0)
        gone.pool.timer[k] = 0.0
        for _ in range(3 * STEP_RATE):
            gone.step()
            self.assertEqual(int(gone.pool.state[k]), DART_CRUISE)

    def test_cruise_pulls_toward_the_22_u_ring_and_circles(self):
        ship = (0.0, 40.0)
        for rel, label in ((35.0, "outside"), (10.0, "inside")):
            b = Bench(gravity_on=False, ship_pos=ship)
            k = b.add(DART, ship[0] + rel, ship[1])
            b.pool.timer[k] = 3.0
            push, _ = b.steer()
            self.assertLessEqual(float(np.linalg.norm(push[k])), 0.25 * enemies.STATS[DART].thrust + THRUST_TOL, label)
            if label == "outside":
                self.assertLess(push[k, 0], -1e-3)
            else:
                self.assertGreater(push[k, 0], 1e-3)
        b = Bench(gravity_on=False, ship_pos=ship)
        k = b.add(DART, ship[0] + DART_RING, ship[1])
        b.pool.timer[k] = 3.0
        push, _ = b.steer()
        radial, sideways = abs(push[k, 0]), abs(push[k, 1])
        self.assertGreater(sideways, 2.0 * radial + 1e-6)                    # on the ring, it just circles
        self.assertLessEqual(float(np.linalg.norm(push[k])), 0.25 * enemies.STATS[DART].thrust + THRUST_TOL)

    def test_cruise_heading_follows_velocity(self):
        b = Bench(gravity_on=False)
        k = b.add(DART, 25.0, 40.0, -6.0, 8.0)
        b.pool.timer[k] = 3.0
        b.steer()
        self.assertLess(angle_gap(float(b.pool.angle[k]), math.atan2(8.0, -6.0)), 0.05)

    def test_a_recovering_dart_can_fall_into_the_hole(self):
        b = Bench(ship_pos=(0.0, 40.0))
        k = b.add(DART, 10.0, 0.0)
        b.pool.state[k], b.pool.timer[k] = DART_RECOVER, DART_RECOVER_TIME
        b.run(1.2)
        self.assertFalse(b.pool.alive[k])


class Gunner(unittest.TestCase):
    def test_settles_on_its_orbit_and_holds_it(self):
        for seed in range(5):
            with self.subTest(seed=seed):
                b = Bench(seed=seed, rs=1.0, ship_alive=False)
                a = 1.3 * seed
                k = int(enemies.spawn(b.pool, GUNNER, (ENTRY_RADIUS * math.cos(a), ENTRY_RADIUS * math.sin(a)),
                                      b.ctx()))
                R = float(b.pool.aux[k, 0])
                worst = 0.0
                for i in range(int((GUNNER_SETTLE_TIME + GUNNER_HOLD_TIME) * STEP_RATE)):
                    b.step()
                    self.assertTrue(b.pool.alive[k], "swallowed")
                    if i >= GUNNER_SETTLE_TIME * STEP_RATE:
                        worst = max(worst, abs(float(np.hypot(*b.pool.pos[k])) - R))
                self.assertLess(worst, GUNNER_SETTLE_BAND, f"R={R:.1f}")
                self.assertAlmostEqual(float(b.pool.aux[k, 0]), R, places=9)    # the orbit radius stays put
                pos, vel = b.pool.pos[k:k + 1], b.pool.vel[k:k + 1]
                self.assertGreater(float(gravity.angular_momentum(pos, vel)[0]), 0.0)   # prograde
                along = float(vel[0] @ gravity.prograde(pos)[0])
                vc = float(gravity.circular_speed(np.hypot(*pos[0]), 1.0, b.gm))
                self.assertLess(abs(along - vc), 0.15 * vc)

    def test_thrust_directions_and_clamp(self):
        R = 30.0
        pro = gravity.prograde(np.array([[R, 0.0]]))[0]
        vc = float(gravity.circular_speed(R, 1.0, gravity.gm_of(1.0, LIGHT)))

        def push_for(x, vx, vz):
            b = Bench(ship_alive=False)
            k = b.add(GUNNER, x, 0.0, vx, vz)
            b.pool.aux[k, 0] = R
            return b.steer()[0][k]
        # On its orbit a gunner thrusts only enough to cancel its own drag. The brief's formula
        # left drag out; without this term it settles 20% below circular speed and sags inward
        # (a ruling at review, 06-12-2026).
        drag_only = pro * enemies.STATS[GUNNER].drag * vc
        checks = {   # each is its own sub-test, so one wrong rule doesn't hide the others
            "already on its orbit: only cancels drag":
                lambda: self.assertLess(np.linalg.norm(push_for(R, 0.0, vc) - drag_only), 1e-3),
            "too far out: pushed in": lambda: self.assertLess(push_for(R + 8.0, 0.0, vc)[0], -1e-3),
            "too far in: pushed out": lambda: self.assertGreater(push_for(R - 8.0, 0.0, vc)[0], 1e-3),
            "moving outward: braked": lambda: self.assertLess(push_for(R, 5.0, vc)[0], -1e-3),
            "too slow along the orbit: sped up": lambda: self.assertGreater(push_for(R, 0.0, 0.5 * vc) @ pro, 1e-3),
            "too fast along the orbit: slowed": lambda: self.assertLess(push_for(R, 0.0, 1.5 * vc) @ pro, -1e-3),
            "speed error only pushes along the orbit": lambda: self.assertLess(abs(push_for(R, 0.0, 0.5 * vc)[0]), 1e-3),
            "along-orbit thrust is k_t x (circular speed - speed) + drag x speed: zero error, drag term only":
                lambda: self.assertLess(abs(push_for(R, 0.0, vc) @ pro - enemies.STATS[GUNNER].drag * vc), 1e-3),
        }
        for name, check in checks.items():
            with self.subTest(name):
                check()
        limit = enemies.STATS[GUNNER].thrust
        for x, vx, vz in ((55.0, 20.0, 40.0), (10.0, -30.0, -40.0), (60.0, 0.0, 0.0), (5.0, 0.0, 0.0)):
            with self.subTest(clamp=(x, vx, vz)):
                self.assertLessEqual(float(np.linalg.norm(push_for(x, vx, vz))), limit + THRUST_TOL)

    def _orbiting(self, seed=0, ship_pos=(0.0, 0.0), ship_fn=None, R=30.0, **kw) -> tuple[Bench, int]:
        b = Bench(seed=seed, ship_pos=ship_pos, ship_fn=ship_fn, **kw)
        vc = float(gravity.circular_speed(R, 1.0, b.gm))
        k = b.add(GUNNER, R, 0.0, 0.0, vc)
        b.pool.aux[k, 0] = R
        return b, k

    def test_fires_on_its_timers(self):
        firsts, gaps = [], []
        for seed in range(6):
            b, k = self._orbiting(seed=seed)
            first_timer = float(b.pool.timer[k])
            self.assertGreaterEqual(first_timer, GUNNER_FIRST_TIMER[0] - 1e-9)
            self.assertLessEqual(first_timer, GUNNER_FIRST_TIMER[1] + 1e-9)
            b.run(25.0)
            times = [f.t for f in b.fires]
            self.assertGreaterEqual(len(times), 7, f"seed {seed}: {times}")
            firsts.append(times[0])
            gaps += list(np.diff(times))
            self.assertAlmostEqual(times[0], first_timer, delta=TIME_SLACK)
        for t in firsts:
            self.assertGreaterEqual(t, GUNNER_FIRST_TIMER[0] - TIME_SLACK)
            self.assertLessEqual(t, GUNNER_FIRST_TIMER[1] + TIME_SLACK)
        self.assertGreaterEqual(min(gaps), GUNNER_NEXT_TIMER[0] - TIME_SLACK)
        self.assertLessEqual(max(gaps), GUNNER_NEXT_TIMER[1] + TIME_SLACK)
        self.assertLess(min(gaps), 2.1)                                      # random across the range, not fixed
        self.assertGreater(max(gaps), 2.5)

    def test_slug_speed_and_aim_at_the_predicted_ship(self):
        circle = lambda t: ((10.0 * math.cos(1.2 * t), 10.0 * math.sin(1.2 * t)),
                            (-12.0 * math.sin(1.2 * t), 12.0 * math.cos(1.2 * t)))
        for seed in range(3):
            b, k = self._orbiting(seed=seed, ship_fn=circle)
            b.run(14.0)
            self.assertGreaterEqual(len(b.fires), 4)
            for f in b.fires:
                o = f.order
                gun = f.enemy_pos[k]
                dist = float(np.linalg.norm(f.ship_pos - gun))
                self.assertLess(dist, GUNNER_RANGE)
                vel = np.array([o.vx, o.vz])
                self.assertAlmostEqual(float(np.linalg.norm(vel)), SLUG_SPEED, delta=1e-4)   # no gunner velocity added
                want = unit(f.ship_pos + f.ship_vel * (dist / SLUG_SPEED) - gun)
                self.assertGreater(cosine(vel, want), 0.99)
                self.assertLess(float(np.hypot(o.x - gun[0], o.z - gun[1])), 3.0)           # it leaves from the gunner

    def test_waits_for_the_ship_to_come_into_range(self):
        b, k = self._orbiting(ship_pos=(150.0, 0.0))
        b.run(9.0)                                                          # every timer has run out by now
        self.assertEqual(b.fires, [])
        b.ship_pos = np.array([0.0, 0.0])
        b.run(0.5)
        self.assertGreaterEqual(len(b.fires), 1)
        self.assertLess(b.fires[0].t - 9.0, 0.3)                            # fires as soon as it can

    def test_does_not_fire_beyond_45_u(self):
        b, k = self._orbiting(ship_pos=(-30.0 - GUNNER_RANGE - 8.0, 0.0))   # ~53 u from the gunner at its start
        b.ship_fn = lambda t: ((-90.0, 0.0), (0.0, 0.0))
        b.run(10.0)
        self.assertEqual(b.fires, [])

    def test_a_dead_ship_gets_no_shots(self):
        b, k = self._orbiting(ship_alive=False)
        b.run(10.0)
        self.assertEqual(b.fires, [])


class Brute(unittest.TestCase):
    def _thrust(self):
        return enemies.STATS[BRUTE].thrust

    def test_approach_is_full_thrust_straight_at_the_ship(self):
        b = Bench(gravity_on=False, ship_pos=(0.0, 40.0))
        k = b.add(BRUTE, 10.0, 10.0)                                        # ~32 u away
        push, _ = b.steer()
        np.testing.assert_allclose(push[k], self._thrust() * unit((-10.0, 30.0)), atol=THRUST_TOL)
        self.assertLess(angle_gap(float(b.pool.angle[k]), math.atan2(30.0, -10.0)), 0.01)

    def test_charge_then_cooldown_then_approach(self):
        T = self._thrust()
        b = Bench(gravity_on=False, ship_pos=(0.0, 40.0))
        k = b.add(BRUTE, 0.0, 40.0 - (BRUTE_CHARGE_RANGE - 0.5))            # just inside 14 u
        norms = []
        for i in range(int(3.0 * STEP_RATE)):
            b.step()
            norms.append(float(np.linalg.norm(b.push[k])))
            if i == int(1.5 * STEP_RATE):
                b.ship_pos = np.array([0.0, 400.0])                         # nobody near for the approach to follow
        slack = int(TIME_SLACK * STEP_RATE) + 1
        charge_end, cool_end = int(BRUTE_CHARGE_TIME * STEP_RATE), int((BRUTE_CHARGE_TIME + BRUTE_COOLDOWN_TIME) * STEP_RATE)
        for i, n in enumerate(norms):
            if i < slack:
                continue
            if i < charge_end - slack:
                self.assertAlmostEqual(n, BRUTE_CHARGE_FACTOR * T, delta=1e-6, msg=f"step {i}")
            elif charge_end + slack <= i < cool_end - slack:
                self.assertAlmostEqual(n, BRUTE_COOLDOWN_FACTOR * T, delta=1e-6, msg=f"step {i}")
        # the charge lasts about 1 s: the number of steps at 1.6x thrust
        charging = sum(1 for n in norms if abs(n - BRUTE_CHARGE_FACTOR * T) < 1e-6)
        self.assertAlmostEqual(charging * DT, BRUTE_CHARGE_TIME, delta=TIME_SLACK)
        cooling = sum(1 for n in norms if abs(n - BRUTE_COOLDOWN_FACTOR * T) < 1e-6)
        self.assertAlmostEqual(cooling * DT, BRUTE_COOLDOWN_TIME - 0.0, delta=TIME_SLACK + 0.0)

    def test_approach_resumes_after_the_cooldown(self):
        T = self._thrust()
        b = Bench(gravity_on=False, ship_pos=(0.0, 40.0))
        k = b.add(BRUTE, 0.0, 40.0 - (BRUTE_CHARGE_RANGE - 0.5))
        for i in range(int(3.4 * STEP_RATE)):
            b.step()
            if i == int(1.5 * STEP_RATE):
                b.ship_pos = np.array([0.0, 400.0])
        self.assertAlmostEqual(float(np.linalg.norm(b.push[k])), T, delta=1e-6)
        self.assertGreater(b.push[k, 1], 0.0)                               # toward the (far) ship

    def test_it_charges_when_the_ship_comes_within_14_u(self):
        T = self._thrust()
        b = Bench(gravity_on=False, ship_pos=(0.0, 40.0))
        k = b.add(BRUTE, 0.0, 10.0)                                         # 30 u away
        for _ in range(int(6.0 * STEP_RATE)):
            b.step()
            if np.linalg.norm(b.push[k]) > 1.2 * T:
                dist = float(np.hypot(*(b.pre_pos[k] - b.pre_ship_pos)))
                self.assertGreater(dist, BRUTE_CHARGE_RANGE - 1.0)
                self.assertLess(dist, BRUTE_CHARGE_RANGE + 0.05)
                return
            self.assertAlmostEqual(float(np.linalg.norm(b.push[k])), T, delta=1e-6)   # until then, plain approach
        self.fail("it never charged")

    def test_it_coasts_when_the_ship_is_gone(self):
        b = Bench(ship_alive=False)
        k = b.add(BRUTE, 30.0, 0.0, 1.0, 2.0)
        push, _ = b.steer()
        self.assertLess(np.linalg.norm(push[k]), 1e-9)

    def test_world_contact_survives_and_bounces_while_others_die(self):
        for kind in ENEMY_KINDS:
            with self.subTest(kind=kind):
                w = World(seed=1, tuning=Tuning(waves=False))
                w.invulnerable = 0.0
                sx, sz = w.ship.pos[0]
                hull = w.hull
                k = w.spawn_enemy(kind, float(sx) + 0.5, float(sz))
                self.assertIsNotNone(k)
                w.step(Actions())
                stats = enemies.STATS[kind]
                self.assertEqual(w.hull, hull - stats.contact_damage)
                self.assertEqual(bool(w.enemies.alive[k]), bool(stats.survives_contact))
                if stats.survives_contact:
                    gap0 = float(np.hypot(*(w.enemies.pos[k] - w.ship.pos[0])))
                    for _ in range(int(0.5 * STEP_RATE)):
                        w.step(Actions())
                    self.assertTrue(w.enemies.alive[k])
                    self.assertGreater(float(np.hypot(*(w.enemies.pos[k] - w.ship.pos[0]))), gap0 + 1.0)

    def test_the_players_shots_shove_it(self):
        def brute_vz(fire: bool) -> float:
            w = World(seed=4, tuning=Tuning(waves=False, gravity_scale=0.0, invincible=True))
            w.ship.pos[0], w.ship.vel[0] = (0.0, 40.0), (0.0, 0.0)
            k = w.spawn_enemy(BRUTE, 0.0, 10.0)
            w.enemies.vel[k] = (0.0, 0.0)
            for _ in range(int(1.0 * STEP_RATE)):
                w.step(Actions(aim=(0.0, -1.0), fire=fire))
            self.assertTrue(w.enemies.alive[k])
            return float(w.enemies.vel[k, 1])
        shot, control = brute_vz(True), brute_vz(False)
        self.assertLess(shot, control - 4.0)                                # pushed north, along the shots


class HitAndDrag(unittest.TestCase):
    def test_hit_pushes_each_enemy_by_its_knockback_along_the_shot(self):
        for kind in ENEMY_KINDS:
            with self.subTest(kind=kind):
                b = Bench()
                k = b.add(kind, 20.0, 0.0, 1.0, 2.0)
                other = b.add(kind, -20.0, 0.0, 1.0, 2.0)
                enemies.hit(b.pool, np.array([k]), np.array([[0.0, -80.0]]))
                kb = enemies.STATS[kind].knockback
                np.testing.assert_allclose(b.pool.vel[k], (1.0, 2.0 - kb), atol=1e-9)
                np.testing.assert_allclose(b.pool.vel[other], (1.0, 2.0), atol=1e-12)

    def test_brute_is_pushed_1_6_u_per_s_per_hit_and_repeats_add_up(self):
        b = Bench()
        k = b.add(BRUTE, 20.0, 0.0)
        enemies.hit(b.pool, np.array([k]), np.array([[80.0, 0.0]]))
        self.assertAlmostEqual(float(b.pool.vel[k, 0]), 1.6, places=9)
        enemies.hit(b.pool, np.array([k, k, k]), np.array([[80.0, 0.0], [0.0, 80.0], [-30.0, 0.0]]))
        np.testing.assert_allclose(b.pool.vel[k], (1.6 + 1.6 - 1.6, 1.6), atol=1e-9)

    def test_drag_is_exponential_per_kind(self):
        for kind in ENEMY_KINDS:
            with self.subTest(kind=kind):
                b = Bench()
                k = b.add(kind, 20.0, 0.0, 10.0, -5.0)
                b.pool.state[k] = DART_CRUISE
                enemies.drag(b.pool, b.ctx())
                want = math.exp(-enemies.STATS[kind].drag * DT)
                np.testing.assert_allclose(b.pool.vel[k], np.array([10.0, -5.0]) * want, atol=11.2 * DRAG_TOL)
                self.assertLess(float(np.hypot(*b.pool.vel[k])), float(np.hypot(10.0, -5.0)))

    def test_a_dart_ignores_drag_during_its_dash_only(self):
        b = Bench()
        k = b.add(DART, 20.0, 0.0, 30.0, 0.0)
        for state, dragged in ((DART_DASH, False), (DART_CRUISE, True), (DART_WINDUP, True), (DART_RECOVER, True)):
            b.pool.vel[k] = (30.0, 0.0)
            b.pool.state[k] = state
            enemies.drag(b.pool, b.ctx())
            if dragged:
                self.assertLess(float(b.pool.vel[k, 0]), 30.0 - 1e-6, f"state {state}")
            else:
                self.assertAlmostEqual(float(b.pool.vel[k, 0]), 30.0, places=9)

    def test_drag_leaves_free_slots_alone(self):
        b = Bench(capacity=8)
        b.add(DRONE, 20.0, 0.0, 5.0, 5.0)
        enemies.drag(b.pool, b.ctx())
        self.assertTrue((b.pool.vel[1:] == 0.0).all())


# ---------------------------------------------------------------------------------------------
class Repeatability(unittest.TestCase):
    @staticmethod
    def _bench_run(seed, global_seed):
        random.seed(global_seed)
        np.random.seed(global_seed)
        b = mixed_bench(n=24, seed=seed, ring=(15.0, 60.0), ship_fn=lambda t: ((28.0 * math.cos(0.4 * t),
                                                                              28.0 * math.sin(0.4 * t)),
                                                                             (-11.2 * math.sin(0.4 * t),
                                                                              11.2 * math.cos(0.4 * t))))
        b.run(12.0)
        return b

    def test_the_same_seed_gives_the_same_result(self):
        a, c = self._bench_run(7, 1), self._bench_run(7, 12345)
        for name in ("alive", "pos", "vel", "state", "timer", "aux", "angle"):
            np.testing.assert_array_equal(getattr(a.pool, name), getattr(c.pool, name), err_msg=name)
        self.assertEqual([(f.t, f.order) for f in a.fires], [(f.t, f.order) for f in c.fires])
        d = self._bench_run(8, 1)
        self.assertFalse(np.array_equal(a.pool.pos, d.pool.pos))

    def test_world_games_repeat_exactly(self):
        def game(seed):
            w = World(seed=seed, tuning=Tuning(waves=False, invincible=True))
            for i in range(20):
                a = 2.0 * math.pi * i / 20
                w.spawn_enemy(ENEMY_KINDS[i % 4], ENTRY_RADIUS * math.cos(a), ENTRY_RADIUS * math.sin(a))
            for i in range(int(12 * STEP_RATE)):
                t = i * DT
                w.step(Actions(move=(math.cos(0.7 * t), math.sin(0.7 * t)),
                               aim=(math.cos(3 * t), math.sin(3 * t)), fire=True))
            return w.digest()
        self.assertEqual(game(3), game(3))
        self.assertNotEqual(game(3), game(4))


class Stress(unittest.TestCase):
    def test_128_mixed_enemies_for_30_s_around_a_circling_ship_stay_finite(self):
        circle = lambda t: ((28.0 * math.cos(0.4 * t), 28.0 * math.sin(0.4 * t)),
                            (-11.2 * math.sin(0.4 * t), 11.2 * math.cos(0.4 * t)))
        b = Bench(capacity=128, ship_fn=circle, seed=11)
        place = np.random.default_rng(12)
        for i in range(128):
            a = place.uniform(0.0, 2.0 * math.pi)
            b.add(ENEMY_KINDS[i % 4], ENTRY_RADIUS * math.cos(a), ENTRY_RADIUS * math.sin(a),
                  -8.0 * math.cos(a), -8.0 * math.sin(a))
        for i in range(30 * STEP_RATE):
            b.step()
            if i % STEP_RATE == 0:
                live = b.pool.live()
                for name in ("pos", "vel", "aux", "timer", "angle"):
                    self.assertTrue(np.isfinite(getattr(b.pool, name)[live]).all(), f"{name} at t={b.time:.1f}")
                self.assertTrue(np.isfinite(b.push).all())
        for f in b.fires:
            self.assertTrue(all(math.isfinite(v) for v in (f.order.x, f.order.z, f.order.vx, f.order.vz)))
        live = b.pool.live()
        self.assertGreater(live.size, 0)
        self.assertTrue((np.hypot(*b.pool.pos[live].T) < 4.0 * ARENA).all())      # nothing drifted away for good

    def test_steer_with_128_live_enemies_is_fast(self):
        b = mixed_bench(n=128, seed=3, ring=(10.0, 62.0), ship_pos=(5.0, 25.0), ship_vel=(3.0, -2.0))
        ctx = b.ctx()
        self.assertEqual(b.pool.count(), 128)
        for _ in range(30):                                   # warm up
            enemies.steer(b.pool, ctx)
        best = math.inf
        for _ in range(5):
            n = 100
            t0 = time.perf_counter_ns()
            for _ in range(n):
                enemies.steer(b.pool, ctx)
            best = min(best, (time.perf_counter_ns() - t0) / n / 1e6)
        print(f"\n  steer, 128 live enemies: {best:.3f} ms per call (goal {TIMING_TARGET_MS:g} ms, limit {TIMING_LIMIT_MS:g} ms)")
        self.assertLess(best, TIMING_LIMIT_MS)


if __name__ == "__main__":
    unittest.main()
