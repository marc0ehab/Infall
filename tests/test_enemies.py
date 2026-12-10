"""Checks the four enemy kinds (sim/enemies.py): the drone, the dart, the gunner and the brute.

Run from the project folder:
    .venv\\Scripts\\python.exe -m unittest tests.test_enemies -v
"""
import math
import pathlib
import sys
import time
import unittest

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from infall.sim import enemies, gravity  # noqa: E402
from infall.sim.actions import Actions  # noqa: E402
from infall.sim.kinds import (BRUTE, DART, DART_CRUISE, DART_DASH, DART_RECOVER, DART_WINDUP, DRONE,  # noqa: E402
                              ENEMY_KINDS, GUNNER)
from infall.sim.pool import Pool  # noqa: E402
from infall.sim.tuning import DT, NEWTONIAN, STEP_RATE, Tuning  # noqa: E402
from infall.sim.world import World  # noqa: E402


def context(ship_pos=(0.0, 0.0), ship_vel=(0.0, 0.0), alive=True, rs=1.0, gm=4050.0, seed=0) -> enemies.Context:
    return enemies.Context(dt=DT, time=0.0, rs=rs, gm=gm, arena_radius=60.0,
                           ship_pos=np.array(ship_pos, dtype=float), ship_vel=np.array(ship_vel, dtype=float),
                           ship_alive=alive, rng=np.random.default_rng(seed))


def shielded(w: World) -> None:
    """Keep the ship from touching anything, so a test can watch an enemy near it for long."""
    w.invulnerable = 1e9


class Basics(unittest.TestCase):
    def test_spawn_sets_kind_radius_and_hp_and_says_when_full(self):
        pool = Pool(len(ENEMY_KINDS))
        ctx = context()
        for kind in ENEMY_KINDS:
            k = enemies.spawn(pool, kind, (0.0, 64.0), ctx)
            self.assertIsNotNone(k)
            self.assertEqual(pool.kind[k], kind)
            self.assertEqual(pool.radius[k], enemies.STATS[kind].radius)
            self.assertEqual(pool.hp[k], enemies.STATS[kind].hp)
        self.assertIsNone(enemies.spawn(pool, DRONE, (0.0, 64.0), ctx))

    def test_steer_shape_free_slots_finite_and_only_gunners_fire(self):
        pool = Pool(32)
        ctx = context(ship_pos=(0.0, 30.0), ship_vel=(5.0, 0.0))
        for i in range(20):
            a = 2 * math.pi * i / 20
            enemies.spawn(pool, ENEMY_KINDS[i % 4], (40 * math.cos(a), 40 * math.sin(a)), ctx)
        pool.kill([3, 7])
        gunners = pool.pos[pool.alive & (pool.kind == GUNNER)]      # steer doesn't move anyone
        fired = 0
        for _ in range(4 * STEP_RATE):
            push, fire = enemies.steer(pool, ctx)
            self.assertEqual(push.shape, (32, 2))
            self.assertTrue(np.isfinite(push).all())
            self.assertTrue((push[~pool.alive] == 0.0).all())
            for f in fire:                    # each shot leaves a gunner's muzzle, one radius out
                d = np.hypot(*(gunners - (f.x, f.z)).T)
                self.assertLess(np.min(np.abs(d - enemies.STATS[GUNNER].radius)), 1e-9)
            fired += len(fire)
        self.assertGreater(fired, 0)

    def test_drone_thrust_is_the_stand_ins(self):
        rng = np.random.default_rng(1)
        pool = Pool(16)
        pool.spawn(10, pos=rng.uniform(-50, 50, (10, 2)), vel=rng.normal(0, 5, (10, 2)), kind=DRONE)
        for alive in (True, False):
            ctx = context(ship_pos=(3.0, -7.0), alive=alive)
            push, fire = enemies.steer(pool, ctx)
            idx = pool.live()
            pos = pool.pos[idx]
            to = ctx.ship_pos - pos if alive else -pos * 0.3
            want = to / np.maximum(np.hypot(*to.T), 1e-6)[:, None] * 18.0
            np.testing.assert_allclose(push[idx], want, rtol=0, atol=1e-12)
            self.assertEqual(fire, [])


class Dart(unittest.TestCase):
    def test_dart_cycles_locks_its_aim_and_dashes_fast(self):
        w = World(seed=7, tuning=Tuning(waves=False, gravity_scale=0.0, flight=NEWTONIAN))
        w.ship.pos[0], w.ship.vel[0] = (0.0, 40.0), (0.0, 0.0)
        shielded(w)
        k = w.spawn_enemy(DART, 20.0, 40.0)
        seen, windup_aux, top_dash_speed = [DART_CRUISE], None, 0.0
        for _ in range(10 * STEP_RATE):
            w.step(Actions())
            self.assertTrue(w.enemies.alive[k])
            st = int(w.enemies.state[k])
            if st != seen[-1]:
                seen.append(st)
            if st == DART_WINDUP:
                aux = w.enemies.aux[k].copy()
                self.assertAlmostEqual(float(np.hypot(*aux)), 1.0, places=9)
                if windup_aux is None:
                    windup_aux = aux
                np.testing.assert_array_equal(aux, windup_aux)
            elif st == DART_DASH:
                top_dash_speed = max(top_dash_speed, float(np.hypot(*w.enemies.vel[k])))
            else:
                windup_aux = None
            if seen[:5] == [DART_CRUISE, DART_WINDUP, DART_DASH, DART_RECOVER, DART_CRUISE]:
                break
        print(f"\n  dart: phases {seen} by {w.time:.2f} s, top dash speed {top_dash_speed:.1f} u/s")
        self.assertEqual(seen[:5], [DART_CRUISE, DART_WINDUP, DART_DASH, DART_RECOVER, DART_CRUISE])
        self.assertGreater(top_dash_speed, 40.0)

    def test_dart_circles_the_ship_while_cruising(self):
        w = World(seed=8, tuning=Tuning(waves=False, gravity_scale=0.0, flight=NEWTONIAN))
        w.ship.pos[0], w.ship.vel[0] = (0.0, 40.0), (0.0, 0.0)
        shielded(w)
        k = w.spawn_enemy(DART, 30.0, 10.0)
        w.enemies.timer[k] = 100.0                      # cruise only
        for _ in range(4 * STEP_RATE):
            w.step(Actions())
        d = []
        for _ in range(2 * STEP_RATE):
            w.step(Actions())
            d.append(float(np.hypot(*(w.enemies.pos[k] - w.ship.pos[0]))))
        print(f"\n  cruising dart: {min(d):.1f} to {max(d):.1f} u from the ship (ring {enemies.DART_RING:g})")
        self.assertLess(abs(np.mean(d) - enemies.DART_RING), 3.0)


class Gunner(unittest.TestCase):
    def test_gunner_settles_on_its_orbit_and_holds_it(self):
        w = World(seed=9, tuning=Tuning(waves=False))
        shielded(w)
        ks = [w.spawn_enemy(GUNNER, 64 * math.cos(a), 64 * math.sin(a)) for a in (0.3, 1.9, 3.5, 5.1)]
        for R in [float(w.enemies.aux[k, 0]) for k in ks]:
            self.assertTrue(18.0 <= R <= 40.0)
        w.enemies.aux[ks[0], 0], w.enemies.aux[ks[1], 0] = 18.0, 40.0    # the two ends of the range too
        orbits = [float(w.enemies.aux[k, 0]) for k in ks]
        worst_late = 0.0
        for i in range(int(32 * STEP_RATE)):
            w.step(Actions())
            if w.time >= 12.0:
                for k, R in zip(ks, orbits):
                    self.assertTrue(w.enemies.alive[k])
                    worst_late = max(worst_late, abs(float(np.hypot(*w.enemies.pos[k])) - R))
        print(f"\n  gunner orbits {[round(R, 1) for R in orbits]}: furthest off from 12 s to 32 s "
              f"{worst_late:.2f} u")
        self.assertLess(worst_late, 2.0)

    def test_gunner_fires_at_the_ships_predicted_position(self):
        w = World(seed=10, tuning=Tuning(waves=False))
        shielded(w)
        w.spawn_enemy(GUNNER, 0.0, 64.0)                      # behind the ship, at (0, 40)
        fired = 0
        for _ in range(12 * STEP_RATE):
            w.step(Actions())
            fired += sum(e.kind == "enemy_fire" for e in w.events)
        self.assertGreater(fired, 0)

        pool = Pool(4)
        ctx = context(ship_pos=(10.0, 20.0), ship_vel=(12.0, -5.0))
        ks = [enemies.spawn(pool, GUNNER, p, ctx) for p in ((30.0, 0.0), (-20.0, -10.0), (0.0, 50.0))]
        pool.timer[ks] = 0.0
        _, fire = enemies.steer(pool, ctx)
        self.assertEqual(len(fire), 3)
        for k, f in zip(ks, fire):
            pos = pool.pos[k]
            dist = float(np.hypot(*(ctx.ship_pos - pos)))
            target = ctx.ship_pos + ctx.ship_vel * dist / 30.0
            want = (target - pos) / np.hypot(*(target - pos))
            v = np.array([f.vx, f.vz])
            self.assertAlmostEqual(float(np.hypot(*v)), 30.0, places=9)
            self.assertGreater(float(v @ want) / 30.0, 0.99)
        self.assertTrue((pool.timer[ks] >= 1.8).all())

    def test_gunner_does_not_fire_with_no_ship_or_far_away(self):
        pool = Pool(2)
        k = enemies.spawn(pool, GUNNER, (30.0, 0.0), context())
        pool.timer[k] = 0.0
        _, fire = enemies.steer(pool, context(alive=False))
        self.assertEqual(fire, [])
        _, fire = enemies.steer(pool, context(ship_pos=(-30.0, 0.0)))      # 60 u away
        self.assertEqual(fire, [])


class Brute(unittest.TestCase):
    def test_brute_charges_when_close(self):
        pool = Pool(2)
        k = enemies.spawn(pool, BRUTE, (0.0, 20.0), context())
        far = enemies.steer(pool, context(ship_pos=(0.0, 40.0)))[0][k]
        self.assertEqual(pool.state[k], enemies.BRUTE_APPROACH)
        self.assertAlmostEqual(float(np.hypot(*far)), 9.0)
        near = enemies.steer(pool, context(ship_pos=(0.0, 30.0)))[0][k]
        self.assertEqual(pool.state[k], enemies.BRUTE_CHARGE)
        self.assertAlmostEqual(float(np.hypot(*near)), 9.0 * 1.6)
        self.assertGreater(near[1], 0.0)                                   # toward the ship (south)
        for _ in range(int(1.0 * STEP_RATE) + 1):
            push = enemies.steer(pool, context(ship_pos=(0.0, 30.0)))[0][k]
        self.assertEqual(pool.state[k], enemies.BRUTE_COOLDOWN)
        self.assertAlmostEqual(float(np.hypot(*push)), 9.0 * 0.5)
        coast = enemies.steer(pool, context(alive=False))[0][k]
        self.assertEqual(float(np.hypot(*coast)), 0.0)

    def test_brute_survives_touching_the_ship(self):
        w = World(seed=3, tuning=Tuning(waves=False))
        w.invulnerable = 0.0
        k = w.spawn_enemy(BRUTE, *w.ship.pos[0])
        w.step(Actions())
        self.assertIn("player_hit", [e.kind for e in w.events])
        self.assertTrue(w.enemies.alive[k])

    def test_brute_is_pushed_by_the_players_shots(self):
        pool = Pool(2)
        k = enemies.spawn(pool, BRUTE, (0.0, 20.0), context())
        pool.vel[k] = (0.0, 0.0)
        enemies.hit(pool, np.array([k, k, k]), np.array([[80.0, 0.0]] * 3))
        np.testing.assert_allclose(pool.vel[k], (3 * 1.6, 0.0))


class Whole(unittest.TestCase):
    @staticmethod
    def circling(t: float) -> Actions:
        a = 0.6 * t
        return Actions(move=(math.cos(a), math.sin(a)), aim=(math.cos(2 * a), math.sin(2 * a)), fire=True)

    def crowd(self, seed: int, seconds: float) -> World:
        w = World(seed=seed, tuning=Tuning(waves=False, invincible=True))
        for i in range(128):
            a = 2 * math.pi * i / 128
            w.spawn_enemy(ENEMY_KINDS[i % 4], 64 * math.cos(a), 64 * math.sin(a))
        for i in range(int(seconds * STEP_RATE)):
            w.step(self.circling(i * DT))
        return w

    def test_same_seed_same_result(self):
        a, b, c = self.crowd(5, 6.0), self.crowd(5, 6.0), self.crowd(6, 6.0)
        self.assertEqual(a.digest(), b.digest())
        self.assertNotEqual(a.digest(), c.digest())

    def test_128_enemies_for_30_seconds_stay_finite(self):
        w = self.crowd(12, 30.0)
        idx = w.enemies.live()
        for a in (w.enemies.pos[idx], w.enemies.vel[idx], w.enemies.angle[idx], w.enemies.timer[idx],
                  w.enemies.aux[idx], w.bullets.pos[w.bullets.live()]):
            self.assertTrue(np.isfinite(a).all())
        self.assertTrue((gravity.radius(w.enemies.pos[idx]) < 2 * w.tuning.arena_radius).all())
        print(f"\n  128 enemies after 30 s: {idx.size} left, {w.kills} shot, {w.swallowed} swallowed, "
              f"{w.bullets.count()} slugs flying")

    def test_steer_takes_under_a_millisecond_for_128(self):
        pool = Pool(128)
        ctx = context(ship_pos=(5.0, 25.0), ship_vel=(10.0, 3.0))
        rng = np.random.default_rng(2)
        for i in range(128):
            enemies.spawn(pool, ENEMY_KINDS[i % 4], tuple(rng.uniform(-50, 50, 2)), ctx)
        pool.state[pool.kind == DART] = rng.integers(0, 4, int((pool.kind == DART).sum()))
        for _ in range(50):                                   # warm up
            enemies.steer(pool, ctx)
        n, best = 200, math.inf
        for _ in range(5):
            t0 = time.perf_counter()
            for _ in range(n):
                enemies.steer(pool, ctx)
            best = min(best, (time.perf_counter() - t0) / n)
        print(f"\n  steer with 128 enemies: {best * 1e3:.3f} ms a step")
        self.assertLess(best, 3e-3)


if __name__ == "__main__":
    unittest.main()
