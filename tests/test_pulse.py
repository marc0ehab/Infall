"""Checks the shove pulse (phase 4, step 1b, Part A of docs/briefs/weapons.md): how its shove falls
with distance, what each kind, rock and slug takes from it, that it does no damage, how each boss
takes it (bosses.shove) and that it settles no boss's fight, when the autopilot presses it
(pulse.wanted), and that runs with it repeat.

Run from the project folder:
    .venv\\Scripts\\python.exe -m unittest tests.test_pulse -v
"""
import math
import pathlib
import sys
import unittest
from unittest import mock

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from infall.sim import beam, bosses, enemies, gravity, pulse, upgrades, weapons  # noqa: E402
from infall.sim.actions import Actions  # noqa: E402
from infall.sim.autopilot import autopilot  # noqa: E402
from infall.sim.kinds import (BRUTE, DART, DRONE, GIANT, GUNNER, ORBITER, ROCK_BIG, ROCK_SMALL, SHADE,  # noqa: E402
                              SLUG, WEAPON_EMPTY, WEAPON_PULSE)
from infall.sim.tuning import DT, Tuning  # noqa: E402
from infall.sim.world import World  # noqa: E402

PULSE = weapons.PULSE
RS2 = 1.6       # the hole's size on Pilot at sector 2's start
RS3 = 2.2       # ...and through most of sector 3


def armed(rs: float = 1.0, seed: int = 1) -> World:
    """The sandbox (no waves, no rocks), the hole rs across, the ship invincible with the pulse."""
    w = World(seed=seed, tuning=Tuning(waves=False, invincible=True, weapon=PULSE))
    w.set_rs(rs)
    w.rocks.kill(w.rocks.live())
    return w


def put(w: World, kind: int, x: float, z: float, vel=(0.0, 0.0)) -> int:
    """An enemy at (x, z), moving at vel."""
    k = w.spawn_enemy(kind, x, z)
    assert k is not None
    w.enemies.pos[k] = (x, z)
    w.enemies.vel[k] = vel
    return k


def slug(w: World, pos, vel=(0.0, 0.0)) -> int:
    stats = enemies.BULLETS[SLUG]
    return int(w.bullets.spawn(1, pos=pos, vel=vel, radius=stats.radius, life=stats.life, kind=SLUG)[0])


def ship(w: World) -> np.ndarray:
    return w.ship.pos[0].copy()


def orbit_ship(w: World, r: float) -> None:
    """The ship on the +z axis, r from the hole, on a circular orbit there."""
    w.ship.pos[0] = (0.0, r)
    w.ship.vel[0] = gravity.prograde(w.ship.pos[:1])[0] * float(gravity.circular_speed(r, w.rs, w.gm))


def circling(w: World, kind: int, r: float, share: float = 1.0) -> int:
    """An enemy on the +z axis, r from the hole, flying round it at `share` of the circular speed."""
    k = put(w, kind, 0.0, r)
    w.enemies.vel[k] = gravity.prograde(w.enemies.pos[k:k + 1])[0] * (share * float(gravity.circular_speed(r, w.rs, w.gm)))
    return k


def burst(w: World, at=None) -> list:
    """A pulse at `at` (the ship), straight through pulse.burst. Returns what a boss's hook told."""
    told: list = []
    pulse.burst(ship(w) if at is None else at, pulse.reach(w.boons), w.enemies, w.rocks, w.bullets, told)
    return told


class TheShove(unittest.TestCase):
    def test_it_is_strongest_at_the_ship_and_falls_in_a_straight_line_to_the_reach(self):
        w = armed()
        at = ship(w)
        gaps = (0.5, 2.0, 4.0, 6.0, 8.0, pulse.REACH - 0.01, pulse.REACH, pulse.REACH + 2.0)
        slots = [put(w, DRONE, at[0] + d, at[1]) for d in gaps]
        self.assertEqual(burst(w), [])
        speeds = []
        for d, k in zip(gaps, slots):
            vx, vz = (float(v) for v in w.enemies.vel[k])
            want = pulse.PUSH * enemies.STATS[DRONE].knockback * max(1.0 - d / pulse.REACH, 0.0)
            self.assertAlmostEqual(vx, want, places=9, msg=d)        # straight away from the ship
            self.assertEqual(vz, 0.0)
            speeds.append(vx)
        self.assertTrue(all(a > b for a, b in zip(speeds, speeds[1:6])))           # harder the closer
        self.assertEqual(speeds[-2:], [0.0, 0.0])                                   # none at the reach or past it
        self.assertGreater(speeds[0], 0.9 * pulse.PUSH * enemies.STATS[DRONE].knockback)

    def test_it_points_straight_away_from_the_ship_whatever_the_side(self):
        w = armed()
        at = ship(w)
        for a in np.linspace(0.0, 2.0 * math.pi, 7, endpoint=False):
            away = np.array([math.cos(a), math.sin(a)])
            k = put(w, GUNNER, *(at + away * 3.0))
            burst(w)
            want = pulse.PUSH * enemies.STATS[GUNNER].knockback * (1.0 - 3.0 / pulse.REACH)
            np.testing.assert_allclose(w.enemies.vel[k], away * want, atol=1e-9)
            w.enemies.kill(np.array([k]))
        k = put(w, DRONE, at[0], at[1])                               # on the ship itself: all of it, some way
        burst(w)
        self.assertAlmostEqual(float(np.hypot(*w.enemies.vel[k])), pulse.PUSH * enemies.STATS[DRONE].knockback)

    def test_each_kind_takes_its_own_knockback(self):
        w = armed()
        at = ship(w)
        took = {}
        for kind in (DRONE, DART, GUNNER, BRUTE):
            k = put(w, kind, at[0], at[1] - 3.0)
            burst(w)
            took[kind] = -float(w.enemies.vel[k, 1])
            self.assertEqual(float(w.enemies.vel[k, 0]), 0.0)
            self.assertAlmostEqual(took[kind], pulse.PUSH * enemies.STATS[kind].knockback * (1.0 - 3.0 / pulse.REACH))
            w.enemies.kill(np.array([k]))
        self.assertGreater(took[DRONE], took[DART])                   # the light ones fly; the heavy ones less
        self.assertGreater(took[DART], took[BRUTE])
        self.assertGreater(took[BRUTE], took[GUNNER])

    def test_a_moving_enemy_keeps_its_motion_and_gains_the_shove(self):
        w = armed()
        at = ship(w)
        k = put(w, DRONE, at[0] + 4.5, at[1], vel=(-7.0, 2.0))
        burst(w)
        np.testing.assert_allclose(w.enemies.vel[k], (-7.0 + 0.5 * pulse.PUSH * 3.0, 2.0))

    def test_kicks_says_what_burst_does_and_changes_nothing(self):
        w = armed()
        at = ship(w)
        slots = [put(w, kind, at[0] + dx, at[1] + dz, vel=(1.0, -2.0))
                 for kind, dx, dz in ((DRONE, 2.0, 1.0), (BRUTE, -5.0, 3.0), (GUNNER, 0.0, 12.0), (ORBITER, 4.0, -4.0))]
        before = w.enemies.vel.copy()
        idx, push, boss = pulse.kicks(at, pulse.reach(w.boons), w.enemies)
        np.testing.assert_array_equal(w.enemies.vel, before)
        self.assertEqual(idx.tolist(), [slots[0], slots[1], slots[3]])             # the gunner is past the reach
        self.assertEqual(boss.tolist(), [False, False, True])
        d = math.hypot(4.0, 4.0)                                      # a boss's row: knockback 1's push there
        np.testing.assert_allclose(push[2], np.array([4.0, -4.0]) / d * pulse.PUSH * (1.0 - d / pulse.REACH))
        with mock.patch.object(bosses, "shove", return_value=np.zeros((1, 2))):
            burst(w)
        np.testing.assert_allclose(w.enemies.vel[idx[~boss]] - before[idx[~boss]], push[~boss])
        np.testing.assert_array_equal(w.enemies.vel[slots[2]], before[slots[2]])
        empty = pulse.kicks(at, pulse.reach(w.boons), armed().enemies)
        self.assertEqual((empty[0].size, empty[1].shape, empty[2].size), (0, (0, 2), 0))

    def test_rocks_are_shoved_less_the_bigger_they_are(self):
        w = armed()
        at = ship(w)
        sizes = ((1.7, ROCK_BIG), (0.6, ROCK_SMALL), (pulse.ROCK_LEAST, ROCK_SMALL), (0.05, ROCK_SMALL))
        for radius, kind in sizes:
            w.rocks.spawn(1, pos=(at[0] + 3.0, at[1]), vel=(0.0, 0.0), radius=radius, hp=2.0, kind=kind)
        w.rocks.spawn(1, pos=(at[0], at[1] + pulse.REACH + 1.0), vel=(0.0, 0.0), radius=0.6, hp=1.0, kind=ROCK_SMALL)
        big, small, least, crumb, out = w.rocks.live()
        hp = w.rocks.hp.copy()
        burst(w)
        v = w.rocks.vel
        fall = 1.0 - 3.0 / pulse.REACH
        self.assertAlmostEqual(float(v[big, 0]), pulse.ROCK_PUSH / 1.7 * fall)
        self.assertAlmostEqual(float(v[small, 0]), pulse.ROCK_PUSH / 0.6 * fall)
        self.assertAlmostEqual(float(v[least, 0]), pulse.ROCK_PUSH / pulse.ROCK_LEAST * fall)
        self.assertEqual(float(v[crumb, 0]), float(v[least, 0]))      # a crumb isn't thrown harder still
        np.testing.assert_array_equal(v[[big, small, least, crumb], 1], 0.0)
        np.testing.assert_array_equal(v[out], (0.0, 0.0))
        np.testing.assert_array_equal(w.rocks.hp, hp)                 # shoved, not chipped
        self.assertEqual(w.rocks.count(), 5)

    def test_slugs_inside_the_reach_are_wiped_out_and_nothing_else_is(self):
        w = armed()
        at = ship(w)
        inside = [slug(w, (at[0] + 5.0, at[1])), slug(w, (at[0], at[1] - 8.9), vel=(0.0, -30.0)),
                  slug(w, (at[0] - 0.5, at[1] + 0.5), vel=(20.0, 20.0))]
        outside = [slug(w, (at[0] - pulse.REACH - 0.1, at[1])), slug(w, (at[0] + 20.0, at[1] + 20.0))]
        w.shots.spawn(1, pos=(at[0] + 2.0, at[1]), vel=(80.0, 0.0), radius=w.tuning.shot_radius, life=1.0)
        w.step(Actions(weapon=True))
        self.assertEqual(sorted(w.bullets.live().tolist()), outside)
        self.assertFalse(w.bullets.alive[inside].any())
        self.assertEqual(w.shots.count(), 1)                          # the ship's own shots fly on

    def test_it_does_no_damage(self):
        w = armed()
        at = ship(w)
        for n, kind in enumerate((DRONE, DART, GUNNER, BRUTE, ORBITER, GIANT, SHADE)):
            a = 2.0 * math.pi * n / 7
            put(w, kind, at[0] + 5.0 * math.cos(a), at[1] + 5.0 * math.sin(a))
        w.rocks.spawn(1, pos=(at[0] + 1.5, at[1] + 1.5), vel=(0.0, 0.0), radius=0.6, hp=1.0, kind=ROCK_SMALL)
        hp, rock_hp, score = w.enemies.hp.copy(), w.rocks.hp.copy(), w.score
        w.step(Actions(weapon=True))
        kinds = [e.kind for e in w.events]
        self.assertEqual([int(e.value) for e in w.events if e.kind == "weapon"], [WEAPON_PULSE])
        for kind in ("hit", "kill", "rock_break", "shield", "boss"):
            self.assertNotIn(kind, kinds)
        np.testing.assert_array_equal(w.enemies.hp, hp)
        np.testing.assert_array_equal(w.rocks.hp, rock_hp)
        self.assertEqual((w.enemies.count(), w.rocks.count(), w.score), (7, 1, score))

    def test_the_wider_pulse_reaches_farther_and_shoves_harder_at_the_same_place(self):
        w = armed()
        at = ship(w)
        near, far = put(w, DRONE, at[0] + 6.0, at[1]), put(w, DRONE, at[0], at[1] + pulse.REACH + 1.0)
        burst(w)
        plain = float(w.enemies.vel[near, 0])
        self.assertEqual(float(w.enemies.vel[far, 1]), 0.0)
        w.enemies.vel[:] = 0.0
        w.boons = upgrades.boons_of((PULSE, "pulse_reach"))
        wide = pulse.reach(w.boons)
        self.assertAlmostEqual(wide, 1.3 * pulse.REACH)
        burst(w)
        self.assertAlmostEqual(float(w.enemies.vel[near, 0]), pulse.PUSH * 3.0 * (1.0 - 6.0 / wide))
        self.assertGreater(float(w.enemies.vel[near, 0]), plain)
        self.assertAlmostEqual(float(w.enemies.vel[far, 1]), pulse.PUSH * 3.0 * (1.0 - (pulse.REACH + 1.0) / wide))


class WorthPressing(unittest.TestCase):
    """The brief's three jobs, played out in the world."""

    def fly(self, w: World, press: bool, seconds: float) -> list[str]:
        seen = []
        for n in range(round(seconds / DT)):
            w.step(Actions(weapon=press and n == 0))
            seen += [e.kind for e in w.events]
        return seen

    def test_an_enemy_between_the_ship_and_the_hole_is_knocked_in(self):
        for kind, from_hole in ((DRONE, 12.0), (DRONE, 14.0), (BRUTE, 14.0)):
            fate = {}
            for press in (False, True):
                w = armed(RS2)
                orbit_ship(w, from_hole * RS2 + 3.0)
                k = circling(w, kind, from_hole * RS2)
                fate[press] = "swallow" in self.fly(w, press, 4.0)
                self.assertFalse(fate[press] and w.enemies.alive[k])
            self.assertEqual(fate, {False: False, True: True}, (kind, from_hole))   # the pulse's doing

    def test_a_crowd_is_scattered_clear_of_the_ship(self):
        def gaps(press: bool) -> np.ndarray:
            w = armed(RS2)
            orbit_ship(w, 30.0)
            slots = [put(w, DRONE, 4.0 * math.sin(a), 30.0 + 4.0 * math.cos(a), vel=w.ship.vel[0])
                     for a in (-2.0, -0.7, 0.0, 0.7, 2.0)]
            self.fly(w, press, 0.5)
            d = w.enemies.pos[slots] - w.ship.pos[0]
            return np.hypot(d[:, 0], d[:, 1])

        alone, pressed = gaps(False), gaps(True)
        self.assertLess(float(alone.max()), 4.0)                      # unpressed, all five are closing
        self.assertGreater(float(pressed.min()), 6.0)                 # pressed, half a second on: all well clear
        self.assertGreater(float((pressed - alone).min()), 3.0)

    def test_a_slug_about_to_hit_is_gone(self):
        def struck(press: bool) -> bool:
            w = armed(RS2)
            w.invulnerable = 0.0
            orbit_ship(w, 30.0)
            at = ship(w)
            slug(w, at + (0.0, 3.0), vel=w.ship.vel[0] + (0.0, -30.0))
            return "player_hit" in self.fly(w, press, 0.5)

        self.assertTrue(struck(False))
        self.assertFalse(struck(True))


class TheBosses(unittest.TestCase):
    def test_a_boss_moves_only_through_shove(self):
        for kind in (ORBITER, GIANT, SHADE):
            w = armed(RS3)
            at = ship(w)
            k = put(w, kind, at[0] + 4.0, at[1])
            before = (w.enemies.vel[k].copy(), w.enemies.aux[k].copy(), float(w.enemies.timer[k]),
                      int(w.enemies.state[k]), float(w.enemies.hp[k]))
            with mock.patch.object(bosses, "shove", return_value=np.zeros((1, 2))) as hook:
                burst(w)
            self.assertEqual(hook.call_count, 1)
            pool, idx, push, told = hook.call_args.args
            self.assertIs(pool, w.enemies)
            self.assertEqual(idx.tolist(), [k])
            np.testing.assert_allclose(push, [[pulse.PUSH * (1.0 - 4.0 / pulse.REACH), 0.0]])
            after = (w.enemies.vel[k].copy(), w.enemies.aux[k].copy(), float(w.enemies.timer[k]),
                     int(w.enemies.state[k]), float(w.enemies.hp[k]))
            for a, b in zip(before, after):                           # the hook gave nothing: nothing changed
                np.testing.assert_array_equal(a, b)
            with mock.patch.object(bosses, "shove", return_value=np.array([[2.5, -1.0]])):
                burst(w)
            np.testing.assert_allclose(w.enemies.vel[k], before[0] + (2.5, -1.0))   # and what it gives is added

    def test_no_boss_takes_a_plain_enemys_shove(self):
        w = armed(RS3)
        at = ship(w)
        for kind in (ORBITER, GIANT):
            k = put(w, kind, at[0] + 3.0, at[1])
            burst(w)
            np.testing.assert_array_equal(w.enemies.vel[k], (0.0, 0.0))             # their bodies aren't moved
            w.enemies.kill(np.array([k]))

    # ---- the Orbiter
    def test_the_orbiters_orbit_drops_as_a_few_hits_would_drop_it(self):
        w = armed(RS2)
        k = put(w, ORBITER, 22.0, 0.0)
        pool, sel = w.enemies, np.array([k])
        held = float(pool.aux[k, 0])
        pool.aux[k, 1] = 0.0
        for push in ((pulse.PUSH, 0.0), (-pulse.PUSH, 0.0), (0.0, 0.5 * pulse.PUSH)):   # whichever way it points
            took = bosses.shove(pool, sel, np.array([push]), [])
            np.testing.assert_array_equal(took, [[0.0, 0.0]])
            hard = math.hypot(*push)
            self.assertAlmostEqual(held - float(pool.aux[k, 0]), bosses.ORBITER_PULSE * hard)
            self.assertEqual(float(pool.aux[k, 1]), bosses.REGAIN_DELAY)                # its climb back waits again
            held = float(pool.aux[k, 0])
        whole = bosses.ORBITER_PULSE * pulse.PUSH                     # the most one pulse does: at the ship itself
        self.assertGreaterEqual(whole, 2.0 * bosses.KNOCK)            # it helps: more than a hit or two...
        self.assertLessEqual(whole, 5.0 * bosses.KNOCK)               # ...and no more than a few

    def test_an_orbiter_whose_engines_have_failed_takes_nothing(self):
        w = armed(RS2)
        k = put(w, ORBITER, 10.0, 0.0)
        w.enemies.state[k] = bosses.ORBITER_FALL
        aux = w.enemies.aux[k].copy()
        np.testing.assert_array_equal(bosses.shove(w.enemies, np.array([k]), np.array([[pulse.PUSH, 0.0]]), []), [[0.0, 0.0]])
        np.testing.assert_array_equal(w.enemies.aux[k], aux)

    def test_every_charge_at_the_orbiter_from_touching_it_does_not_sink_it(self):
        w = armed(RS2)
        w.boons = upgrades.boons_of((PULSE, "pulse_charge", "pulse_reach"))     # three charges, the wide pulse
        w.charges = weapons.most_charges(PULSE, w.boons)
        k = put(w, ORBITER, 22.0, 0.0)
        w.enemies.aux[k] = (bosses.R0, 0.0)
        told = []
        for _ in range(w.charges):
            w.ship.pos[0] = w.enemies.pos[k] + (enemies.STATS[ORBITER].radius + w.tuning.ship_radius, 0.0)
            w.ship.vel[0] = w.enemies.vel[k]
            w.step(Actions(weapon=True))
            told += [e.kind for e in w.events if e.kind in ("boss", "swallow")]
            w.step(Actions())
        self.assertEqual((w.charges, told), (0, []))
        dropped = bosses.R0 - float(w.enemies.aux[k, 0])
        self.assertGreater(dropped, 3.0 * bosses.KNOCK)               # it helped...
        line = bosses.FAIL_AT * w.rs
        self.assertLess(dropped, 0.15 * (bosses.R0 - line))           # ...by a small part of the way down
        self.assertEqual(int(w.enemies.state[k]), bosses.ORBITER_HOLD)

    # ---- the Giant
    def test_the_giants_periapsis_drops_a_little_and_never_past_its_floor(self):
        w = armed(2.5)
        k = put(w, GIANT, 31.0, 0.0)
        pool, sel = w.enemies, np.array([k])
        self.assertEqual(float(pool.timer[k]), bosses.GIANT_PERI)
        plates, vel, hp = pool.aux[k].copy(), pool.vel[k].copy(), float(pool.hp[k])
        took = bosses.shove(pool, sel, np.array([[0.0, -pulse.PUSH]]), [])
        np.testing.assert_array_equal(took, [[0.0, 0.0]])
        self.assertAlmostEqual(bosses.GIANT_PERI - float(pool.timer[k]), bosses.GIANT_PULSE * pulse.PUSH)
        whole = bosses.GIANT_PULSE * pulse.PUSH
        self.assertGreaterEqual(whole, 2.0 * bosses.GIANT_KNOCK)      # as a few hits...
        self.assertLessEqual(whole, 0.05 * (bosses.GIANT_PERI - bosses.GIANT_PERI_MIN))   # ...a little of the way
        np.testing.assert_array_equal(pool.aux[k], plates)            # no plate, no strain, no hit point
        np.testing.assert_array_equal(pool.vel[k], vel)
        self.assertEqual(float(pool.hp[k]), hp)
        for _ in range(100):
            bosses.shove(pool, sel, np.array([[pulse.PUSH, 0.0]]), [])
        self.assertEqual(float(pool.timer[k]), bosses.GIANT_PERI_MIN)
        pool.timer[k] = 0.0                                           # one made without spawn() holds GIANT_PERI
        bosses.shove(pool, sel, np.array([[pulse.PUSH, 0.0]]), [])
        self.assertAlmostEqual(float(pool.timer[k]), bosses.GIANT_PERI - whole)

    # ---- the Shade
    def test_a_shielded_shade_is_pushed_but_never_toward_the_hole_and_a_bared_one_not_at_all(self):
        w = armed(RS3)
        k = put(w, SHADE, 30.0, 0.0)
        pool, sel = w.enemies, np.array([k])
        p, share = pulse.PUSH, bosses.SHADE_PULSE
        for push, bared, want in (
                ((0.0, p), False, (0.0, share * p)),                  # across its radius: all of its share
                ((0.0, 0.5 * p), False, (0.0, 0.5 * share * p)),      # a weaker pulse: in step
                ((p, 0.0), False, (share * p, 0.0)),                  # away from the hole: all of it
                ((-p, 0.0), False, (0.0, 0.0)),                       # at the hole: the shield takes it
                ((-p, p), False, (0.0, share * p)),                   # only the part across
                ((0.0, p), True, (0.0, 0.0)),                         # bared: not moved
                ((p, 0.0), True, (0.0, 0.0))):
            with self.subTest(push=push, bared=bared):
                pool.vel[k] = (1.0, 2.0)
                pool.state[k] = bosses.SHADE_BARED if bared else 0
                aux, hp = pool.aux[k].copy(), float(pool.hp[k])
                took = bosses.shove(pool, sel, np.array([push]), [])
                np.testing.assert_allclose(took, [want], atol=1e-12)
                np.testing.assert_array_equal(pool.vel[k], (1.0, 2.0))             # shove returns it; the pulse adds it
                np.testing.assert_array_equal(pool.aux[k], aux)                    # its shield is as it was
                self.assertEqual((int(pool.state[k]) & bosses.SHADE_BARED != 0, float(pool.hp[k])), (bared, hp))
        whole = share * p
        self.assertGreaterEqual(whole, 2.0 * bosses.SHADE_PUSH)       # about as a few hits do
        self.assertLessEqual(whole, 4.0 * bosses.SHADE_PUSH)

    def test_the_shades_share_never_points_at_the_hole_from_any_side(self):
        w = armed(RS3)
        k = put(w, SHADE, 0.0, 0.0)
        pool, sel = w.enemies, np.array([k])
        rng = np.random.default_rng(4)
        for _ in range(300):
            a, b = rng.uniform(0.0, 2.0 * math.pi, 2)
            r = rng.uniform(4.0, 58.0)
            pool.pos[k] = (r * math.cos(a), r * math.sin(a))
            push = np.array([[math.cos(b), math.sin(b)]]) * rng.uniform(0.1, 1.3 * pulse.PUSH)
            took = bosses.shove(pool, sel, push, [])[0]
            outward = float(took @ pool.pos[k]) / r
            self.assertGreaterEqual(outward, -1e-9, (r, a, b))                      # no part toward the hole
            self.assertLessEqual(float(np.hypot(*took)), bosses.SHADE_PULSE * float(np.hypot(*push[0])) + 1e-9)
            if r > bosses.SHADE_RING + bosses.SHADE_ROOM:
                self.assertAlmostEqual(outward, 0.0, places=9)                      # past its room: none outward
            tangent = np.array([-pool.pos[k, 1], pool.pos[k, 0]]) / r               # the part across always stays
            self.assertAlmostEqual(float(took @ tangent), bosses.SHADE_PULSE * float(push[0] @ tangent), places=9)

    def test_through_the_pulse_a_shade_is_never_sent_at_the_hole_or_out_of_the_arena(self):
        for ring, side in ((bosses.SHADE_RING, 1.0), (bosses.SHADE_RING, -1.0),
                           (bosses.SHADE_RING + bosses.SHADE_ROOM + 1.0, -1.0)):
            w = armed(RS3)
            k = put(w, SHADE, ring, 0.0)
            at = w.enemies.pos[k] + (side * 3.0, 1.0)                 # farther out (the pulse points in), or nearer the hole
            burst(w, at)
            vx, vz = (float(v) for v in w.enemies.vel[k])
            self.assertLess(vz, 0.0)                                  # the part across the radius: taken
            if side > 0.0 or ring > bosses.SHADE_RING + bosses.SHADE_ROOM:
                self.assertAlmostEqual(vx, 0.0, places=12)            # at the hole, or out from past its room: none
            else:
                self.assertGreater(vx, 0.0)
        for _ in range(40):                                           # pulse after pulse from the hole's side, far out:
            w.enemies.vel[k] = 0.0                                    # nothing ever points out
            burst(w, w.enemies.pos[k] - (2.0, 0.0))
            np.testing.assert_allclose(w.enemies.vel[k], (0.0, 0.0), atol=1e-12)
        bosses.burn(w.enemies, np.array([k]), [])                     # bared
        w.enemies.pos[k] = (bosses.SHADE_RING, 0.0)
        burst(w, w.enemies.pos[k] + (0.0, 2.0))
        np.testing.assert_array_equal(w.enemies.vel[k], (0.0, 0.0))

    # ---- the Shade's lane: a pulse helps, and alone it doesn't settle a sweep
    def hidden(self) -> tuple[World, int]:
        """A Shade holding the hole's shadow with a sweep's light still most of a second off, the
        ship parked far away (tests/test_shade.py's hidden_world)."""
        w = armed(RS3)
        k = put(w, SHADE, 40.0, 0.0)
        beam.start(w.beam, w.rng)
        for _ in range(int(40.0 / DT)):
            self.park(w)
            w.step(Actions())
            if w.beam.phase in (beam.WARN, beam.SWEEP) and self.to_light(w.beam) > 1.2 and self.in_lane(w, k) \
                    and float(np.hypot(*w.enemies.vel[k])) < 1.5:
                return w, k
        self.fail("it never came to rest in the lane ahead of a sweep")

    @staticmethod
    def park(w: World) -> None:
        w.ship.pos[0] = (0.0, 300.0)
        w.ship.vel[0] = 0.0

    @staticmethod
    def to_light(b: beam.Beam) -> float:
        share = abs(b.start) / abs(b.end - b.start)
        return b.timer + beam.SWEEP_TIME * share if b.phase == beam.WARN else b.timer - beam.SWEEP_TIME * (1.0 - share)

    @staticmethod
    def in_lane(w: World, k: int) -> bool:
        p = w.enemies.pos[k]
        along, half = beam.safe_lane(w.rs, enemies.STATS[SHADE].radius, w.rs, w.tuning.arena_radius)
        u, v = float(p @ beam.direction(w.beam)), float(p @ beam.across(w.beam))
        return bool(along.size and along[0] <= u <= along[-1] and abs(v) < float(np.interp(u, along, half)))

    def sweep(self, pulses_at: tuple[float, ...], shots_every: float | None, gap: float = 3.0) -> list:
        """One sweep over a hidden Shade. pulses_at: seconds before the light at which a pulse bursts
        `gap` u from its centre on the side the sweep stops on, so it shoves the Shade toward the
        light. shots_every: seconds between the ship's shots landing from that side, or None.
        Returns the sweep's beam_hit and shield events."""
        w, k = self.hidden()
        todo = sorted(pulses_at, reverse=True)
        seen, shot = [], 0.0
        while w.beam.phase in (beam.WARN, beam.SWEEP):
            self.park(w)
            w.enemies.aux[k, 1] = 0.0                                 # never tired: only the light could bare it
            side = beam.across(w.beam) * (1.0 if w.beam.end >= w.beam.start else -1.0)
            if todo and self.to_light(w.beam) <= todo[0]:
                todo.pop(0)
                burst(w, w.enemies.pos[k] + side * gap)
            shot += DT
            if shots_every is not None and shot >= shots_every:
                shot = 0.0
                w.shots.spawn(1, pos=w.enemies.pos[k] + side * 3.0, vel=-side * w.tuning.shot_speed,
                              radius=w.tuning.shot_radius, life=1.0)
            w.step(Actions())
            seen += [e.kind for e in w.events if e.kind in ("beam_hit", "shield")]
        self.assertEqual(todo, [])
        return seen

    def test_a_pulse_alone_does_not_empty_the_lane(self):
        for when in (1.2, 0.8, 0.4, 0.15):                            # whenever it is pressed before the light
            self.assertEqual(self.sweep((when,), None), [], when)
        self.assertEqual(self.sweep((1.2, 1.2 - pulse.AGAIN), None), [])            # nor do both charges

    def test_a_pulse_helps_fire_that_would_not_have_it_out_alone(self):
        fire = 0.17                                                   # six hits a second from the side
        self.assertEqual(self.sweep((), fire), [])                    # alone: its engines just hold the lane
        self.assertEqual(self.sweep((0.8,), fire), ["beam_hit", "shield"])          # with one pulse: out, and burned
        fire = 0.25                                                   # four a second: one pulse isn't enough...
        self.assertEqual(self.sweep((0.8,), fire), [])
        self.assertEqual(self.sweep((1.2, 0.7), fire), ["beam_hit", "shield"])      # ...both charges are


class ThePilot(unittest.TestCase):
    def test_a_crowd_close_in(self):
        w = armed()
        at = ship(w)
        close = pulse.CROWD_REACH * pulse.REACH
        beside = w.ship.vel[0].copy()                                 # flying along with the ship: none about to ram
        self.assertEqual(pulse.reason(w), "")
        for n in range(pulse.CROWD - 1):
            put(w, DRONE, at[0] + (close - 0.5) * (1 if n % 2 else -1), at[1] + n, vel=beside)
        self.assertEqual(pulse.reason(w), "")                         # one short of a crowd
        put(w, DRONE, at[0], at[1] + close + 0.5, vel=beside)         # in reach, but where the shove is weak
        put(w, GUNNER, at[0], at[1] + pulse.REACH - 0.5, vel=beside)
        self.assertLess(close + 0.5, pulse.REACH)
        self.assertEqual(pulse.reason(w), "")
        k = put(w, BRUTE, at[0], at[1] + close - 0.5, vel=beside)
        self.assertEqual(pulse.reason(w), pulse.CROWDED)
        self.assertTrue(pulse.wanted(w, Actions()))
        self.assertTrue(autopilot(w).weapon)
        w.enemies.kill(np.array([k]))
        self.assertFalse(autopilot(w).weapon)
        put(w, ORBITER, at[0] + 4.5, at[1], vel=beside)               # a boss close in counts as one of the crowd
        self.assertEqual(pulse.reason(w), pulse.CROWDED)

    def test_a_slug_about_to_hit_and_no_other_slug(self):
        def asked(offset, vel) -> str:
            w = armed()
            slug(w, ship(w) + offset, vel=w.ship.vel[0] + vel)        # vel: as the ship sees it
            return pulse.reason(w)

        soon = 30.0 * pulse.SLUG_SOON                                 # how far a slug flies in SLUG_SOON
        self.assertEqual(asked((soon - 0.5, 0.0), (-30.0, 0.0)), pulse.SLUG)       # at the ship, nearly there
        self.assertEqual(asked((0.0, -2.0), (0.0, 30.0)), pulse.SLUG)
        self.assertEqual(asked((2.0, 0.0), (-1.0, 0.0)), pulse.SLUG)               # drifting in, all but touching it
        self.assertEqual(asked((soon + 3.5, 0.0), (-30.0, 0.0)), "")               # at the ship, but not yet
        self.assertEqual(asked((3.0, 0.0), (30.0, 0.0)), "")                       # flying away
        self.assertEqual(asked((3.0, 0.0), (0.0, 0.0)), "")                        # in reach, going nowhere
        self.assertEqual(asked((0.0, 4.0), (30.0, 0.0)), "")                       # passing by
        miss = enemies.BULLETS[SLUG].radius + 1.0 + pulse.SLUG_MISS
        self.assertEqual(asked((3.0, miss + 0.3), (-30.0, 0.0)), "")               # a near miss stays a miss
        self.assertEqual(asked((3.0, miss - 0.3), (-30.0, 0.0)), pulse.SLUG)
        self.assertEqual(asked((pulse.REACH + 1.0, 0.0), (-300.0, 0.0)), "")       # only inside the reach, where it is wiped

    def test_the_slug_it_presses_for_is_the_one_that_would_hit(self):
        def fly(aim_off: float, piloted: bool) -> tuple[int, int]:
            """A slug from 12 u at where the ship will be, or aim_off u beside that. Returns the
            presses and the hits."""
            w, twin = armed(RS2), armed(RS2)
            for world in (w, twin):
                world.invulnerable = 0.0
                orbit_ship(world, 30.0)
            for _ in range(round(12.0 / 30.0 / DT)):
                twin.step(Actions())
            start = ship(w) + (0.0, 12.0)
            target = ship(twin) + (aim_off, 0.0)
            slug(w, start, vel=(target - start) / np.hypot(*(target - start)) * 30.0)
            pressed = struck = 0
            for _ in range(round(1.0 / DT)):
                press = piloted and w.charges > 0 and not w.weapon_held and pulse.wanted(w, Actions())
                self.assertEqual(pulse.reason(w) if press else pulse.SLUG, pulse.SLUG)
                w.step(Actions(weapon=press))
                pressed += sum(e.kind == "weapon" for e in w.events)
                struck += sum(e.kind == "player_hit" for e in w.events)
            return pressed, struck

        self.assertEqual(fly(0.0, False), (0, 1))                     # it would hit...
        self.assertEqual(fly(0.0, True), (1, 0))                      # ...so one press, and it is gone
        self.assertEqual(fly(6.0, False), (0, 0))                     # a miss...
        self.assertEqual(fly(6.0, True), (0, 0))                      # ...costs no charge

    def test_an_enemy_to_knock_in_and_no_other(self):
        def asked(kind: int, from_hole: float, gap: float = 3.0, share: float = 1.0, side: float = 1.0) -> str:
            w = armed(RS2)
            orbit_ship(w, from_hole * RS2 + gap * side)
            circling(w, kind, from_hole * RS2, share)
            return pulse.reason(w)

        self.assertEqual(asked(DRONE, 12.0), pulse.KNOCK)             # the cases WorthPressing plays out
        self.assertEqual(asked(DRONE, 14.0), pulse.KNOCK)
        self.assertEqual(asked(BRUTE, 14.0), pulse.KNOCK)
        self.assertEqual(asked(DRONE, 12.0, side=-1.0), "")           # the ship between it and the hole: no
        self.assertEqual(asked(DRONE, 5.0), "")                       # going in by itself: no charge for it
        self.assertEqual(asked(DRONE, pulse.KNOCK_IN + 1.0), "")      # too far from the hole
        self.assertEqual(asked(DRONE, 14.0, gap=8.5), "")             # at the reach's edge: too weak a shove
        self.assertEqual(asked(GUNNER, 12.0), "")                     # a gunner holds its orbit: not tried
        self.assertEqual(asked(ORBITER, 12.0), "")                    # nor a boss
        w = armed(RS2)                                                # off the line to the hole: no
        orbit_ship(w, 14.0 * RS2 + 3.0)
        put(w, DRONE, 5.0, 14.0 * RS2 + 3.0)
        self.assertEqual(pulse.reason(w), "")

    def test_what_it_presses_for_goes_in(self):
        w = armed(RS2)
        orbit_ship(w, 14.0 * RS2 + 3.0)
        k = circling(w, DRONE, 14.0 * RS2)
        act = autopilot(w)
        self.assertTrue(act.weapon)
        seen = []
        for _ in range(round(4.0 / DT)):
            w.step(act)
            seen += [e.kind for e in w.events]
            act = Actions()
        self.assertIn("swallow", seen)
        self.assertFalse(w.enemies.alive[k])

    def test_not_with_no_charge_and_not_twice_in_a_row(self):
        w = armed()
        pressed = []
        for n in range(round(3.0 / DT)):
            at = ship(w)
            w.enemies.kill(w.enemies.live())
            for dx, dz in ((3.0, 0.0), (-3.0, 0.0), (0.0, 3.0), (0.0, -3.0)):
                put(w, DRONE, at[0] + dx, at[1] + dz)
            self.assertEqual(pulse.reason(w) == "", w.pulse_at is not None and w.time - w.pulse_at[2] < pulse.AGAIN)
            act = autopilot(w)
            if act.weapon:
                self.assertGreater(w.charges, 0)
                pressed.append(n)
            w.step(act)
            self.assertNotIn(WEAPON_EMPTY, [int(e.value) for e in w.events if e.kind == "weapon"])
        self.assertEqual(len(pressed), weapons.CHARGES[PULSE])        # every charge, then it waits for the refill
        self.assertEqual(pressed[1] - pressed[0], round(pulse.AGAIN / DT))
        self.assertEqual(w.charges, 0)
        self.assertNotEqual(pulse.reason(w), "")                      # the crowd is still there: only the charge is missing
        self.assertFalse(autopilot(w).weapon)

    def test_the_test_changes_nothing_in_the_world(self):
        w = armed(RS2)
        orbit_ship(w, 14.0 * RS2 + 3.0)
        circling(w, DRONE, 14.0 * RS2)
        slug(w, ship(w) + (5.0, 5.0), vel=(3.0, 1.0))
        digest, state = w.digest(), w.rng.bit_generator.state
        self.assertEqual(pulse.reason(w), pulse.KNOCK)
        self.assertEqual((w.digest(), w.rng.bit_generator.state), (digest, state))


class Repeats(unittest.TestCase):
    def test_a_run_with_the_pulse_repeats_step_for_step(self):
        def run() -> tuple[list[str], int, int]:
            w = World(seed=5, tuning=Tuning(start_sector=2, invincible=True, weapon=PULSE))
            marks, presses = [], 0
            for _ in range(round(60.0 / DT)):
                w.step(autopilot(w))
                presses += sum(e.kind == "weapon" and int(e.value) == WEAPON_PULSE for e in w.events)
                if w.steps % 600 == 0:
                    marks.append(w.digest())
            return marks, presses, w.score

        first, again = run(), run()
        self.assertEqual(first, again)
        self.assertGreater(first[1], 0)                               # and the pulse was part of it


if __name__ == "__main__":
    unittest.main()
