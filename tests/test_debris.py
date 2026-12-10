"""Checks the debris belt (phase 3, step 4's seams: sim/debris.py and its hooks in World): laying
the belt, the herding push that holds it while the hole grows, breaking rocks, what rocks do to
shots, slugs, enemies and the ship, clearing the belt at its sector's end, and how it is drawn.

The numbers are proposals; these tests check the rules, so the belt's own work can tune them.

Run from the project folder:
    .venv\\Scripts\\python.exe -m unittest tests.test_debris -v
"""
import math
import pathlib
import re
import sys
import unittest

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from infall.render import rocks as rock_look  # noqa: E402
from infall.render import scene  # noqa: E402
from infall.sim import debris, gravity, sectors, waves  # noqa: E402
from infall.sim.actions import Actions  # noqa: E402
from infall.sim.autopilot import autopilot  # noqa: E402
from infall.sim.kinds import DRONE, ROCK_BIG, ROCK_SMALL, SLUG  # noqa: E402
from infall.sim.pool import Pool  # noqa: E402
from infall.sim.tuning import DT, Tuning  # noqa: E402
from infall.sim.world import World  # noqa: E402

SPRITE_FRAG = pathlib.Path(scene.__file__).resolve().parent / "shaders" / "sprite.frag"


def laid(seed: int = 1, rs: float = 1.0, avoid=None) -> tuple[Pool, np.random.Generator, float]:
    """A fresh pool with the belt laid around a hole of r_s rs."""
    rng = np.random.default_rng(seed)
    pool = Pool(debris.ROCK_CAP)
    gm = gravity.gm_of(rs, Tuning().light_speed)
    debris.lay(pool, rng, rs, gm, avoid)
    return pool, rng, gm


def belt_world(seed: int = 3) -> World:
    """A campaign run from sector 2, stepped until its belt is laid (the sector opens at 2 s)."""
    w = World(seed=seed, tuning=Tuning(start_sector=2, invincible=True))
    for _ in range(int(3.0 / DT)):
        w.step(Actions())
        if w.rocks.alive.any():
            return w
    raise AssertionError("the belt was never laid")


def one_rock(w: World) -> int:
    """Keep only the live rock furthest from the ship and the hole's other rocks; returns its slot."""
    idx = w.rocks.live()
    k = int(idx[np.argmax(gravity.radius(w.rocks.pos[idx] - w.ship.pos[0]))])
    w.rocks.kill(idx[idx != k])
    w.rocks.age[k] = 10.0                         # long past its grace
    return k


class Lay(unittest.TestCase):
    def test_the_belt_is_a_stream_of_big_rocks_on_circular_prograde_orbits(self):
        pool, _, gm = laid()
        idx = pool.live()
        self.assertEqual(idx.size, debris.BIG_ROCKS)
        self.assertTrue((pool.kind[idx] == ROCK_BIG).all())
        self.assertTrue((pool.hp[idx] == debris.HP[ROCK_BIG]).all())
        r = gravity.radius(pool.pos[idx])
        self.assertTrue((np.abs(r - debris.BELT_RADIUS) <= 2.0 * debris.BELT_SPREAD + 1e-9).all())
        np.testing.assert_allclose(gravity.radius(pool.vel[idx]), gravity.circular_speed(r, 1.0, gm), rtol=1e-9)
        along = np.einsum("ij,ij->i", pool.vel[idx], gravity.prograde(pool.pos[idx]))
        self.assertTrue((along > 0.0).all())
        # A stream, not a ring: somewhere the orbit is open for at least the rest of the circle
        a = np.sort(np.arctan2(pool.pos[idx, 1], pool.pos[idx, 0]) % (2.0 * math.pi))
        gaps = np.diff(np.concatenate([a, [a[0] + 2.0 * math.pi]]))
        self.assertGreaterEqual(gaps.max(), 2.0 * math.pi - debris.STREAM_ARC - 1e-9)

    def test_no_rock_lands_on_the_ship_and_leftovers_go(self):
        pool, _, _ = laid(seed=4)
        spot = pool.pos[pool.live()[0]].copy()
        again, _, _ = laid(seed=4, avoid=spot)
        idx = again.live()
        self.assertLess(idx.size, debris.BIG_ROCKS)
        self.assertTrue((gravity.radius(again.pos[idx] - spot) > debris.AVOID + again.radius[idx]).all())
        debris.lay(again, np.random.default_rng(5), 1.0, gravity.gm_of(1.0, 90.0))
        self.assertEqual(again.count(), debris.BIG_ROCKS)          # not added to what was there

    def test_a_later_wave_tops_the_stream_back_up_beside_the_rocks_left(self):
        pool, rng, gm = laid(seed=6)
        pool.kill(pool.live()[: debris.BIG_ROCKS // 2])
        left = pool.live()
        pool.age[left] = 1.0                                       # to tell the rocks left from the new ones
        old = np.arctan2(pool.pos[left, 1], pool.pos[left, 0])
        came = debris.refill(pool, rng, 1.0, gm)
        self.assertEqual(came, debris.BIG_ROCKS // 2)
        self.assertEqual(pool.count(), debris.BIG_ROCKS)
        new = pool.live()[pool.age[pool.live()] == 0.0]
        self.assertEqual(new.size, came)
        self.assertTrue((pool.kind[new] == ROCK_BIG).all())
        r = gravity.radius(pool.pos[new])
        np.testing.assert_allclose(gravity.radius(pool.vel[new]), gravity.circular_speed(r, 1.0, gm), rtol=1e-9)
        a = np.arctan2(pool.pos[new, 1], pool.pos[new, 0])
        gap = np.abs((a[:, None] - old[None, :] + math.pi) % (2.0 * math.pi) - math.pi).min(axis=1)
        self.assertTrue((gap <= debris.REFILL_SPREAD + 1e-9).all())
        self.assertEqual(debris.refill(pool, rng, 1.0, gm), 0)    # already whole

    def test_a_refill_stays_within_the_pool_and_clear_of_the_ship(self):
        pool, rng, gm = laid(seed=6)
        pool.kill(pool.live()[:10])
        n = pool.capacity - pool.count() - 3                       # room for three more
        pool.spawn(n, pos=np.full((n, 2), 34.0), vel=np.zeros((n, 2)), radius=0.5, hp=1.0, kind=ROCK_SMALL)
        self.assertEqual(debris.refill(pool, rng, 1.0, gm), 3)
        self.assertEqual(pool.count(), pool.capacity)
        pool, rng, gm = laid(seed=6)
        pool.kill(pool.live()[:10])
        pool.age[pool.live()] = 1.0
        spot = pool.pos[pool.live()[0]].copy()
        debris.refill(pool, rng, 1.0, gm, avoid=spot)
        new = pool.live()[pool.age[pool.live()] == 0.0]
        self.assertGreater(new.size, 0)
        self.assertTrue((gravity.radius(pool.pos[new] - spot) > debris.AVOID + pool.radius[new]).all())

    def test_a_refill_with_no_rocks_left_lays_the_belt_afresh(self):
        pool, rng, gm = laid(seed=6)
        pool.kill(pool.live())
        self.assertEqual(debris.refill(pool, rng, 1.0, gm), debris.BIG_ROCKS)

    def test_the_world_refills_the_belt_as_each_later_wave_of_its_sector_starts(self):
        w = belt_world()
        live = w.rocks.live()
        w.rocks.kill(live[: live.size - 5])                        # five left
        for _ in range(int(120.0 / DT)):
            w.enemies.kill(w.enemies.live())
            w.step(Actions())
            if any(e.kind == "wave_start" for e in w.events):
                break
        self.assertEqual(w.director.wave, 7)
        big = w.rocks.live()[w.rocks.kind[w.rocks.live()] == ROCK_BIG]
        self.assertGreater(big.size, debris.BIG_ROCKS // 2)        # the stream is back (less any too near the ship)

    def test_the_classic_game_never_has_a_belt(self):
        w = World(seed=3, tuning=Tuning(campaign=False, invincible=True))
        for _ in range(int(400.0 / DT)):
            w.enemies.kill(w.enemies.live())
            w.step(Actions())
            self.assertFalse(w.rocks.alive.any(), f"wave {w.director.wave}")
            if w.director.wave >= 8:
                break
        self.assertGreaterEqual(w.director.wave, 8)

    def test_the_belt_is_laid_when_its_sector_opens_and_only_then(self):
        w = World(seed=3, tuning=Tuning(invincible=True))          # sector 1: no belt
        for _ in range(int(4.0 / DT)):
            w.step(Actions())
        self.assertEqual(w.director.wave, 1)
        self.assertFalse(w.rocks.alive.any())
        w = belt_world()
        self.assertIs(sectors.sector_of(w.director.wave), sectors.DEBRIS)
        self.assertGreater(w.rocks.count(), debris.BIG_ROCKS // 2)


class Herd(unittest.TestCase):
    def test_a_rock_on_the_belt_on_its_circular_orbit_feels_nothing(self):
        pool = Pool(4)
        gm = gravity.gm_of(1.5, 90.0)
        pos = np.array([[0.0, debris.BELT_RADIUS]])
        pool.spawn(1, pos=pos, vel=gravity.prograde(pos) * gravity.circular_speed(debris.BELT_RADIUS, 1.5, gm))
        np.testing.assert_allclose(debris.push(pool, 1.5, gm)[0], 0.0, atol=1e-9)

    def test_rocks_off_the_belt_are_pushed_back_and_rocks_falling_in_are_not(self):
        pool = Pool(4)
        gm = gravity.gm_of(1.0, 90.0)
        pool.spawn(3, pos=np.array([[debris.BELT_RADIUS + 5.0, 0.0], [debris.BELT_RADIUS - 5.0, 0.0], [2.5, 0.0]]))
        push = debris.push(pool, 1.0, gm)
        self.assertLess(push[0, 0], 0.0)              # in, toward the belt
        self.assertGreater(push[1, 0], 0.0)           # out
        np.testing.assert_array_equal(push[2], 0.0)   # inside 3 r_s: left to fall
        np.testing.assert_array_equal(push[3], 0.0)   # a free slot

    def test_the_belt_holds_while_the_hole_grows_through_the_sector(self):
        """Sector 2's five waves of about 22 s, the hole growing in each break as the game grows it:
        at every wave's start nine rocks in ten are within 4 u of the belt's radius."""
        t = Tuning()
        rs = t.rs * waves.hole_growth(6)
        pool, _, _ = laid(seed=2, rs=rs)
        for wave in range(6, 11):
            gm = gravity.gm_of(rs, t.light_speed)
            r = gravity.radius(pool.pos[pool.live()])
            self.assertGreaterEqual(np.mean(np.abs(r - debris.BELT_RADIUS) <= 4.0), 0.9, f"wave {wave}")
            target = t.rs * waves.hole_growth(wave + 1)
            for _ in range(int(22.0 / DT)):
                if rs < target:
                    rs = min(target, rs + t.hole_growth_rate * DT)
                gm = gravity.gm_of(rs, t.light_speed)
                idx = pool.live()
                push = debris.push(pool, rs, gm)[idx]
                pos, vel, gone = gravity.move(pool.pos[idx], pool.vel[idx], push, DT, rs, gm, t.near_factor * rs,
                                              t.substeps, t.swallow_factor * rs)
                pool.pos[idx], pool.vel[idx] = pos, vel
                pool.kill(idx[gone])
        self.assertEqual(pool.count(), debris.BIG_ROCKS)            # none fell in

    def test_a_rock_is_herded_to_its_own_radius_so_the_belt_keeps_its_thickness(self):
        pool = Pool(4)
        gm = gravity.gm_of(1.5, 90.0)
        home = debris.BELT_RADIUS + 2.0
        pos = np.array([[home, 0.0]])
        pool.spawn(1, pos=pos, vel=gravity.prograde(pos) * gravity.circular_speed(home, 1.5, gm),
                   aux=np.array([[home, 0.4]]))
        np.testing.assert_allclose(debris.push(pool, 1.5, gm)[0], 0.0, atol=1e-6)
        pool.pos[0, 0] = debris.BELT_RADIUS          # inward of its home: pushed back out, not to the line
        self.assertGreater(debris.push(pool, 1.5, gm)[0, 0], 0.0)

    def test_clusters_keep_their_gaps_while_they_orbit(self):
        rs = 1.5
        pool, _, gm = laid(seed=2, rs=rs)
        idx = pool.live()
        a0 = np.sort(np.arctan2(pool.pos[idx, 1], pool.pos[idx, 0]) % (2.0 * math.pi))
        gap0 = np.diff(np.concatenate([a0, [a0[0] + 2.0 * math.pi]])).max()
        t = Tuning()
        for _ in range(int(8.0 / DT)):
            i = pool.live()
            push = debris.push(pool, rs, gm)[i]
            pos, vel, gone = gravity.move(pool.pos[i], pool.vel[i], push, DT, rs, gm, t.near_factor * rs,
                                          t.substeps, t.swallow_factor * rs)
            pool.pos[i], pool.vel[i] = pos, vel
            pool.kill(i[gone])
        a1 = np.sort(np.arctan2(pool.pos[pool.live(), 1], pool.pos[pool.live(), 0]) % (2.0 * math.pi))
        gap1 = np.diff(np.concatenate([a1, [a1[0] + 2.0 * math.pi]])).max()
        self.assertGreater(gap0, 0.6)                # laid with a real gap, not a ring of rocks
        self.assertGreater(gap1, 0.5)                # still a gap after a few seconds of orbit


class Break(unittest.TestCase):
    def test_a_big_rock_takes_three_shots_and_breaks_into_small_ones(self):
        pool, rng, _ = laid()
        k = int(pool.live()[0])
        x, z = pool.pos[k]
        self.assertEqual(debris.strike(pool, [k], rng), [])
        self.assertEqual(debris.strike(pool, [k], rng), [])
        broken = debris.strike(pool, [k], rng)
        self.assertEqual(len(broken), 1)
        self.assertEqual((broken[0].kind, broken[0].x, broken[0].z), (ROCK_BIG, float(x), float(z)))
        small = pool.live()[pool.kind[pool.live()] == ROCK_SMALL]
        self.assertIn(small.size, range(debris.FRAGMENTS[0], debris.FRAGMENTS[1] + 1))
        self.assertEqual(pool.count(), debris.BIG_ROCKS - 1 + small.size)
        self.assertTrue((gravity.radius(pool.pos[small] - (x, z)) < 1.0).all())
        self.assertTrue((pool.hp[small] == debris.HP[ROCK_SMALL]).all())

    def test_two_hits_in_one_step_count_twice_and_a_small_rock_shatters(self):
        pool, rng, _ = laid()
        k = int(pool.live()[0])
        self.assertEqual(debris.strike(pool, [k, k], rng), [])
        self.assertEqual(pool.hp[k], debris.HP[ROCK_BIG] - 2)
        debris.strike(pool, [k], rng)
        small = pool.live()[pool.kind[pool.live()] == ROCK_SMALL]
        before = pool.count()
        self.assertEqual(debris.strike(pool, small[:1], rng)[0].kind, ROCK_SMALL)
        self.assertEqual(pool.count(), before - 1)                 # nothing left of it

    def test_new_fragments_are_shot_at_but_hit_nothing_else_for_a_moment(self):
        pool, rng, _ = laid()
        k = int(pool.live()[0])
        pool.age[pool.live()] = 5.0
        debris.strike(pool, [k], rng, math.inf)                    # breaks outright
        small = pool.live()[pool.kind[pool.live()] == ROCK_SMALL]
        self.assertFalse(np.isin(small, debris.solid(pool)).any())
        pool.age[small] = debris.GRACE
        self.assertTrue(np.isin(small, debris.solid(pool)).all())

    def test_the_pool_never_overflows(self):
        pool, rng, _ = laid()
        for _ in range(3):
            debris.strike(pool, pool.live(), rng, math.inf)
            self.assertLessEqual(pool.count(), debris.ROCK_CAP)
        self.assertEqual(pool.count(), 0)                          # small ones shatter

    def test_clearing_crumbles_every_rock_soon(self):
        pool, rng, _ = laid()
        pool.age[pool.live()] = 30.0
        debris.clear(pool, rng)
        left = pool.life[pool.live()] - pool.age[pool.live()]
        self.assertTrue(((left >= debris.CLEAR_TIME[0]) & (left <= debris.CLEAR_TIME[1])).all())

    def test_fragments_fall_back_toward_the_stream_and_then_crumble(self):
        pool, rng, _ = laid()
        k = int(pool.live()[0])
        home = float(pool.aux[k, 0])
        debris.strike(pool, [k, k, k], rng)
        small = pool.live()[pool.kind[pool.live()] == ROCK_SMALL]
        self.assertGreater(small.size, 0)
        self.assertTrue(np.isfinite(pool.life[small]).all())
        left = pool.life[small] - pool.age[small]
        self.assertTrue(((left >= debris.FRAGMENT_LIFE[0] - 1e-9) & (left <= debris.FRAGMENT_LIFE[1] + 1e-9)).all())
        self.assertTrue((np.abs(pool.aux[small, 0] - home) < 1.0).all())


class InTheWorld(unittest.TestCase):
    def test_a_shot_chips_a_rock(self):
        w = belt_world()
        k = one_rock(w)
        p, v = w.rocks.pos[k], w.rocks.vel[k]
        w.shots.spawn(1, pos=p - v / max(np.hypot(*v), 1e-9) * 0.5, vel=v, radius=w.tuning.shot_radius, life=1.0)
        w.step(Actions())
        self.assertEqual(w.shots.count(), 0)
        self.assertEqual(w.rocks.hp[k], debris.HP[ROCK_BIG] - 1)
        self.assertIn("hit", [e.kind for e in w.events])

    def test_slugs_stop_on_rocks_and_leave_them_whole(self):
        w = belt_world()
        k = one_rock(w)
        w.bullets.spawn(1, pos=w.rocks.pos[k], vel=w.rocks.vel[k], radius=0.45, life=4.0, kind=SLUG)
        w.step(Actions())
        self.assertEqual(w.bullets.count(), 0)
        self.assertEqual(w.rocks.hp[k], debris.HP[ROCK_BIG])

    def test_an_enemy_that_runs_into_a_rock_is_hurt_and_breaks_it(self):
        w = belt_world()
        w.enemies.kill(w.enemies.live())
        k = one_rock(w)
        e = w.spawn_enemy(DRONE, *w.rocks.pos[k])
        w.enemies.vel[e] = w.rocks.vel[k]
        w.step(Actions())
        self.assertEqual(w.enemies.hp[e], 1.0)                     # a drone has 2
        live = w.rocks.live()
        self.assertFalse((w.rocks.kind[live] == ROCK_BIG).any())   # the one big rock broke...
        self.assertGreaterEqual(live.size, debris.FRAGMENTS[0])     # ...into small ones
        self.assertIn("rock_break", [ev.kind for ev in w.events])
        score = w.score
        k = one_rock(w)
        w.enemies.pos[e], w.enemies.vel[e] = w.rocks.pos[k], w.rocks.vel[k]
        w.step(Actions())
        self.assertFalse(w.enemies.alive[e])
        self.assertEqual(w.score, score)                           # the belt's kill scores nothing

    def test_the_ship_that_hits_a_rock_is_damaged_and_breaks_it(self):
        w = World(seed=3, tuning=Tuning(start_sector=2))
        for _ in range(int(3.0 / DT)):
            w.step(Actions())
        w.enemies.kill(w.enemies.live())
        k = one_rock(w)
        w.invulnerable = 0.0
        w.ship.pos[0], w.ship.vel[0] = w.rocks.pos[k], w.rocks.vel[k]
        hull = w.hull
        w.step(Actions())
        self.assertEqual(w.hull, hull - debris.ROCK_DAMAGE)
        self.assertIn("rock_break", [e.kind for e in w.events])

    def test_a_small_rock_knocks_the_ship_aside_and_costs_no_hull(self):
        w = belt_world()
        w.enemies.kill(w.enemies.live())
        big = w.rocks.live()
        k = int(big[0])
        w.rocks.kind[k] = ROCK_SMALL
        w.rocks.radius[k] = 0.5
        w.rocks.hp[k] = debris.HP[ROCK_SMALL]
        w.rocks.age[k] = 5.0
        w.rocks.kill(big[big != k])
        w.invulnerable = 0.0
        w.ship.pos[0] = w.rocks.pos[k]
        w.ship.vel[0] = w.rocks.vel[k]
        before = w.ship.vel[0].copy()
        hull = w.hull
        w.step(Actions())
        self.assertEqual(w.hull, hull)
        self.assertNotIn("player_hit", [e.kind for e in w.events])
        self.assertIn("rock_break", [e.kind for e in w.events])
        self.assertGreater(float(np.linalg.norm(w.ship.vel[0] - before)), debris.SMALL_KNOCK * 0.5)

    def test_the_digest_counts_rocks_only_while_there_are_some(self):
        w = belt_world()
        before = w.digest()
        w.rocks.pos[w.rocks.live()[0]] += 0.5
        self.assertNotEqual(w.digest(), before)
        w.rocks.kill(w.rocks.live())
        gone = w.digest()
        w.rocks.pos[:] += 3.0                                      # what's left in free slots is ignored
        self.assertEqual(w.digest(), gone)

    def test_the_belt_crumbles_when_its_sector_is_cleared(self):
        """Every enemy is removed the moment it arrives, so the sector's waves pass quickly."""
        w = belt_world()
        cleared = None
        for _ in range(int(400.0 / DT)):
            w.enemies.kill(w.enemies.live())
            w.step(Actions())
            if any(e.kind == "sector_clear" for e in w.events):
                cleared = w.time
                break
        self.assertIsNotNone(cleared, "sector 2 never ended")
        self.assertTrue(w.offers)
        for _ in range(int(debris.CLEAR_TIME[1] / DT) + 2):
            w.step(Actions())
        self.assertEqual(w.rocks.count(), 0)


class Look(unittest.TestCase):
    def test_shape_ids_match_the_sprite_shader(self):
        line = re.search(r"const int (CIRCLE = 0[^;]*);", SPRITE_FRAG.read_text(encoding="utf-8")).group(1)
        ids = {name.strip(): int(value) for name, value in (p.split("=") for p in line.split(","))}
        self.assertEqual(ids, {name: getattr(scene, name) for name in ids})
        self.assertEqual(ids["ROCK"], scene.ROCK)

    def test_every_rock_is_one_rock_sprite_fading_in_as_it_comes_and_out_as_it_crumbles(self):
        w = belt_world()
        n = w.rocks.count()
        live = w.rocks.live()
        w.rocks.age[live] = 0.5 * rock_look.FADE_IN               # a big rock coming in is half there
        self.assertTrue(np.allclose(rock_look.rows(w.rocks, 1.0, 0.0)[:, 9], 0.5))
        w.rocks.age[live] = 5.0
        got = rock_look.rows(w.rocks, 1.0, 0.0)
        self.assertEqual(got.shape[0], n)
        self.assertTrue((got[:, 5] == scene.ROCK).all())
        self.assertTrue((got[:, 9] == 1.0).all())
        built = scene.build(w, 1.0, 0.0)
        self.assertEqual(int((built[:, 5] == scene.ROCK).sum()), n)
        k = int(live[0])
        w.rocks.life[k] = w.rocks.age[k] + 0.5 * rock_look.CRUMBLE
        again = rock_look.rows(w.rocks, 1.0, 0.0)
        self.assertAlmostEqual(float(again[0, 9]), 0.5, places=5)

    def test_each_rock_carries_its_own_shape_and_the_shader_draws_no_halo(self):
        w = belt_world()
        got = rock_look.rows(w.rocks, 1.0, 1.0)
        self.assertGreater(float(np.ptp(got[:, 10])), 0.5)     # column 10: a shape seed, one per rock
        self.assertTrue((got[:, 11] > 0.0).all())              # a little quad past the edge, for smoothing
        text = SPRITE_FRAG.read_text(encoding="utf-8")
        parts = text.split("vShape == ROCK")
        self.assertGreaterEqual(len(parts), 3)
        self.assertIn("vGlow.x", parts[1])                     # the outline uses the seed
        self.assertIn("halo = 0.0", parts[2])                  # and the shading does not turn it into a halo


# Actions the autopilot returned, with no rocks alive, before it grew eyes for them.
_BEFORE = {
    "classic-0": Actions(move=(-0.0, -1.0), aim=(-1.0, 0.0), fire=False),
    "classic-300": Actions(move=(0.9991821709463968, 0.10541040901143185),
                           aim=(-26.997054442902623, -7.868449719295995), fire=True),
    "sector1-400": Actions(move=(-0.83073424511259, -0.5566692141633266),
                           aim=(26.109016807718092, 87.1047829370935), fire=False),
    "drone": Actions(move=(-0.395998595505926, 0.40800280898814806),
                     aim=(47.380274940020485, -49.03025608038725), fire=True),
}


class Pilot(unittest.TestCase):
    def test_with_no_rocks_alive_it_returns_exactly_what_it_returned_before(self):
        w = World(seed=1, tuning=Tuning(campaign=False, invincible=True))
        self.assertEqual(autopilot(w), _BEFORE["classic-0"])
        self.assertEqual(autopilot(w, rocks=False), autopilot(w, rocks=True))
        for _ in range(300):
            w.step(autopilot(w))
        self.assertFalse(w.rocks.alive.any())
        self.assertEqual(autopilot(w), _BEFORE["classic-300"])

        w = World(seed=4, tuning=Tuning(invincible=True))
        for _ in range(400):
            w.step(autopilot(w))
        self.assertFalse(w.rocks.alive.any())
        self.assertEqual(autopilot(w), _BEFORE["sector1-400"])
        self.assertEqual(autopilot(w, rocks=False), autopilot(w))

        w = World(seed=2, tuning=Tuning(campaign=False, waves=False, invincible=True))
        w.spawn_enemy(DRONE, 40.0, -15.0)
        self.assertEqual(autopilot(w), _BEFORE["drone"])
        self.assertEqual(autopilot(w, rocks=True), autopilot(w, rocks=False))

    def test_with_a_rock_across_its_path_it_steers_or_shoots(self):
        w = World(seed=1, tuning=Tuning(waves=False, invincible=True))
        w.ship.pos[0] = (28.0, 0.0)
        w.ship.vel[0] = (0.0, 14.0)
        w.rocks.spawn(1, pos=(34.0, 0.0), vel=(0.0, 12.0), radius=1.7, hp=3.0, kind=ROCK_BIG,
                      aux=np.array([[34.0, 1.2]]))
        w.rocks.age[0] = 5.0
        w.spawn_enemy(DRONE, 70.0, 16.0)             # far enough to chase across the rock
        blind = autopilot(w, rocks=False)
        aware = autopilot(w, rocks=True)
        outward = np.array([1.0, 0.0])
        holds = float(np.dot(aware.move, outward)) < float(np.dot(blind.move, outward)) - 0.15
        aim = np.array(aware.aim, dtype=float)
        aim /= max(float(np.linalg.norm(aim)), 1e-9)
        shoots = bool(aware.fire) and float(np.dot(aim, outward)) > 0.8
        self.assertTrue(holds or shoots, f"aware {aware} blind {blind}")


if __name__ == "__main__":
    unittest.main()
