"""The tides' tear (infall/sim/tear.py), phase 4's first rule, behind Tuning.tear: what tears and
what doesn't, what a torn enemy counts as, which hole tore it, and its look and its sound."""
from __future__ import annotations

import math
import unittest

import numpy as np

from infall import screens
from infall.audio import cues
from infall.render import fx as fx_module
from infall.render.fx import Fx
from infall.sim import companion, enemies, gravity, sectors, tear, weapons
from infall.sim.actions import Actions
from infall.sim.autopilot import autopilot
from infall.sim.kinds import BOSS_KINDS, BRUTE, DART, DRONE, ENEMY_KINDS, GIANT, GUNNER, ORBITER, SHADE
from infall.sim.pool import Pool
from infall.sim.tuning import DT, Tuning
from infall.sim.world import EVENT_KINDS, Event, World


def sandbox(tear_on: bool = True, **kw) -> World:
    """A world with no waves, the ship invincible and far from the hole, the tear on unless told."""
    w = World(seed=3, tuning=Tuning(waves=False, invincible=True, tear=tear_on, **kw))
    w.rocks.kill(w.rocks.live())
    return w


def put(w: World, kind: int, x: float, z: float, speed: float = 1.0) -> int:
    """An enemy at (x, z), going round the hole at `speed` of its circular speed there."""
    k = w.spawn_enemy(kind, x, z)
    w.enemies.pos[k] = (x, z)
    r = math.hypot(x, z)
    w.enemies.vel[k] = gravity.prograde(w.enemies.pos[k:k + 1])[0] * speed * float(gravity.circular_speed(r, w.rs, w.gm))
    return k


def with_companion(**kw) -> World:
    w = sandbox(rs=2.5, **kw)
    w.companion.on, w.companion.strength = True, 1.0
    return w


def fly(w: World, seconds: float) -> list[Event]:
    events = []
    for _ in range(round(seconds / DT)):
        w.step(Actions())
        events += list(w.events)
    return events


class TheSwitch(unittest.TestCase):
    def test_it_is_off_by_default_and_acts_only_in_the_campaign(self):
        self.assertFalse(Tuning().tear)
        self.assertFalse(tear.on(Tuning()))
        self.assertTrue(tear.on(Tuning(tear=True)))
        self.assertFalse(tear.on(Tuning(tear=True, campaign=False)), "the classic game never has it")

    def test_off_nothing_tears_and_no_strain_builds(self):
        w = sandbox(tear_on=False)
        k = put(w, DRONE, 3.5 * w.rs, 0.0)
        events = fly(w, 0.5)
        self.assertNotIn("torn", [e.kind for e in events])
        self.assertEqual(float(w.enemies.strain[k]), 0.0)

    def test_a_classic_run_with_both_switches_on_is_the_run_with_both_off(self):
        a = World(seed=5, tuning=Tuning(campaign=False, invincible=True))
        b = World(seed=5, tuning=Tuning(campaign=False, invincible=True, tear=True, heat=True))
        for n in range(40 * 120):
            a.step(autopilot(a))
            b.step(autopilot(b))
            if n % 600 == 599:
                self.assertEqual(a.digest(), b.digest(), f"at step {n + 1}")
        self.assertGreater(a.swallowed + a.kills, 0)

    def test_a_run_with_either_switch_on_sets_no_best_score(self):
        self.assertTrue(sectors.counts_for_best(Tuning()))
        self.assertFalse(sectors.counts_for_best(Tuning(tear=True)))
        self.assertFalse(sectors.counts_for_best(Tuning(heat=True)))
        self.assertFalse(sectors.counts_for_best(Tuning(campaign=False, tear=True)))
        self.assertFalse(sectors.counts_for_best(Tuning(weapon=weapons.PULSE)))          # as before
        self.assertFalse(sectors.counts_for_best(Tuning(start_sector=2)))


class TheStrain(unittest.TestCase):
    """tear.build on a pool of its own: the rule without the world."""
    RS = 1.0
    GM = gravity.gm_of(1.0, Tuning().light_speed)

    def pool(self, kind: int, dist: float) -> Pool:
        pool = Pool(4)
        pool.spawn(1, pos=(dist, 0.0), kind=kind)
        return pool

    def test_the_numbers_put_a_drone_first_and_a_brute_last(self):
        for table in (tear.LIMIT, tear.HOLD):
            self.assertEqual(set(table), set(ENEMY_KINDS))
            self.assertLess(table[DRONE], table[DART])
            self.assertLess(table[DART], table[GUNNER])
            self.assertLess(table[GUNNER], table[BRUTE])
        reach = [tear.reach(kind, self.RS, self.GM) for kind in (DRONE, DART, GUNNER, BRUTE)]
        self.assertEqual(reach, sorted(reach, reverse=True), "the lighter the kind, the farther out it gives way")
        self.assertGreater(min(reach), Tuning().swallow_factor * self.RS, "every kind tears outside the swallow radius")

    def test_strain_builds_past_the_limit_by_how_far_past(self):
        for kind in ENEMY_KINDS:
            reach = tear.reach(kind, self.RS, self.GM)
            self.assertAlmostEqual(tear.own_tide(reach, self.RS, self.GM), tear.LIMIT[kind], places=6)
            inside = self.pool(kind, 0.9 * reach)
            torn = tear.build(inside, self.RS, self.GM, None, DT)
            stretch = float(gravity.tide(inside.pos[:1], self.RS, self.GM)[0][0])
            self.assertGreater(stretch, tear.LIMIT[kind])
            self.assertAlmostEqual(float(inside.strain[0]), (stretch - tear.LIMIT[kind]) * DT)
            self.assertEqual(torn.size, 0, "one step is not a tear")

    def test_none_builds_under_the_limit_however_long(self):
        for kind in ENEMY_KINDS:
            outside = self.pool(kind, 1.05 * tear.reach(kind, self.RS, self.GM))
            for _ in range(600):
                self.assertEqual(tear.build(outside, self.RS, self.GM, None, DT).size, 0)
            self.assertEqual(float(outside.strain[0]), 0.0)
            self.assertTrue(math.isinf(tear.time_to_tear(kind, 1.05 * tear.reach(kind, self.RS, self.GM), self.RS, self.GM)))

    def test_it_tears_at_its_hold_in_the_time_the_tool_gives(self):
        for kind in ENEMY_KINDS:
            dist = 0.8 * tear.reach(kind, self.RS, self.GM)
            pool = self.pool(kind, dist)
            steps = 0
            while tear.build(pool, self.RS, self.GM, None, DT).size == 0:
                steps += 1
                self.assertLess(steps, 10_000)
            self.assertGreaterEqual(float(pool.strain[0]), tear.HOLD[kind])
            self.assertAlmostEqual((steps + 1) * DT, tear.time_to_tear(kind, dist, self.RS, self.GM), delta=1.5 * DT)

    def test_a_drone_tears_before_a_brute_in_the_same_place(self):
        dist = 0.7 * tear.reach(BRUTE, self.RS, self.GM)
        pool = Pool(4)
        pool.spawn(2, pos=(dist, 0.0), kind=np.array([DRONE, BRUTE]))
        first = None
        for step in range(10_000):
            torn = tear.build(pool, self.RS, self.GM, None, DT)
            if torn.size:
                first = (step, [int(pool.kind[k]) for k in torn])
                break
        self.assertEqual(first[1], [DRONE])
        self.assertLess(float(pool.strain[1]), tear.HOLD[BRUTE])

    def test_the_strain_eases_off_outside(self):
        pool = self.pool(DRONE, 0.9 * tear.reach(DRONE, self.RS, self.GM))
        tear.build(pool, self.RS, self.GM, None, DT)
        built = float(pool.strain[0])
        self.assertGreater(built, 0.0)
        pool.pos[0] = (3.0 * tear.reach(DRONE, self.RS, self.GM), 0.0)
        for n in range(1, 241):
            tear.build(pool, self.RS, self.GM, None, DT)
            self.assertAlmostEqual(float(pool.strain[0]), built * math.exp(-tear.EASE * n * DT), places=9)
        self.assertLess(float(pool.strain[0]), 0.06 * built, "two seconds out, a pass's strain is all but gone")

    def test_many_far_passes_never_tear_where_one_close_pass_does(self):
        """Just inside its reach for a moment, then out for a second, again and again."""
        reach = tear.reach(DRONE, self.RS, self.GM)
        pool = self.pool(DRONE, reach)
        for _ in range(200):
            pool.pos[0] = (0.97 * reach, 0.0)
            for _ in range(12):
                self.assertEqual(tear.build(pool, self.RS, self.GM, None, DT).size, 0)
            pool.pos[0] = (2.0 * reach, 0.0)
            for _ in range(120):
                tear.build(pool, self.RS, self.GM, None, DT)
        self.assertLess(float(pool.strain[0]), 0.5 * tear.HOLD[DRONE])
        self.assertLess(tear.time_to_tear(DRONE, 0.6 * reach, self.RS, self.GM), 0.1, "one close pass tears at once")

    def test_the_bosses_build_none_and_never_tear(self):
        pool = Pool(8)
        pool.spawn(3, pos=(2.0, 0.0), kind=np.array(BOSS_KINDS))
        for _ in range(600):
            self.assertEqual(tear.build(pool, self.RS, self.GM, None, DT).size, 0)
        self.assertFalse(pool.strain.any())

    def test_a_new_enemy_in_an_old_slot_starts_unstrained(self):
        pool = self.pool(BRUTE, 2.5)
        tear.build(pool, self.RS, self.GM, None, DT)
        self.assertGreater(float(pool.strain[0]), 0.0)
        pool.kill(0)
        self.assertEqual(int(pool.spawn(1, pos=(2.5, 0.0), kind=BRUTE)[0]), 0)
        self.assertEqual(float(pool.strain[0]), 0.0)

    def test_both_holes_tides_add(self):
        second = gravity.Second(x=10.0, z=0.0, rs=0.4, share=0.4, near=2.4, swallow=0.6)
        between = self.pool(DRONE, 7.5)                                  # outside each hole's own reach
        alone = self.pool(DRONE, 7.5)
        tear.build(alone, self.RS, self.GM, None, DT)
        tear.build(between, self.RS, self.GM, second, DT)
        want = float(gravity.tide(between.pos[:1], self.RS, self.GM, second)[0][0])
        self.assertEqual(float(alone.strain[0]), 0.0)
        self.assertAlmostEqual(float(between.strain[0]), (want - tear.LIMIT[DRONE]) * DT)
        self.assertGreater(float(between.strain[0]), 0.0)


class InTheWorld(unittest.TestCase):
    def test_a_skimming_enemy_is_torn_once_and_counts_as_a_swallow(self):
        for kind in ENEMY_KINDS:
            w = sandbox(feed_growth=0.05)
            w.give_weapon(weapons.PULSE)
            w.step(Actions(weapon=True))                       # a charge spent, so a refill is running
            w.step(Actions())
            k = put(w, kind, 0.6 * tear.reach(kind, w.rs, w.gm), 0.0)
            at = w.enemies.pos[k].copy()
            rs, refill, chain, mult = w.rs, w.refill, w.chain, w.multiplier
            events = []
            while w.enemies.alive[k]:
                w.step(Actions())
                events += list(w.events)
                self.assertLess(len(events), 5000)
            torn = [e for e in events if e.kind == "torn"]
            self.assertEqual(len(torn), 1, "one torn event each")
            self.assertEqual([e.kind for e in events if e.kind in ("swallow", "kill")], [])
            e = torn[0]
            self.assertEqual(int(e.value), kind)
            self.assertGreater(math.hypot(e.x, e.z), w.swallow_radius, "where it was torn, outside the swallow radius")
            self.assertLess(math.hypot(e.x - at[0], e.z - at[1]), 3.0)
            self.assertEqual(e.points, int(enemies.STATS[kind].score * w.tuning.swallow_bonus) * mult)
            self.assertEqual((w.score, w.swallowed, w.kills, w.chain), (e.points, 1, 0, chain + 1))
            self.assertAlmostEqual(w.rs, rs + 0.05, msg="it grows the hole as a swallow does")
            self.assertLess(w.refill, refill - weapons.SWALLOW_REFILL + 0.5, "and refills the weapon as one")
            self.assertGreater(refill - w.refill, weapons.SWALLOW_REFILL)

    def test_it_pays_what_the_same_enemy_swallowed_pays(self):
        torn_w, fed = sandbox(), sandbox(tear_on=False)
        put(torn_w, BRUTE, 0.6 * tear.reach(BRUTE, torn_w.rs, torn_w.gm), 0.0)
        put(fed, BRUTE, 1.2 * fed.rs, 0.0, speed=0.0)
        a = [e for e in fly(torn_w, 0.5) if e.kind == "torn"]
        b = [e for e in fly(fed, 0.5) if e.kind == "swallow"]
        self.assertEqual((len(a), len(b)), (1, 1))
        self.assertEqual((a[0].points, torn_w.score, torn_w.swallowed, torn_w.chain),
                         (b[0].points, fed.score, fed.swallowed, fed.chain))

    def test_one_the_hole_swallows_in_the_same_step_is_swallowed_not_torn(self):
        w = sandbox()
        k = w.spawn_enemy(DRONE, 0.0, 0.0)
        w.enemies.pos[k] = (w.swallow_radius + 0.05, 0.0)
        w.enemies.vel[k] = (-60.0, 0.0)
        w.enemies.strain[k] = tear.HOLD[DRONE] - 1e-9           # one step from a tear
        w.step(Actions())
        self.assertEqual([e.kind for e in w.events if e.kind in ("swallow", "torn")], ["swallow"])

    def test_far_out_nothing_is_torn(self):
        w = sandbox()
        ks = [put(w, kind, 2.0 * tear.reach(DRONE, w.rs, w.gm) + 2.0 * i, 0.0) for i, kind in enumerate(ENEMY_KINDS)]
        w.ship.pos[0] = (0.0, -55.0)                             # far side: nothing chases through the hole
        events = fly(w, 0.5)
        self.assertNotIn("torn", [e.kind for e in events])
        self.assertTrue(w.enemies.alive[ks].all())

    def test_the_ship_is_never_torn(self):
        w = sandbox()
        r = 3.2 * w.rs                                           # where the tide is far past every kind's limit
        w.ship.pos[0] = (r, 0.0)
        w.ship.vel[0] = gravity.prograde(w.ship.pos[:1])[0] * float(gravity.circular_speed(r, w.rs, w.gm))
        self.assertGreater(float(gravity.tide(w.ship.pos[:1], w.rs, w.gm)[0][0]), max(tear.LIMIT.values()))
        events = fly(w, 0.25)
        self.assertTrue(w.player_alive)
        self.assertEqual([e.kind for e in events if e.kind in ("torn", "player_died", "player_hit")], [])
        self.assertEqual(float(w.ship.strain[0]), 0.0)

    def test_the_bosses_are_never_torn(self):
        for kind in (ORBITER, SHADE, GIANT):
            w = sandbox()
            k = w.spawn_enemy(kind, 3.2 * w.rs, 0.0)
            w.enemies.pos[k] = (3.2 * w.rs, 0.0)
            events = []
            for _ in range(30):
                w.step(Actions())
                events += list(w.events)
                if w.enemies.alive[k]:
                    w.enemies.pos[k] = (3.2 * w.rs, 0.0)         # held where the tides are strongest
            self.assertNotIn("torn", [e.kind for e in events])
            self.assertEqual(float(w.enemies.strain[k]), 0.0)

    def test_the_classic_game_never_tears(self):
        w = sandbox(campaign=False)
        put(w, DRONE, 0.6 * tear.reach(DRONE, w.rs, w.gm), 0.0)
        self.assertNotIn("torn", [e.kind for e in fly(w, 0.3)])

    def test_torn_is_the_last_event_kind_with_a_cue_of_its_own(self):
        self.assertEqual(EVENT_KINDS[-1], "torn")
        self.assertEqual(len(set(EVENT_KINDS)), len(EVENT_KINDS))
        self.assertEqual(cues.EVENT_CUES["torn"], "torn")
        self.assertNotEqual(cues.cue_for(Event("torn", 3.0, 0.0, DRONE, 150)), cues.cue_for(Event("swallow", 3.0, 0.0, DRONE, 150)))
        self.assertIn(cues.cue_for(Event("torn", 3.0, 0.0, BRUTE, 900)), cues.RULES)


class TheDigest(unittest.TestCase):
    def test_the_strain_joins_it_only_while_the_tear_is_on(self):
        on, off = sandbox(), sandbox(tear_on=False)
        self.assertNotEqual(on.digest(), off.digest())
        for w in (on, off):
            w.spawn_enemy(DRONE, 30.0, 0.0)
        before = on.digest(), off.digest()
        on.enemies.strain[0] = off.enemies.strain[0] = 1.25
        self.assertNotEqual(on.digest(), before[0])
        self.assertEqual(off.digest(), before[1], "off, a recorded run's digest can't see it")
        classic = World(seed=3, tuning=Tuning(campaign=False, tear=True))
        plain = World(seed=3, tuning=Tuning(campaign=False))
        classic.enemies.strain[0] = 2.0
        self.assertEqual(classic.digest(), plain.digest())

    def test_a_run_with_it_on_repeats(self):
        marks = []
        for _ in range(2):
            w = World(seed=2, tuning=Tuning(invincible=True, tear=True, heat=True))
            for _ in range(15 * 120):
                w.step(autopilot(w))
            marks.append(w.digest())
        self.assertEqual(marks[0], marks[1])


class WhichHole(unittest.TestCase):
    def test_with_no_companion_it_is_the_main_holes(self):
        self.assertFalse(tear.by_companion(None, 40.0, 0.0, 2.5, 10125.0))

    def test_it_goes_to_the_hole_whose_own_tide_is_the_larger_there(self):
        w = with_companion()
        second = w.second
        self.assertTrue(tear.by_companion(second, second.x + 3.0, second.z, w.rs, w.gm))
        self.assertFalse(tear.by_companion(second, 7.0, 0.0, w.rs, w.gm))
        # nearer the companion, where a swallow would be its own, but the main hole's tide is still the larger
        d = math.hypot(second.x, second.z)
        x, z = second.x * 0.52, second.z * 0.52
        self.assertTrue(companion.took(second, x, z))
        mine = tear.own_tide(0.52 * d, w.rs, w.gm)
        theirs = tear.own_tide(0.48 * d, second.rs, w.gm * second.share)
        self.assertGreater(mine, theirs)
        self.assertFalse(tear.by_companion(second, x, z, w.rs, w.gm))

    def test_a_tear_the_companion_owns_still_counts_as_a_swallow(self):
        w = with_companion()
        second = w.second
        out = np.array([second.x, second.z]) / math.hypot(second.x, second.z)
        at = np.array([second.x, second.z]) + out * 0.6 * tear.reach(DRONE, second.rs, w.gm * second.share)
        k = w.spawn_enemy(DRONE, 0.0, 0.0)
        w.enemies.pos[k] = at
        w.enemies.vel[k] = companion.velocity(w.companion, w.rs, w.gm)
        w.enemies.strain[k] = tear.HOLD[DRONE] - 1e-6
        w.step(Actions())
        torn = [e for e in w.events if e.kind == "torn"]
        self.assertEqual(len(torn), 1)
        self.assertTrue(tear.by_companion(w.second, torn[0].x, torn[0].z, w.rs, w.gm))
        self.assertEqual((w.swallowed, w.score, w.chain), (1, torn[0].points, 1))
        self.assertGreater(torn[0].points, 0)


class TheLookAndTheSound(unittest.TestCase):
    def setUp(self):
        self.w = sandbox()
        self.fx = Fx(2)
        self.at = (0.0, 3.0 * self.w.rs)

    def torn(self, kind: int = DRONE) -> Event:
        return Event("torn", self.at[0], self.at[1], float(kind), 150)

    def test_a_torn_enemy_throws_a_swallows_burst(self):
        a, b = Fx(2), Fx(2)
        a.feed([self.torn(BRUTE)], self.w)
        b.feed([Event("swallow", self.at[0], self.at[1], float(BRUTE), 900)], self.w)
        self.assertTrue(a.shock_alive.any() and a.ember_alive.any() and a.spark_alive.any())
        for name in ("shock_life", "shock_r0", "shock_r1", "ember_pos", "ember_vel", "spark_pos", "spark_vel"):
            np.testing.assert_array_equal(getattr(a, name), getattr(b, name), err_msg=name)

    def test_its_stream_runs_from_where_it_was_torn_in_to_where_a_swallows_ends(self):
        self.fx.feed([self.torn(BRUTE)], self.w)
        self.assertEqual(int(self.fx.stream_alive.sum()), 1)
        self.assertEqual(float(self.fx.stream_life[0]), fx_module.STREAM_TORN_LIFE)
        self.assertGreater(fx_module.STREAM_TORN_LIFE, fx_module.STREAM_LIFE, "it feeds the disk for longer")
        self.fx.update(self.w, 0.2 * fx_module.STREAM_TORN_LIFE, 1.0)
        rows = self.fx._stream_rows()
        self.assertEqual(len(rows), fx_module.STREAM_PIECES)
        tail = rows[0, 0:2] - rows[0, 2] * np.array([math.cos(rows[0, 4]), math.sin(rows[0, 4])])
        np.testing.assert_allclose(tail, self.at, atol=1e-5, err_msg="it starts where the enemy was torn")
        self.fx.update(self.w, 0.4 * fx_module.STREAM_TORN_LIFE, 1.0)       # its head is at its end by now
        rows = self.fx._stream_rows()
        head = rows[-1, 0:2] + rows[-1, 2] * np.array([math.cos(rows[-1, 4]), math.sin(rows[-1, 4])])
        self.assertAlmostEqual(float(np.hypot(*head)), fx_module.STREAM_END * self.w.swallow_radius, places=4)
        frames = 0
        while self.fx.stream_alive.any():
            self.fx.update(self.w, 1.0 / 60.0, 1.0)
            frames += 1
            self.assertLess(frames, 200)

    def test_a_swallows_stream_is_as_it_was(self):
        self.fx.feed([Event("swallow", 1.5 * self.w.rs, 0.0, float(DRONE), 100)], self.w)
        self.assertEqual((float(self.fx.stream_life[0]), float(self.fx.stream_end[0])),
                         (fx_module.STREAM_LIFE, fx_module.STREAM_END))

    def test_the_stream_takes_no_draws_from_the_effects_generator(self):
        a, b = Fx(2), Fx(2)
        a._stream(self.at[0], self.at[1], self.w, self.w.enemies, (1.0, 0.5, 0.2), 1.0, torn=True)
        self.assertEqual(a.rng.bit_generator.state, b.rng.bit_generator.state)

    def test_none_of_the_main_holes_look_for_a_tear_the_companion_owns(self):
        w = with_companion()
        second = w.second
        near_it = Event("torn", second.x + 3.0, second.z, float(BRUTE), 900)
        self.assertTrue(tear.by_companion(second, near_it.x, near_it.z, w.rs, w.gm))
        self.fx.feed([near_it], w)
        self.assertFalse(self.fx.stream_alive.any(), "no stream: it has no disk")
        self.assertTrue(self.fx.ember_alive.any(), "its debris is thrown round it, as for what it swallows")
        live = np.flatnonzero(self.fx.ember_alive)
        gap = np.hypot(self.fx.ember_pos[live, 0] - second.x, self.fx.ember_pos[live, 1] - second.z)
        self.assertLess(float(gap.max()), 5.0 * second.swallow)
        self.fx.feed([Event("torn", 0.0, 3.0 * w.rs, float(BRUTE), 900)], w)
        self.assertEqual(int(self.fx.stream_alive.sum()), 1, "the main hole's still get theirs")

    def test_its_score_pops_up_as_a_swallows_does(self):
        popped = {}
        for kind in ("torn", "swallow"):
            m = screens.Messages()
            m.feed([Event(kind, 0.0, 3.0 * self.w.rs, float(DRONE), 150)], self.w, 1.0)
            self.assertEqual(len(m.popups), 1)
            popped[kind] = m.popups[0]
        self.assertEqual(popped["torn"], popped["swallow"])
        self.assertAlmostEqual(math.hypot(popped["torn"].x, popped["torn"].z), 5.0 * self.w.rs)
        w = with_companion()
        second = w.second
        m = screens.Messages()
        m.feed([Event("torn", second.x + 3.0, second.z, float(DRONE), 150)], w, 1.0)
        p = m.popups[0]
        self.assertAlmostEqual(math.hypot(p.x - second.x, p.z - second.z), 5.0 * second.rs, msg="round the hole that tore it")


if __name__ == "__main__":
    unittest.main()
