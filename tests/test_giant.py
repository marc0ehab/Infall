"""Checks the Giant, sector 4's boss (sim/bosses.py, render/bosses.py): it closes sector 4, comes
down from the wall onto a long orbit and holds it, the tides (gravity.tide, both holes added) tear
its plates of armour off as free rocks, each hit reaches its core in a share that grows as it is
bared and knocks its orbit lower, neither hole takes it even when it is rammed at one, and
shooting its core through pays its score with a banner; the screens, sounds and effects know it,
and its drawing shows its plates, its gaps, its core and the tide's pull.

The numbers are proposals the user judges in play; these tests check the rules the rest of the
game relies on.

Run from the project folder:
    .venv\\Scripts\\python.exe -m unittest tests.test_giant -v
"""
import math
import pathlib
import sys
import unittest

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from infall import screens  # noqa: E402
from infall.render import bosses as draw_bosses  # noqa: E402
from infall.render import fx as effects  # noqa: E402
from infall.render import rocks as draw_rocks  # noqa: E402
from infall.render import scene  # noqa: E402
from infall.sim import bosses, companion, debris, enemies, gravity, sectors, waves  # noqa: E402
from infall.sim.actions import Actions  # noqa: E402
from infall.sim.autopilot import autopilot  # noqa: E402
from infall.sim.kinds import BOSS_ARRIVES, BOSS_FALLS, BRUTE, GIANT, ROCK_BIG  # noqa: E402
from infall.sim.tuning import DT, Tuning  # noqa: E402
from infall.sim.world import Event, World  # noqa: E402

ARENA = 60.0
RS = Tuning().rs * waves.hole_growth(20)       # sector 4's hole: the cap, 2.5
GM = gravity.gm_of(RS, Tuning().light_speed)
RAM = 10.0                                     # u/s: World's shove on an enemy the ship rams


def sandbox(seed: int = 1) -> World:
    w = World(seed=seed, tuning=Tuning(waves=False, invincible=True))
    w.set_rs(RS)
    return w


def last_wave_of_sector_4(seed: int = 1) -> World:
    """A run from sector 4, stepped until its last wave starts (the Giant's)."""
    w = World(seed=seed, tuning=Tuning(invincible=True, start_sector=4))
    while w.time < 1200.0:
        w.step(autopilot(w))
        if any(e.kind == "wave_start" and int(e.value) == 20 for e in w.events):
            return w
    raise AssertionError("wave 20 never started")


def with_companion(w: World, angle: float) -> World:
    """The companion in, at full strength, at this angle round the hole."""
    companion.start(w.companion, angle)
    w.companion.strength = 1.0
    return w


def giant_on_its_orbit(w: World, r: float, angle: float = 0.0, held: float = bosses.GIANT_PERI) -> int:
    """A Giant at a turning point r (its periapsis held, or GIANT_APO) of the orbit it holds."""
    x, z = r * math.cos(angle), r * math.sin(angle)
    k = w.spawn_enemy(GIANT, x, z)
    w.enemies.pos[k] = w.enemies.prev_pos[k] = (x, z)     # World brings a boss in across from the companion
    w.enemies.angle[k] = math.atan2(-z, -x)               # facing the hole from here
    w.enemies.timer[k] = held
    _, l_orbit = bosses.giant_orbit(w.rs, w.gm, held)
    w.enemies.vel[k] = gravity.prograde(w.enemies.pos[k:k + 1])[0] * (float(l_orbit) / r)
    return k


def park(w: World) -> None:
    """The ship out of the way: no shots and no rams."""
    w.ship.pos[0], w.ship.vel[0] = (-200.0, 0.0), (0.0, 0.0)


def fly(w: World, k: int, seconds: float) -> tuple[list[float], list[float], bool]:
    """Step with the ship parked. Returns the Giant's distances from the hole and from the
    companion, step by step, and whether either hole took it."""
    to_hole, to_companion = [], []
    for _ in range(int(seconds / DT)):
        park(w)
        w.step(Actions())
        if not w.enemies.alive[k] or any(e.kind == "swallow" and int(e.value) == GIANT for e in w.events):
            return to_hole, to_companion, True
        p = w.enemies.pos[k]
        to_hole.append(math.hypot(*p))
        s = w.second
        if s is not None:
            to_companion.append(math.hypot(p[0] - s.x, p[1] - s.z))
    return to_hole, to_companion, False


class Plan(unittest.TestCase):
    def test_sector_4_and_its_returns_close_on_the_giant(self):
        self.assertIs(sectors.COMPANION.boss, GIANT)
        self.assertEqual(sectors.boss_of(20), GIANT)
        self.assertEqual(sectors.boss_of(40), GIANT)              # sector 8, the companion again in endless
        self.assertIsNone(sectors.boss_of(19))

    def test_it_comes_last_and_alone_in_the_brutes_place(self):
        groups = waves.plan_groups(20, np.random.default_rng(7), ARENA, boss=GIANT)
        self.assertEqual(groups[-1].kind, GIANT)
        self.assertEqual(len(groups[-1].orders), 1)
        self.assertFalse(any(o.kind == BRUTE for g in groups for _, o in g.orders))


class Tides(unittest.TestCase):
    def test_one_hole_stretches_along_the_line_to_it(self):
        for r in (8.0, 14.0, 30.0):
            for pos in ((r, 0.0), (0.0, -r)):
                stretch, axis = gravity.tide(np.array([pos]), RS, GM)
                self.assertAlmostEqual(float(stretch[0]), 2.0 * GM / (r - RS) ** 3, delta=1e-9 * stretch[0])
                along = np.asarray(pos) / r
                self.assertAlmostEqual(abs(float(axis[0] @ along)), 1.0, places=12)

    def test_far_out_it_is_newtons(self):
        r = 4000.0
        stretch, _ = gravity.tide(np.array([[r, 0.0]]), RS, GM)
        # (r / (r - r_s))^3: 1 + 3 r_s/r to first order
        self.assertAlmostEqual(float(stretch[0]) / (2.0 * GM / r ** 3), 1.0, delta=4.0 * RS / r)

    def test_two_holes_add(self):
        """Halfway between two equal holes both stretch along the line joining them."""
        s = gravity.Second(x=40.0, z=0.0, rs=RS, share=1.0, near=6.0 * RS, swallow=1.5 * RS)
        stretch, axis = gravity.tide(np.array([[20.0, 0.0]]), RS, GM, s)
        self.assertAlmostEqual(float(stretch[0]), 2.0 * 2.0 * GM / (20.0 - RS) ** 3, delta=1e-9 * stretch[0])
        self.assertAlmostEqual(abs(float(axis[0, 0])), 1.0, places=12)
        across = np.array([[20.0, 0.0]])          # the companion's own tide adds to the hole's off the axis too
        one, _ = gravity.tide(across + (0.0, 6.0), RS, GM)
        both, _ = gravity.tide(across + (0.0, 6.0), RS, GM, s)
        self.assertGreater(float(both[0]), float(one[0]))


class Flight(unittest.TestCase):
    def test_it_arrives_with_its_armour_on_and_the_long_orbits_angular_momentum(self):
        w = sandbox()
        k = w.spawn_enemy(GIANT, ARENA + 4.0, 0.0)
        self.assertEqual([(e.kind, e.value) for e in w.events[-2:]], [("spawn", GIANT), ("boss", BOSS_ARRIVES)])
        self.assertEqual(float(w.enemies.aux[k, 0]), bosses.GIANT_ARMOUR)
        _, l_orbit = bosses.giant_orbit(w.rs, w.gm)
        l_now = gravity.angular_momentum(w.enemies.pos[k:k + 1], w.enemies.vel[k:k + 1])[0]
        self.assertAlmostEqual(float(l_now), l_orbit, places=9)

    def test_it_comes_in_with_every_plate_on_facing_the_hole_and_holding_its_periapsis(self):
        w = sandbox()
        k = w.spawn_enemy(GIANT, ARENA + 4.0, 0.0)
        self.assertEqual(int(w.enemies.state[k]), bosses.GIANT_PLATES)
        self.assertEqual(bin(bosses.GIANT_PLATES).count("1"), bosses.GIANT_ARMOUR)
        self.assertEqual(float(w.enemies.aux[k, 1]), 0.0)                       # no strain yet
        self.assertEqual(float(w.enemies.timer[k]), bosses.GIANT_PERI)
        self.assertAlmostEqual(math.cos(float(w.enemies.angle[k])), -1.0, places=9)

    def test_in_the_companions_sector_it_comes_in_across_the_hole_from_it(self):
        w = last_wave_of_sector_4()
        for _ in range(int(30.0 / DT)):
            w.step(autopilot(w))
            spawned = [e for e in w.events if e.kind == "spawn" and int(e.value) == GIANT]
            if spawned:
                ang = math.atan2(spawned[0].z, spawned[0].x)
                gap = (w.companion.angle - ang) % (2.0 * math.pi)
                self.assertAlmostEqual(gap, math.pi, delta=0.05)
                return
        self.fail("no Giant came")

    def test_it_comes_down_from_the_wall_onto_its_long_orbit_and_holds_it(self):
        """The stand-in came in with more energy than its orbit has and dived to about 9 u, where
        all its armour came off at once. Now each fall in turns near the periapsis it holds, and
        each climb out near its apoapsis."""
        w = sandbox()
        k = w.spawn_enemy(GIANT, ARENA + 4.0, 0.0)
        to_hole, _, taken = fly(w, k, 30.0)
        self.assertFalse(taken)
        r = np.array(to_hole)
        mid = 0.5 * (bosses.GIANT_PERI + bosses.GIANT_APO)
        on = int(np.flatnonzero(r < bosses.GIANT_APO)[0])
        turns = range(max(on, 1), len(r) - 1)
        dips = [r[i] for i in turns if r[i] < mid and r[i] <= r[i - 1] and r[i] < r[i + 1]]
        peaks = [r[i] for i in turns if r[i] > mid and r[i] >= r[i - 1] and r[i] > r[i + 1]]
        self.assertGreaterEqual(len(dips), 3)
        self.assertGreaterEqual(len(peaks), 2)
        for dip in dips:
            self.assertAlmostEqual(dip, bosses.GIANT_PERI, delta=1.0)
        for peak in peaks:
            self.assertAlmostEqual(peak, bosses.GIANT_APO, delta=1.5)

    def test_the_tides_tear_its_armour_off_near_the_hole_as_free_rocks(self):
        w = sandbox()
        k = w.spawn_enemy(GIANT, 10.0, 0.0)              # deep in the hole's tides
        w.enemies.vel[k] = (0.0, float(gravity.circular_speed(10.0, w.rs, w.gm)))
        armour = bosses.GIANT_ARMOUR
        for _ in range(int(1.0 / DT)):
            w.step(Actions())
            armour = float(w.enemies.aux[k, 0])
            if armour < bosses.GIANT_ARMOUR:
                break
        # The step they come off in: a piece torn on the hole's side falls in soon after, unseen.
        self.assertLess(armour, bosses.GIANT_ARMOUR)
        torn = w.rocks.live()
        self.assertEqual(torn.size, int(bosses.GIANT_ARMOUR - armour))
        self.assertTrue(np.all(w.rocks.kind[torn] == ROCK_BIG))
        self.assertTrue(np.all(w.rocks.aux[torn, 0] < 0.0))             # FREE: no herd holds them
        self.assertTrue(np.all(debris.push(w.rocks, w.rs, w.gm)[torn] == 0.0))

    def test_far_from_both_holes_nothing_tears(self):
        w = sandbox()
        k = w.spawn_enemy(GIANT, 40.0, 0.0)
        w.enemies.vel[k] = (0.0, float(gravity.circular_speed(40.0, w.rs, w.gm)))
        for _ in range(int(1.0 / DT)):
            w.step(Actions())
        self.assertEqual(float(w.enemies.aux[k, 0]), bosses.GIANT_ARMOUR)
        self.assertEqual(w.rocks.count(), 0)

    def test_strain_builds_only_by_what_the_tide_is_over_tear_at(self):
        for r in (16.0, 25.0):                              # tides of 8.2 and 1.8 /s^2
            with self.subTest(r=r):
                w = sandbox()
                k = w.spawn_enemy(GIANT, r, 0.0)
                w.enemies.vel[k] = (0.0, float(gravity.circular_speed(r, w.rs, w.gm)))
                stretch = float(gravity.tide(np.array([[r, 0.0]]), w.rs, w.gm)[0][0])
                park(w)
                w.step(Actions())
                want = max(stretch - bosses.TEAR_AT, 0.0) * DT
                self.assertAlmostEqual(float(w.enemies.aux[k, 1]), want, delta=1e-3 * stretch * DT)

    def test_a_tear_takes_the_plate_nearest_the_tides_near_end_then_the_far_ends(self):
        """Facing the hole, plate 0 is on the hole's side and plate 5 on the far side."""
        w = sandbox()
        k = w.spawn_enemy(GIANT, 16.0, 0.0)
        w.enemies.vel[k] = (0.0, float(gravity.circular_speed(16.0, w.rs, w.gm)))
        plates = bosses.GIANT_PLATES
        for plate, side in ((0, -1.0), (5, 1.0)):
            w.enemies.aux[k, 1] = bosses.TEAR_STRAIN - 1e-9    # one step short of a tear
            before = set(w.rocks.live().tolist())
            park(w)
            w.step(Actions())
            plates &= ~(1 << plate)
            self.assertEqual(int(w.enemies.state[k]), plates)
            self.assertEqual(bin(plates).count("1"), int(w.enemies.aux[k, 0]))
            piece = [i for i in w.rocks.live().tolist() if i not in before]
            self.assertEqual(len(piece), 1)
            self.assertGreater(side * float(w.rocks.pos[piece[0], 0] - w.enemies.pos[k, 0]), 0.0)

    def test_a_free_rocks_fragments_are_free_too(self):
        w = sandbox()
        debris.tear(w.rocks, w.rng, [(30.0, 0.0, 0.0, 15.0, 1.5)])
        k = int(w.rocks.live()[0])
        debris.strike(w.rocks, [k], w.rng, math.inf)
        left = w.rocks.live()
        self.assertGreater(left.size, 0)
        self.assertTrue(np.all(w.rocks.aux[left, 0] < 0.0))


class Guards(unittest.TestCase):
    """Neither hole takes it while its core lives, even rammed (World's 10 u/s shove) at one from
    where its orbit comes closest to it."""

    def test_rammed_at_the_hole_from_its_lowest_periapsis_it_stays_out(self):
        low = bosses.GIANT_PERI_MIN
        half = math.sqrt(0.5)
        for name, kick in (("in", (-1.0, 0.0)), ("back", (0.0, -1.0)), ("in and back", (-half, -half))):
            with self.subTest(name):
                w = sandbox()
                k = giant_on_its_orbit(w, low, held=low)             # at (15, 0), going round toward +z
                w.enemies.vel[k] += np.array(kick) * RAM
                to_hole, _, taken = fly(w, k, 8.0)
                self.assertFalse(taken)
                self.assertGreater(min(to_hole), gravity.ISCO * RS)  # not even near the innermost stable orbit

    def test_rammed_at_the_companion_from_its_closest_it_stays_out(self):
        thrust = enemies.STATS[GIANT].thrust
        for lead in (-0.15, 0.0, 0.15):        # the companion just behind it, level with it, and just ahead
            with self.subTest(lead=lead):
                w = with_companion(sandbox(), lead)
                k = giant_on_its_orbit(w, bosses.GIANT_APO, held=bosses.GIANT_PERI_MIN)
                to_c = companion.place(w.companion, w.rs) - w.enemies.pos[k]
                w.enemies.vel[k] += to_c / np.hypot(*to_c) * RAM
                _, to_companion, taken = fly(w, k, 8.0)
                self.assertFalse(taken)
                s = w.second
                # Inside this the companion pulls harder than its engines can push.
                self.assertGreater(min(to_companion), s.rs + math.sqrt(s.share * w.gm / thrust))

    def test_its_engines_cancel_the_companions_pull(self):
        """Its orbit is the hole's alone: clear of the companion's guard it flies as it would with
        no companion there, though the companion pulls it at about 7 u/s^2."""
        ends = []
        for lead in (None, 0.56):              # no companion, then one 25 u ahead of it
            w = sandbox() if lead is None else with_companion(sandbox(), lead)
            k = giant_on_its_orbit(w, bosses.GIANT_APO)
            if lead is not None:
                p = w.enemies.pos[k:k + 1]
                pull = gravity.acceleration(p, w.rs, w.gm, w.second) - gravity.acceleration(p, w.rs, w.gm)
                self.assertGreater(float(np.hypot(*pull[0])), 6.0)
            fly(w, k, 1.0)
            self.assertEqual(float(w.enemies.aux[k, 0]), bosses.GIANT_ARMOUR)
            ends.append(w.enemies.pos[k].copy())
        self.assertLess(float(np.hypot(*(ends[1] - ends[0]))), 0.1)    # uncancelled, about 3 u apart


class Core(unittest.TestCase):
    def test_its_armour_lets_a_growing_share_of_each_hit_through(self):
        w = sandbox()
        k = w.spawn_enemy(GIANT, 40.0, 0.0)
        idx = np.array([k])
        self.assertAlmostEqual(float(bosses.giant_share(w.enemies, idx)[0]), bosses.GIANT_SHARE)
        w.enemies.aux[k, 0] = 0.5 * bosses.GIANT_ARMOUR
        half = bosses.GIANT_SHARE + (1.0 - bosses.GIANT_SHARE) * 0.5 ** bosses.GIANT_SHARE_POWER
        self.assertAlmostEqual(float(bosses.giant_share(w.enemies, idx)[0]), half)
        self.assertLess(half, 0.25)                    # half its plates gone, its core still mostly shielded
        w.enemies.aux[k, 0] = 0.0
        self.assertAlmostEqual(float(bosses.giant_share(w.enemies, idx)[0]), 1.0)
        damage = enemies.hit(w.enemies, np.array([k, k]), np.array([[80.0, 0.0], [80.0, 0.0]]), rs=w.rs)
        np.testing.assert_allclose(damage, 1.0)

    def test_each_hit_knocks_the_periapsis_it_holds_lower_down_to_a_floor(self):
        w = sandbox()
        k = w.spawn_enemy(GIANT, 40.0, 0.0)
        def shots(n: int, scale: float) -> None:
            bosses.hit(w.enemies, np.full(n, k), np.tile([80.0, 0.0], (n, 1)), scale, rs=w.rs)
        shots(10, 1.0)
        self.assertAlmostEqual(float(w.enemies.timer[k]), bosses.GIANT_PERI - 10 * bosses.GIANT_KNOCK)
        shots(2, 2.5)                                  # the upgrades' Boons.knockback
        self.assertAlmostEqual(float(w.enemies.timer[k]), bosses.GIANT_PERI - 15 * bosses.GIANT_KNOCK)
        shots(int((bosses.GIANT_PERI - bosses.GIANT_PERI_MIN) / bosses.GIANT_KNOCK) + 50, 1.0)
        self.assertEqual(float(w.enemies.timer[k]), bosses.GIANT_PERI_MIN)

    def test_a_shot_through_core_pays_its_score_after_the_beaten_banner_event(self):
        w = sandbox()
        k = w.spawn_enemy(GIANT, 40.0, 0.0)
        w.enemies.aux[k, 0] = 0.0                      # bare
        w.enemies.hp[k] = 1.0
        w.enemies.vel[k] = 0.0
        w.shots.spawn(1, pos=(40.0, -4.5), vel=(0.0, 80.0), radius=w.tuning.shot_radius, life=1.0)
        w.step(Actions())
        kinds = [(e.kind, e.value) for e in w.events if e.kind in ("boss", "kill")]
        self.assertEqual(kinds, [("boss", BOSS_FALLS), ("kill", GIANT)])
        self.assertFalse(w.enemies.alive[k])
        self.assertEqual([e.points for e in w.events if e.kind == "kill"], [enemies.STATS[GIANT].score])

    def test_an_armoured_core_takes_only_its_share(self):
        w = sandbox()
        k = w.spawn_enemy(GIANT, 40.0, 0.0)
        hp = float(w.enemies.hp[k])
        w.enemies.vel[k] = 0.0
        w.shots.spawn(1, pos=(40.0, -4.5), vel=(0.0, 80.0), radius=w.tuning.shot_radius, life=1.0)
        w.step(Actions())
        self.assertAlmostEqual(float(w.enemies.hp[k]), hp - bosses.GIANT_SHARE, places=12)

    def test_rocks_do_not_wear_a_bosses_core(self):
        w = sandbox()
        k = w.spawn_enemy(GIANT, 40.0, 0.0)
        hp = float(w.enemies.hp[k])
        w.enemies.vel[k] = 0.0
        debris.tear(w.rocks, w.rng, [(40.0, 0.0, 0.0, 0.0, 1.5)])
        w.rocks.age[w.rocks.live()] = debris.GRACE              # solid now
        w.step(Actions())
        self.assertIn("rock_break", [e.kind for e in w.events])  # it ran into the rock...
        self.assertEqual(float(w.enemies.hp[k]), hp)            # ...which cost its core nothing


class Fight(unittest.TestCase):
    def test_the_plain_autopilot_beats_it_and_it_is_never_swallowed(self):
        w = last_wave_of_sector_4(seed=1)
        events = []
        for _ in range(int(240.0 / DT)):
            w.step(autopilot(w))
            events += [(e.kind, int(e.value)) for e in w.events]
            if ("kill", GIANT) in events:
                break
        self.assertIn(("kill", GIANT), events)
        self.assertNotIn(("swallow", GIANT), events)
        self.assertEqual(w.deaths, 0)

    def test_shot_through_last_of_its_wave_its_banner_still_names_it(self):
        """The step after its kill clears wave 20 and moves the director on to 21, which has no
        boss. When both steps fall in one frame, the game reads the frame's events after that:
        named from the director, the banner read "THE BOSS FALLS" with the Orbiter's words."""
        w = last_wave_of_sector_4(seed=1)
        while not np.any(w.enemies.kind[w.enemies.live()] == GIANT):
            w.step(autopilot(w))
        for i in w.enemies.live():                       # the rest of its wave gone: it is the last
            if w.enemies.kind[i] != GIANT:
                w.enemies.kill(i)
        w.director._queue = []
        k = int(w.enemies.live()[0])
        w.enemies.aux[k, 0] = 0.0                        # bare, its core nearly through
        w.enemies.hp[k] = 0.5
        for _ in range(int(60.0 / DT)):
            w.step(autopilot(w))
            if not w.enemies.alive[k]:
                break
        self.assertFalse(w.enemies.alive[k])
        frame = list(w.events)                           # the kill's step and the next, as one frame
        w.step(autopilot(w))
        frame += w.events
        self.assertEqual(w.director.wave, 21)
        m = screens.Messages()
        m.feed(frame, w, w.time)
        self.assertIn(("THE GIANT BREAKS UP", "ITS CORE IS SHOT THROUGH"), [(b.text, b.sub) for b in m.banners])


class Shown(unittest.TestCase):
    def test_its_beaten_banner_says_how(self):
        w = World(seed=1, tuning=Tuning(start_sector=4))
        w.director.wave = 20
        m = screens.Messages()
        m.feed([Event("boss", 3.0, 4.0, float(BOSS_FALLS))], w, 1.0)
        self.assertEqual((m.banners[-1].text, m.banners[-1].sub), ("THE GIANT BREAKS UP", "ITS CORE IS SHOT THROUGH"))

    def test_its_beaten_banner_names_it_from_its_kill_though_its_wave_is_cleared(self):
        """World raises its fall, then its kill. Killed last of wave 20, the step after clears the
        wave and moves the director on to 21, which has no boss, often before the frame's events
        are read (Fight has the real steps)."""
        w = World(seed=1, tuning=Tuning(start_sector=4))
        w.director.wave = 21
        m = screens.Messages()
        m.feed([Event("boss", 3.0, 4.0, float(BOSS_FALLS)), Event("kill", 3.0, 4.0, float(GIANT), 4000),
                Event("wave_clear", 0.0, 0.0, 20.0, 500), Event("sector_clear", 0.0, 0.0, 4.0)], w, 1.0)
        self.assertEqual((m.banners[0].text, m.banners[0].sub), ("THE GIANT BREAKS UP", "ITS CORE IS SHOT THROUGH"))

    def test_in_the_sandbox_its_beaten_banner_names_it(self):
        """No waves run there, so the director's wave names no boss. A sandbox key (app.py) spawns
        between frames, and the next step clears those events unread, so the screens never see it
        come in: its banner comes from its kill, raised in one step with its fall."""
        w = sandbox()
        m = screens.Messages()
        k = w.spawn_enemy(GIANT, 40.0, 0.0)              # key 6, between frames
        w.events.clear()                                 # the next step's first act
        w._kill_enemy(k)                                 # its core shot through
        m.feed(w.events, w, 1.0)
        self.assertEqual((m.banners[0].text, m.banners[0].sub), ("THE GIANT BREAKS UP", "ITS CORE IS SHOT THROUGH"))

    def test_its_core_glows_brighter_as_it_is_bared(self):
        w = sandbox()
        k = w.spawn_enemy(GIANT, 40.0, 0.0)
        def core():
            rows = draw_bosses.over_rows(w, 1.0, 0.0)
            circles = rows[rows[:, 5] == scene.CIRCLE]
            return circles[np.argmin(circles[:, 2])]            # the hull's ellipses are bigger
        dim = core()
        w.enemies.aux[k, 0] = 0.0
        bright = core()
        self.assertGreater(float(bright[6:9].sum()), 3.0 * float(dim[6:9].sum()))
        self.assertGreater(float(bright[2]), float(dim[2]))

    def test_its_kill_sparks_are_its_plates_gold_not_its_dark_body(self):
        w = sandbox()
        fx = effects.Fx(1)
        fx.feed([Event("kill", 20.0, 0.0, float(GIANT), 4000)], w)
        rgb = fx.spark_rgb[fx.spark_alive]
        self.assertGreater(len(rgb), 0)
        want = np.array(effects.SPARK_LOOK[GIANT]) * effects.SPARK_GAIN
        np.testing.assert_allclose(rgb, np.broadcast_to(want, rgb.shape))
        self.assertGreater(float(rgb[:, 0].min()), 1.0)          # bright enough to read, as the others' are

    def test_its_torn_plates_keep_its_gold_and_the_belts_rocks_stay_umber(self):
        w = sandbox()
        debris.tear(w.rocks, np.random.default_rng(3), [(30.0, 0.0, 0.0, 0.0, 1.5)])
        w.rocks.spawn(1, pos=np.array([[-30.0, 0.0]]), radius=1.5, hp=debris.HP[ROCK_BIG], kind=ROCK_BIG,
                      aux=np.array([[34.0, 1.0]]))               # a rock of the belt, herded home to 34 u
        idx = w.rocks.live()
        w.rocks.age[idx] = 1.0                                   # faded in
        self.assertEqual((~debris.herded(w.rocks, idx)).tolist(), [True, False])
        rgb = draw_rocks.rows(w.rocks, 1.0, 0.0)[:, 6:9].astype(float)
        hue = rgb / rgb.max(axis=1, keepdims=True)
        gold = np.array(draw_bosses.PLATE_COLOUR) / max(draw_bosses.PLATE_COLOUR)
        np.testing.assert_allclose(hue[0], gold, rtol=1e-5)
        self.assertGreater(float(hue[1, 2]), 3.0 * float(gold[2]))     # umber: far less saturated

    def test_it_wears_a_plate_for_each_left_and_shows_its_core_through_each_gap(self):
        w = sandbox()
        k = w.spawn_enemy(GIANT, 40.0, 0.0)                  # too far out to tear: no streaks of pull
        def plates_and_seams() -> tuple[int, int]:
            rows = draw_bosses.over_rows(w, 1.0, 0.0)
            capsules = rows[rows[:, 5] == scene.CAPSULE]
            return int(np.sum(capsules[:, 9] == 1.0)), int(np.sum(capsules[:, 9] == 0.0))   # solid, light only
        self.assertEqual(plates_and_seams(), (bosses.GIANT_ARMOUR, 0))
        w.enemies.state[k] = bosses.GIANT_PLATES & ~0b1000110001
        w.enemies.aux[k, 0] = bosses.GIANT_ARMOUR - 4
        self.assertEqual(plates_and_seams(), (bosses.GIANT_ARMOUR - 4, 4))

    def test_the_plates_at_the_tides_ends_heat_as_the_next_tear_nears(self):
        w = sandbox()
        k = w.spawn_enemy(GIANT, 16.0, 0.0)                  # facing the hole: plates 0 and 5 on the tide's line
        def redness() -> np.ndarray:
            rows = draw_bosses.over_rows(w, 1.0, 0.0)
            plates = rows[(rows[:, 5] == scene.CAPSULE) & (rows[:, 9] == 1.0)]   # in plate order
            return plates[:, 6] / plates[:, 7]
        cool = redness()
        np.testing.assert_allclose(cool, cool[0])
        w.enemies.aux[k, 1] = 0.9 * bosses.TEAR_STRAIN
        hot = redness()
        self.assertEqual(set(np.argsort(hot)[-2:].tolist()), {0, 5})
        self.assertGreater(float(hot[[0, 5]].min()), 1.5 * float(cool[0]))
        np.testing.assert_allclose(np.delete(hot, [0, 5]), cool[0])

    def test_its_hull_is_drawn_stretched_along_the_tides_line(self):
        def hull(r: float) -> np.ndarray:
            w = sandbox()
            w.spawn_enemy(GIANT, r, 0.0)
            rows = draw_bosses.over_rows(w, 1.0, 0.0)
            ink = np.all(np.isclose(rows[:, 6:9], draw_bosses.HULL_INK), axis=1) & (rows[:, 5] == scene.CIRCLE)
            return rows[ink][0]
        near, far = hull(16.0), hull(40.0)
        self.assertGreater(near[2] / near[3], far[2] / far[3] + 0.2)    # longer along the line, narrower across
        self.assertAlmostEqual(abs(math.cos(float(near[4]))), 1.0, places=5)   # the line to the hole, here x

    def test_beneath_it_lie_the_rings_where_each_holes_tide_reaches_tear_at(self):
        w = with_companion(sandbox(), 1.0)
        self.assertEqual(len(draw_bosses.under_rows(w, 1.0, 0.0)), 0)    # no Giant, no rings
        w.spawn_enemy(GIANT, ARENA + 4.0, 0.0)
        rows = draw_bosses.under_rows(w, 1.0, 0.0)
        rings = rows[rows[:, 5] == scene.RING]
        c = companion.place(w.companion, w.rs)
        s = w.second
        round_hole = rings[np.hypot(rings[:, 0], rings[:, 1]) < 1e-6]
        round_companion = rings[np.hypot(rings[:, 0] - c[0], rings[:, 1] - c[1]) < 1e-3]
        self.assertGreater(len(round_hole), 0)
        self.assertGreater(len(round_companion), 0)
        reach = float(round_hole[0, 2])
        self.assertAlmostEqual(float(gravity.tide(np.array([[reach, 0.0]]), w.rs, w.gm)[0][0]), bosses.TEAR_AT,
                               places=4)
        reach_c = float(round_companion[0, 2])
        self.assertAlmostEqual(2.0 * s.share * w.gm / (reach_c - s.rs) ** 3, bosses.TEAR_AT, places=4)


if __name__ == "__main__":
    unittest.main()
