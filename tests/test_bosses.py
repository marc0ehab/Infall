"""Checks the bosses (phase 3, step 4's seams: sim/bosses.py and its hooks): the Orbiter takes the
brutes' place on sector 2's last wave, comes in to hold its orbit, is knocked lower by hits and
climbs back, falls once it is below the innermost stable orbit, and is swallowed; and the
screens, sounds and effects know it.

The numbers are proposals; these tests check the rules, so the Orbiter's own work can tune them.

Run from the project folder:
    .venv\\Scripts\\python.exe -m unittest tests.test_bosses -v
"""
import math
import pathlib
import sys
import unittest

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from infall import screens  # noqa: E402
from infall.audio import cues  # noqa: E402
from infall.render import bosses as draw_bosses  # noqa: E402
from infall.render import fx, moments, scene  # noqa: E402
from infall.sim import bosses, enemies, gravity, sectors, waves  # noqa: E402
from infall.sim.actions import Actions  # noqa: E402
from infall.sim.autopilot import autopilot  # noqa: E402
from infall.sim.kinds import BOSS_ARRIVES, BOSS_FALLS, BOSS_KINDS, BRUTE, ORBITER  # noqa: E402
from infall.sim.tuning import DT, Tuning  # noqa: E402
from infall.sim.world import Event, World  # noqa: E402

ARENA = 60.0
RS_WAVE_10 = Tuning().rs * waves.hole_growth(10)     # the hole while sector 2's last wave is fought


def arena(seed: int = 1) -> tuple[World, int]:
    """A sandbox at the hole's size for wave 10, with an Orbiter brought in at the arena's edge."""
    w = World(seed=seed, tuning=Tuning(waves=False, invincible=True))
    w.set_rs(RS_WAVE_10)
    k = w.spawn_enemy(ORBITER, ARENA + 4.0, 0.0)
    return w, k


def settled() -> float:
    """Seconds for arena()'s Orbiter to come down to R0 and settle on its orbit: its descent at
    ARRIVE_SPEED, then 5 s (12 s at the stand-in's 6 u/s)."""
    return (ARENA + 4.0 - bosses.R0) / bosses.ARRIVE_SPEED + 5.0


def run(w: World, seconds: float, pilot=None) -> list[Event]:
    events = []
    for _ in range(int(seconds / DT)):
        w.step(pilot(w) if pilot else Actions())
        events += w.events
    return events


class Plan(unittest.TestCase):
    def test_sector_2_and_its_returns_close_on_the_orbiter(self):
        self.assertEqual(sectors.boss_of(10), ORBITER)
        self.assertEqual(sectors.boss_of(30), ORBITER)             # sector 6, the belt again in endless
        for wave in (5, 6, 9, 25):
            self.assertIsNone(sectors.boss_of(wave), f"wave {wave}")
        self.assertNotEqual(sectors.boss_of(15), ORBITER)         # sector 3's is the Shade (tests/test_shade.py)
        self.assertNotEqual(sectors.boss_of(20), ORBITER)         # sector 4's is the Giant (tests/test_giant.py)

    def test_the_boss_comes_last_and_alone_in_the_brutes_place(self):
        with_brutes = waves.plan_groups(10, np.random.default_rng(7), ARENA)
        with_boss = waves.plan_groups(10, np.random.default_rng(7), ARENA, boss=ORBITER)
        self.assertEqual(with_boss[-1].kind, ORBITER)
        self.assertEqual(len(with_boss[-1].orders), 1)
        self.assertFalse(any(o.kind == BRUTE for g in with_boss for _, o in g.orders))
        firsts = [g for g in with_brutes if g.kind != BRUTE]
        self.assertEqual([(g.kind, len(g.orders)) for g in with_boss[:-1]],
                         [(g.kind, len(g.orders)) for g in firsts])  # the rest of the wave as it was

    def test_the_director_sends_it_in_the_campaign_only(self):
        for campaign, want in ((True, {ORBITER}), (False, {BRUTE})):
            d = waves.Director(np.random.default_rng(3), ARENA, first_wave=10, campaign=campaign)
            kinds = set()
            for _ in range(int(120.0 / DT)):                       # long enough for every group to come
                kinds |= {o.kind for o in d.update(DT, 1)}
            self.assertEqual(kinds & {ORBITER, BRUTE}, want, f"campaign {campaign}")


class Flight(unittest.TestCase):
    def test_it_arrives_with_an_event_and_comes_in_to_hold_its_orbit(self):
        w, k = arena()
        self.assertEqual([(e.kind, e.value) for e in w.events[-2:]], [("spawn", ORBITER), ("boss", BOSS_ARRIVES)])
        self.assertGreater(w.enemies.aux[k, 0], bosses.R0)
        run(w, 25.0)
        self.assertTrue(w.enemies.alive[k])
        self.assertEqual(w.enemies.aux[k, 0], bosses.R0)
        r = float(gravity.radius(w.enemies.pos[k:k + 1])[0])
        self.assertAlmostEqual(r, bosses.R0, delta=1.0)
        self.assertEqual(w.enemies.state[k], bosses.ORBITER_HOLD)

    def test_shots_knock_its_orbit_lower_and_shove_it_inward_but_never_destroy_it(self):
        w, k = arena()
        run(w, settled())
        before, vel = w.enemies.aux[k, 0], w.enemies.vel[k].copy()
        enemies.hit(w.enemies, np.array([k, k]), np.array([[80.0, 0.0], [0.0, 80.0]]), rs=w.rs)
        self.assertAlmostEqual(w.enemies.aux[k, 0], before - 2 * bosses.KNOCK)
        # Up at R0 the engines still hold the circle, so a hit lowers the ring and does not kick.
        np.testing.assert_allclose(w.enemies.vel[k], vel, atol=1e-6)
        # Near the line the same hit kicks the body straight at the hole, not along the shot.
        # A repeated index kicks twice, and HEAVY SHOTS (scale 2) kicks twice as hard.
        self._on_orbit(w, k, bosses.FAIL_AT * w.rs + 0.20)
        vel = w.enemies.vel[k].copy()
        pos = w.enemies.pos[k]
        inward = -pos / math.hypot(pos[0], pos[1])
        enemies.hit(w.enemies, np.array([k, k]), np.array([[80.0, 0.0], [0.0, 80.0]]), rs=w.rs)
        knocked = float(w.enemies.aux[k, 0])
        grip = float(np.clip((knocked - bosses.FAIL_AT * w.rs) / bosses.FADE, 0.0, 1.0))
        np.testing.assert_allclose(w.enemies.vel[k], vel + inward * 2 * bosses.SHOVE * (1.0 - grip), atol=1e-6)
        vel = w.enemies.vel[k].copy()
        enemies.hit(w.enemies, np.array([k]), np.array([[80.0, 0.0]]), scale=2.0, rs=w.rs)
        knocked = float(w.enemies.aux[k, 0])
        grip = float(np.clip((knocked - bosses.FAIL_AT * w.rs) / bosses.FADE, 0.0, 1.0))
        np.testing.assert_allclose(w.enemies.vel[k], vel + inward * 2 * bosses.SHOVE * (1.0 - grip), atol=1e-6)
        p, v = w.enemies.pos[k], w.enemies.vel[k]
        w.shots.spawn(1, pos=p, vel=v, radius=w.tuning.shot_radius, life=1.0)
        w.step(Actions())
        self.assertIn("hit", [e.kind for e in w.events])
        self.assertNotIn("kill", [e.kind for e in w.events])
        self.assertTrue(w.enemies.alive[k])
        self.assertTrue(math.isinf(w.enemies.hp[k]))

    def test_its_hit_needs_the_holes_size_and_follows_the_one_it_is_given(self):
        # The shove depends on how near R* is to the line, 3 r_s of the hole the world passes in,
        # never on a size kept from another world.
        w, k = arena()
        run(w, 8.0)
        before = float(w.enemies.aux[k, 0])
        with self.assertRaises(ValueError):
            enemies.hit(w.enemies, np.array([k]), np.array([[80.0, 0.0]]))
        self.assertEqual(float(w.enemies.aux[k, 0]), before)        # refused before changing anything
        self._on_orbit(w, k, bosses.R0)
        vel = w.enemies.vel[k].copy()
        enemies.hit(w.enemies, np.array([k]), np.array([[80.0, 0.0]]), rs=w.rs)   # far above its line
        np.testing.assert_allclose(w.enemies.vel[k], vel, atol=1e-9)
        line_rs = (bosses.R0 - 2.0 * bosses.KNOCK) / bosses.FAIL_AT     # a hole whose line R* now meets
        enemies.hit(w.enemies, np.array([k]), np.array([[80.0, 0.0]]), rs=line_rs)
        shove = w.enemies.vel[k] - vel
        pos = w.enemies.pos[k]
        np.testing.assert_allclose(shove, -pos / math.hypot(pos[0], pos[1]) * bosses.SHOVE, atol=1e-9)

    def _on_orbit(self, w: World, k: int, radius_u: float) -> None:
        """Park it on a circular prograde orbit and hold R* there (no climbing during the check)."""
        speed = float(gravity.circular_speed(radius_u, w.rs, w.gm))
        w.enemies.pos[k] = (radius_u, 0.0)
        w.enemies.vel[k] = (0.0, speed)             # prograde at +x is +z
        w.enemies.aux[k] = (radius_u, bosses.REGAIN_DELAY)
        w.enemies.state[k] = bosses.ORBITER_HOLD

    def _inward_swing(self, radius_u: float) -> float:
        """How far one hit carries the body inside the orbit it is holding after that hit.

        The knock lowers R* by the same KNOCK at every height. What changes with height is the
        overshoot past that new ring, over the next second."""
        w, k = arena()
        run(w, 8.0)
        self._on_orbit(w, k, radius_u)
        enemies.hit(w.enemies, np.array([k]), np.array([[80.0, 0.0]]), rs=w.rs)
        orbit = float(w.enemies.aux[k, 0])
        lowest = radius_u
        for _ in range(int(1.0 / DT)):
            w.step(Actions())
            lowest = min(lowest, float(gravity.radius(w.enemies.pos[k:k + 1])[0]))
        self.assertEqual(w.enemies.state[k], bosses.ORBITER_HOLD)   # a swing, not the fall
        return orbit - lowest

    def test_the_same_hit_swings_a_low_orbit_further_than_a_high_one(self):
        # κ² peaks near 8 u and collapses in the last fraction of a unit above the line, which
        # is also where the engines let go. One shove there overshoots the ring by more than
        # the same shove at R0. The low orbit stays above the line after the knock.
        high = self._inward_swing(bosses.R0)
        low = self._inward_swing(bosses.FAIL_AT * RS_WAVE_10 + 0.20)
        self.assertGreater(low, high * 1.5)

    def test_a_hard_shove_inward_falls_before_the_hole_takes_it(self):
        # A ram is 10 u/s (world._collide) and can be repeated. Out at R0 the engines fly a single
        # ram off. A shove they cannot keep outside the swallow radius still raises the fall
        # while R* is well above the line, and the hole takes the body after that.
        w, k = arena()
        run(w, settled())
        self.assertGreater(w.enemies.aux[k, 0], bosses.FAIL_AT * w.rs + 5.0)
        pos = w.enemies.pos[k]
        inward = -pos / math.hypot(pos[0], pos[1])
        # One ram is 10 u/s (world._collide) and the engines can fly that off out at R0.
        # 120 u/s is a shove they cannot keep outside the swallow radius: the fall still comes first.
        w.enemies.vel[k] = w.enemies.vel[k] + inward * 120.0
        events = run(w, 6.0)
        fall_at = next(i for i, e in enumerate(events) if e.kind == "boss" and e.value == BOSS_FALLS)
        swallow_at = next(i for i, e in enumerate(events) if e.kind == "swallow" and int(e.value) == ORBITER)
        self.assertLess(fall_at, swallow_at)
        self.assertEqual(sum(1 for e in events if e.kind == "boss" and e.value == BOSS_FALLS), 1)

    def test_a_modest_shove_does_not_make_it_fall_while_its_orbit_is_safe(self):
        w, k = arena()
        run(w, settled())
        pos = w.enemies.pos[k]
        inward = -pos / math.hypot(pos[0], pos[1])
        w.enemies.vel[k] = w.enemies.vel[k] + inward * 8.0
        events = run(w, 4.0)
        self.assertTrue(w.enemies.alive[k])
        self.assertEqual(w.enemies.state[k], bosses.ORBITER_HOLD)
        self.assertFalse(any(e.kind == "boss" and e.value == BOSS_FALLS for e in events))

    def test_it_climbs_back_only_after_a_quiet_spell(self):
        w, k = arena()
        run(w, settled())
        enemies.hit(w.enemies, np.array([k] * 10), np.zeros((10, 2)) + (80.0, 0.0), rs=w.rs)
        low = w.enemies.aux[k, 0]
        run(w, bosses.REGAIN_DELAY - 0.1)
        self.assertAlmostEqual(w.enemies.aux[k, 0], low)
        run(w, 1.1)
        self.assertAlmostEqual(w.enemies.aux[k, 0], low + bosses.REGAIN * 1.0, delta=2.0 * bosses.REGAIN * DT)
        run(w, 20.0)
        self.assertEqual(w.enemies.aux[k, 0], bosses.R0)            # never above where it started

    def test_below_the_innermost_stable_orbit_it_falls_once_and_the_hole_takes_it(self):
        w, k = arena()
        run(w, settled())
        w.enemies.aux[k, 0] = bosses.FAIL_AT * w.rs - 0.01
        w.enemies.aux[k, 1] = bosses.REGAIN_DELAY
        events = run(w, 12.0)
        falls = [e for e in events if e.kind == "boss"]
        self.assertEqual([e.value for e in falls], [BOSS_FALLS])
        swallowed = [e for e in events if e.kind == "swallow"]
        self.assertEqual([int(e.value) for e in swallowed], [ORBITER])
        want = int(round(int(enemies.STATS[ORBITER].score * w.tuning.swallow_bonus) * 1 * w.tuning.score_scale))
        self.assertEqual(swallowed[0].points, want)
        self.assertFalse(w.enemies.alive.any())

    def test_it_fires_slugs_at_the_ship(self):
        w, k = arena()
        events = run(w, settled() + 3.0)
        self.assertIn("enemy_fire", [e.kind for e in events])

    def test_the_plain_autopilot_sinks_it(self):
        w, k = arena(seed=2)
        events = run(w, 120.0, autopilot)
        self.assertIn(ORBITER, [int(e.value) for e in events if e.kind == "swallow"],
                      f"still at R* {w.enemies.aux[k, 0]:.1f} u after 120 s")


class Shown(unittest.TestCase):
    def test_every_table_that_names_enemy_kinds_has_the_bosses(self):
        for kind in BOSS_KINDS:
            self.assertIn(kind, enemies.STATS)
            self.assertIn(kind, scene.ENEMY_LOOK)
            self.assertIn(kind, screens.KIND_COLOUR)
            self.assertIn(kind, screens.TIPS)
            self.assertIn(kind, fx.SHOCK_LOOK)
            self.assertIn(kind, fx.EMBER_COUNT)
            self.assertIn(kind, fx.SPARK_COUNT)
            self.assertIn(kind, moments.STRENGTH)
            self.assertIn(kind, cues.KILL_CUES)

    def test_the_boss_wave_banner_names_the_boss_in_the_campaign(self):
        for campaign, sub in ((True, "BOSS: THE ORBITER"), (False, "HEAVY WAVE")):
            w = World(seed=1, tuning=Tuning(campaign=campaign))
            m = screens.Messages()
            m.feed([Event("wave_start", 0.0, 0.0, 10.0)], w, 1.0)
            self.assertEqual((m.banners[-1].text, m.banners[-1].sub), ("WAVE 10", sub))

    def test_its_fall_has_a_banner(self):
        w = World(seed=1, tuning=Tuning(start_sector=2))
        w.director.wave = 10
        m = screens.Messages()
        m.feed([Event("boss", 3.0, 4.0, float(BOSS_FALLS))], w, 1.0)
        self.assertEqual(m.banners[-1].text, "THE ORBITER FALLS")
        m.feed([Event("boss", 3.0, 4.0, float(BOSS_ARRIVES))], w, 2.0)
        self.assertEqual(len(m.banners), 1)                        # its arrival has the new-kind tip instead

    def test_its_banner_names_it_when_its_wave_is_cleared_in_the_same_frame(self):
        """Rammed in near the hole, it can fall and be swallowed in one step, and the next step
        clears wave 10. With two steps a frame the director is then on wave 11, which has no boss,
        when the frame's events are read. The director brought it in, so the screens saw it come."""
        w = World(seed=1, tuning=Tuning(start_sector=2))
        m = screens.Messages()
        w.director.wave = 10
        m.feed([Event("spawn", 60.0, 0.0, float(ORBITER)), Event("boss", 60.0, 0.0, float(BOSS_ARRIVES))], w, 1.0)
        w.director.wave = 11
        m.feed([Event("boss", 3.0, 4.0, float(BOSS_FALLS)), Event("swallow", 3.0, 4.0, float(ORBITER), 1500),
                Event("wave_clear", 0.0, 0.0, 10.0, 500), Event("sector_clear", 0.0, 0.0, 2.0)], w, 40.0)
        self.assertIn(("THE ORBITER FALLS", "BELOW THE INNERMOST STABLE ORBIT"), [(b.text, b.sub) for b in m.banners])

    def test_its_orbit_and_the_line_to_knock_it_below_are_drawn_while_it_flies(self):
        w, k = arena()
        run(w, settled())
        rows = scene.build(w, 1.0, 0.0)
        rings = rows[(rows[:, 5] == scene.RING) & (rows[:, 0] == 0.0) & (rows[:, 1] == 0.0)]
        radii = sorted(float(r) for r in rings[:, 2])
        self.assertTrue(any(abs(r - w.enemies.aux[k, 0]) < 1e-4 for r in radii), radii)
        self.assertTrue(any(abs(r - bosses.FAIL_AT * w.rs) < 1e-4 for r in radii), radii)
        w.enemies.kill(k)
        rows = scene.build(w, 1.0, 0.0)
        self.assertFalse(((rows[:, 5] == scene.RING) & (rows[:, 0] == 0.0) & (rows[:, 1] == 0.0)).any())

    def test_its_engines_show_while_it_holds_and_go_out_as_it_falls(self):
        w, k = arena()
        run(w, settled())
        over = draw_bosses.over_rows(w, 1.0, 0.0)
        # Engine flames are the cyan capsules (green channel above red). The slug tick is magenta.
        engines = over[(over[:, 5] == scene.CAPSULE) & (over[:, 7] > over[:, 6] + 0.05)]
        self.assertGreaterEqual(len(engines), 3)
        w.enemies.aux[k, 0] = bosses.FAIL_AT * w.rs - 0.05
        w.enemies.aux[k, 1] = bosses.REGAIN_DELAY
        run(w, 0.1)
        self.assertEqual(w.enemies.state[k], bosses.ORBITER_FALL)
        over = draw_bosses.over_rows(w, 1.0, 0.2)
        engines = over[(over[:, 5] == scene.CAPSULE) & (over[:, 7] > over[:, 6] + 0.05)]
        self.assertEqual(len(engines), 0)
        # The fall is a gold streak (red above green) aimed at the hole.
        streaks = over[(over[:, 5] == scene.CAPSULE) & (over[:, 6] > over[:, 7] + 0.05)]
        self.assertGreaterEqual(len(streaks), 1)


if __name__ == "__main__":
    unittest.main()
