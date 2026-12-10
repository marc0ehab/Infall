"""Checks the companion hole's gravity (phase 3, step 6a: sim/companion.py, gravity's Second and
their hooks in World and the autopilot): both pulls add up, either hole swallows, the companion
comes in when sector 4 opens and eases out when it is cleared, a new ship and the autopilot keep
clear of it, and without it nothing changes.

The numbers (its mass, its circle, its fades) are proposals; these tests check the rules.

Run from the project folder:
    .venv\\Scripts\\python.exe -m unittest tests.test_companion -v
"""
import math
import pathlib
import sys
import unittest

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from infall.render import scene  # noqa: E402
from infall.sim import companion, gravity, sectors  # noqa: E402
from infall.sim.actions import Actions  # noqa: E402
from infall.sim.autopilot import autopilot  # noqa: E402
from infall.sim.kinds import DRONE  # noqa: E402
from infall.sim.tuning import DT, Tuning  # noqa: E402
from infall.sim.world import World  # noqa: E402

RS, C = 2.5, 90.0
GM = gravity.gm_of(RS, C)


def second(x: float, z: float, share: float, rs: float | None = None) -> gravity.Second:
    rs_c = share * RS if rs is None else rs
    return gravity.Second(x=x, z=z, rs=rs_c, share=share, near=6.0 * rs_c, swallow=1.5 * rs_c)


def sector_4(seed: int = 1) -> World:
    """A run started at sector 4, stepped until the sector has opened."""
    w = World(seed=seed, tuning=Tuning(invincible=True, start_sector=4))
    for _ in range(int(30.0 / DT)):
        w.step(Actions())
        if any(e.kind == "sector_start" for e in w.events):
            return w
    raise AssertionError("sector 4 never opened")


class Pulls(unittest.TestCase):
    def test_the_second_pull_is_the_holes_rule_round_its_own_centre(self):
        pos = np.array([[30.0, 4.0], [41.0, -2.0], [-20.0, 13.0]])
        s = second(45.0, 0.0, 0.4)
        extra = gravity.acceleration(pos, RS, GM, s) - gravity.acceleration(pos, RS, GM)
        d = pos - (s.x, s.z)
        r = np.hypot(d[:, 0], d[:, 1])
        want = -d / r[:, None] * (s.share * GM / (r - s.rs) ** 2)[:, None]
        np.testing.assert_allclose(extra, want, rtol=1e-12)

    def test_two_equal_holes_cancel_halfway(self):
        s = second(40.0, 0.0, 1.0, rs=RS)
        a = gravity.acceleration(np.array([[20.0, 0.0]]), RS, GM, s)
        np.testing.assert_allclose(a, 0.0, atol=1e-12)

    def test_a_body_that_feels_less_gravity_feels_less_of_both(self):
        pos = np.array([[38.0, 3.0], [38.0, 3.0]])
        s = second(45.0, 0.0, 0.4)
        a = gravity.acceleration(pos, RS, np.array([GM, 0.25 * GM]), s)
        np.testing.assert_allclose(a[1], 0.25 * a[0], rtol=1e-12)

    def test_with_no_second_hole_nothing_changes(self):
        rng = np.random.default_rng(3)
        pos = rng.uniform(-50.0, 50.0, (64, 2))
        vel = rng.normal(0.0, 10.0, (64, 2))
        a = gravity.move(pos, vel, 0.0, DT, RS, GM, 6.0 * RS, 8, 1.5 * RS)
        b = gravity.move(pos, vel, 0.0, DT, RS, GM, 6.0 * RS, 8, 1.5 * RS, None)
        for x, y in zip(a, b):
            self.assertTrue(np.array_equal(x, y))


class Swallows(unittest.TestCase):
    def test_the_second_hole_swallows_inside_its_own_radius(self):
        s = second(45.0, 0.0, 0.4)
        pos = np.array([[45.0 + 0.9 * s.swallow, 0.0], [45.0 + 3.0 * s.swallow, 0.0], [20.0, 0.0]])
        _, _, swallowed = gravity.move(pos, np.zeros((3, 2)), 0.0, DT, RS, GM, 6.0 * RS, 8, 1.5 * RS, s)
        self.assertEqual(swallowed.tolist(), [True, False, False])

    def test_a_body_falling_at_it_stops_at_its_swallow_radius(self):
        """A fast body near the second hole takes the small steps and stops as soon as it is in,
        so it is never flung out through the companion's centre."""
        s = second(45.0, 0.0, 0.4)
        pos = np.array([[45.0 + s.near * 0.9, 0.0]])
        vel = np.array([[-300.0, 0.0]])
        for _ in range(20):
            pos, vel, swallowed = gravity.move(pos, vel, 0.0, DT, RS, GM, 6.0 * RS, 8, 1.5 * RS, s)
            if swallowed[0]:
                break
        self.assertTrue(swallowed[0])
        self.assertGreater(pos[0, 0], 45.0 - s.swallow)

    def test_an_enemy_lured_into_the_companion_pays_as_the_hole_does(self):
        w = sector_4()
        for _ in range(int(companion.FADE_IN / DT) + 2):
            w.step(Actions())
        c = companion.place(w.companion, w.rs)
        k = w.spawn_enemy(DRONE, float(c[0]) + 0.5, float(c[1]))
        w.enemies.pos[k] = c + (0.5, 0.0)
        w.step(Actions())
        swallows = [e for e in w.events if e.kind == "swallow"]
        self.assertEqual(len(swallows), 1)
        self.assertGreater(swallows[0].points, 0)
        self.assertFalse(w.enemies.alive[k])


class Comings(unittest.TestCase):
    def test_it_comes_in_with_sector_4_across_the_hole_from_the_ship(self):
        w = sector_4()
        self.assertIs(sectors.at(4), sectors.COMPANION)
        self.assertTrue(w.companion.on)
        ship = math.atan2(w.ship.pos[0, 1], w.ship.pos[0, 0])
        gap = (w.companion.angle - ship) % (2.0 * math.pi)
        self.assertAlmostEqual(gap, math.pi, delta=0.05)

    def test_it_eases_in_then_goes_round_at_the_circular_speed(self):
        state = companion.Companion()
        companion.start(state, 0.0)
        steps = int(companion.FADE_IN / DT)
        for _ in range(steps - 1):
            companion.update(state, DT, RS, GM)
        self.assertLess(state.strength, 1.0)
        companion.update(state, DT, RS, GM)
        companion.update(state, DT, RS, GM)
        self.assertEqual(state.strength, 1.0)
        r = companion.ORBIT * RS
        omega = float(gravity.circular_speed(r, RS, GM)) / r
        a0 = state.angle
        p0, v0 = companion.place(state, RS), companion.velocity(state, RS, GM)
        companion.update(state, DT, RS, GM)
        self.assertAlmostEqual((state.angle - a0) % (2.0 * math.pi), omega * DT, places=12)
        self.assertAlmostEqual(float(np.hypot(*p0)), r, places=9)
        chord = (companion.place(state, RS) - p0) / DT          # along the tangent halfway through the step
        np.testing.assert_allclose(chord, 0.5 * (v0 + companion.velocity(state, RS, GM)), rtol=1e-5)
        self.assertAlmostEqual(companion.size(state, RS), companion.MASS * RS)

    def test_it_eases_out_when_its_sector_is_cleared(self):
        state = companion.Companion(on=True, strength=1.0)
        companion.stop(state)
        self.assertTrue(companion.active(state))
        for _ in range(int(companion.FADE_OUT / DT) + 1):
            companion.update(state, DT, RS, GM)
        self.assertFalse(companion.active(state))
        self.assertIsNone(companion.second(state, RS, Tuning()))

    def test_sectors_1_to_3_never_see_it(self):
        w = World(seed=2, tuning=Tuning(invincible=True, start_sector=3))
        for _ in range(int(40.0 / DT)):
            w.step(autopilot(w))
            self.assertFalse(w.companion.on or companion.active(w.companion))
        self.assertIsNone(w.second)

    def test_a_new_ship_comes_in_across_the_hole_from_it(self):
        w = sector_4()
        for _ in range(int(companion.FADE_IN / DT) + 2):
            w.step(Actions())
        w.ship.kill(0)
        w.respawn_timer = 0.0
        w._respawn()
        ship = math.atan2(w.ship.pos[0, 1], w.ship.pos[0, 0])
        gap = (w.companion.angle - ship) % (2.0 * math.pi)
        self.assertAlmostEqual(gap, math.pi, places=9)
        self.assertAlmostEqual(float(np.hypot(*w.ship.pos[0])), w.tuning.respawn_radius, places=9)


class Pilot(unittest.TestCase):
    def test_with_it_away_the_pilot_is_unchanged(self):
        w = World(seed=4, tuning=Tuning(invincible=True))
        for _ in range(int(20.0 / DT)):
            a, b = autopilot(w), autopilot(w, companion=False)
            self.assertEqual(a, b)
            w.step(a)

    def test_the_pilot_backs_away_when_it_comes_close(self):
        w = sector_4()
        for _ in range(int(companion.FADE_IN / DT) + 2):
            w.step(Actions())
        c = companion.place(w.companion, w.rs)
        w.ship.pos[0] = c * (1.0 - 9.0 / np.hypot(*c))      # 9 u inside the companion, toward the hole
        w.ship.vel[0] = companion.velocity(w.companion, w.rs, w.gm)
        act = autopilot(w)
        away = (w.ship.pos[0] - c) / 9.0
        self.assertGreater(float(np.dot(act.move, away)), 0.9)
        self.assertTrue(act.boost)

    def test_the_pilot_keeps_clear_of_it_through_sector_4(self):
        w = sector_4(seed=1)
        closest = math.inf
        for _ in range(int(60.0 / DT)):
            w.step(autopilot(w))
            if w.player_alive and companion.active(w.companion):
                closest = min(closest, float(np.hypot(*(w.ship.pos[0] - companion.place(w.companion, w.rs)))))
        self.assertGreater(closest, 12.0)
        self.assertEqual(w.deaths, 0)


class Screens(unittest.TestCase):
    def test_its_tip_comes_once_when_its_sector_first_opens(self):
        from infall import screens
        from infall.sim.world import Event
        w = World(seed=1)
        m = screens.Messages()
        m.feed([Event("sector_start", 0.0, 0.0, 3)], w, 1.0)
        self.assertEqual(m.tips, [])
        m.feed([Event("sector_start", 0.0, 0.0, 4)], w, 2.0)
        m.feed([Event("sector_start", 0.0, 0.0, 8)], w, 3.0)          # endless's companion: no second tip
        self.assertEqual([(t.text, t.sub) for t in m.tips], [(screens.COMPANION_TIP, screens.COMPANION_TIP_SUB)])

    def test_its_tip_fits_the_screen(self):
        from infall import screens
        from infall.render import font
        for width, height in ((1920, 1080), (1680, 1050), (1280, 720)):
            s = height / 1080.0
            self.assertLessEqual(font.measure(screens.COMPANION_TIP, screens.TIP * s),
                                 width - 2.0 * screens.MARGIN * s)

    def test_a_swallow_by_it_pops_up_outside_its_own_shadow(self):
        from infall import screens
        from infall.sim.world import Event
        w = sector_4()
        for _ in range(int(companion.FADE_IN / DT) + 2):
            w.step(Actions())
        c = companion.place(w.companion, w.rs)
        m = screens.Messages()
        m.feed([Event("swallow", float(c[0]) + 0.6, float(c[1]), DRONE, 150)], w, 1.0)
        p = m.popups[0]
        self.assertAlmostEqual(math.hypot(p.x - c[0], p.z - c[1]), 5.0 * companion.size(w.companion, w.rs), places=6)
        m.feed([Event("swallow", 1.0, 2.0, DRONE, 150)], w, 1.0)       # the main hole's: as before
        p = m.popups[1]
        self.assertAlmostEqual(math.hypot(p.x, p.z), 5.0 * w.rs, places=6)


class Shown(unittest.TestCase):
    def test_the_picture_gets_its_place_blended_between_steps_and_its_size(self):
        w = sector_4()
        for _ in range(int(companion.FADE_IN / DT) + 2):
            w.step(Actions())
        x, z, size = scene.companion_at(w, 1.0)
        c = companion.place(w.companion, w.rs)
        self.assertAlmostEqual(x, float(c[0]), places=9)
        self.assertAlmostEqual(z, float(c[1]), places=9)
        self.assertAlmostEqual(size, companion.MASS * w.rs, places=9)
        hx, hz, _ = scene.companion_at(w, 0.5)            # half a step back along its way round
        speed = float(gravity.circular_speed(companion.ORBIT * w.rs, w.rs, w.gm))
        self.assertAlmostEqual(math.hypot(hx - x, hz - z), 0.5 * DT * speed, places=9)
        self.assertIsNone(scene.companion_at(World(seed=1), 1.0))

    def test_it_has_no_sprite_on_the_plane_the_shader_draws_it(self):
        w = sector_4()
        for _ in range(int(companion.FADE_IN / DT) + 2):
            w.step(Actions())
        x, z, size = scene.companion_at(w, 1.0)
        rows = scene.build(w, 1.0, 0.0)
        near = np.hypot(rows[:, 0] - x, rows[:, 1] - z) < 0.01
        self.assertFalse(bool(near.any()), "nothing is drawn on its centre")


if __name__ == "__main__":
    unittest.main()
