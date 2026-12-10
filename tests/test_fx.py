"""Checks the play-plane effects (render/fx.py): row layout, determinism, the world left
untouched, a paused frame, explosions that end, no trail across a respawn, and the busy-wave cap.

Run from the project folder:
    .venv\\Scripts\\python.exe -m unittest discover -s tests -p test_fx.py -v
"""
from __future__ import annotations

import pathlib
import sys
import unittest

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from infall.render import ships  # noqa: E402
from infall.render.fx import Fx  # noqa: E402
from infall.render.scene import CIRCLE, RING, STROKE  # noqa: E402
from infall.sim.kinds import BRUTE, DART, DRONE, GUNNER  # noqa: E402
from infall.sim.tuning import Tuning  # noqa: E402
from infall.sim.world import EVENT_KINDS, Event, World  # noqa: E402

DT = 1.0 / 60.0


def _world() -> World:
    return World(seed=4, tuning=Tuning(waves=False))


def _advance(fx: Fx, world: World, seconds: float, dt: float = DT) -> None:
    n = max(1, int(round(seconds / dt)))
    for _ in range(n):
        fx.update(world, dt, 1.0)


def _fly(fx: Fx, world: World, step: tuple[float, float], frames: int) -> None:
    move = np.array(step, dtype=float)
    for _ in range(frames):
        world.ship.prev_pos[0] = world.ship.pos[0]
        world.ship.pos[0] = world.ship.pos[0] + move
        fx.update(world, DT, 1.0)


class FxTest(unittest.TestCase):
    def assert_rows(self, got: np.ndarray) -> None:
        self.assertEqual(got.dtype, np.float32)
        self.assertEqual(got.ndim, 2)
        self.assertEqual(got.shape[1], 15)
        self.assertTrue(bool(np.isfinite(got).all()))

    def test_rows_are_float32_on_the_title_and_in_play(self):
        fx = Fx(1)
        world = _world()
        fx.update(world, DT, 1.0)
        for shown in (False, True):
            self.assert_rows(fx.under(world, 1.0, ships.DEFAULT, ship_shown=shown))
        self.assert_rows(fx.over(world, 1.0))
        fx.feed([Event("kill", 18.0, -6.0, float(DART), 150)], world)
        fx.update(world, DT, 0.5)
        self.assert_rows(fx.under(world, 0.5, ships.MANTA, ship_shown=True))
        over = fx.over(world, 0.5)
        self.assert_rows(over)
        self.assertGreater(len(over), 0)

    def test_every_event_kind_can_be_fed(self):
        fx = Fx(2)
        world = _world()
        events = []
        for kind in EVENT_KINDS:
            value = float(BRUTE) if kind in ("kill", "swallow") else 1.0
            events.append(Event(kind, 8.0, -3.0, value, 25))
        fx.feed(events, world)
        fx.update(world, DT, 1.0)
        self.assert_rows(fx.under(world, 1.0, ships.DEFAULT))
        self.assert_rows(fx.over(world, 1.0))

    def test_same_seed_matches_and_world_is_unchanged(self):
        def sequence(seed: int):
            fx = Fx(seed)
            world = _world()
            frames = []
            fx.feed([Event("kill", 14.0, 5.0, float(DRONE), 100),
                     Event("swallow", 2.0, -1.0, float(GUNNER), 200)], world)
            for _ in range(12):
                before = world.digest()
                fx.update(world, DT, 0.5)
                under = fx.under(world, 0.5, ships.HALO, ship_shown=True)
                over = fx.over(world, 0.5)
                after = world.digest()
                frames.append((before == after, under, over))
                world.ship.prev_pos[0] = world.ship.pos[0]
                world.ship.pos[0] = world.ship.pos[0] + np.array((0.25, -0.08))
            return frames

        one, two = sequence(11), sequence(11)
        self.assertTrue(all(ok for ok, _, _ in one))
        self.assertEqual(len(one), len(two))
        for (_, u1, o1), (_, u2, o2) in zip(one, two):
            np.testing.assert_array_equal(u1, u2)
            np.testing.assert_array_equal(o1, o2)
        other = sequence(12)
        self.assertFalse(np.array_equal(one[-1][1], other[-1][1]))

    def test_paused_frame_changes_nothing(self):
        fx = Fx(5)
        world = _world()
        world.ship.pos[0] = (12.0, 6.0)
        world.ship.prev_pos[0] = (12.0, 6.0)
        world.thrust[:] = (world.tuning.thrust, 0.0)
        fx.feed([Event("kill", 20.0, -4.0, float(BRUTE), 400)], world)
        _fly(fx, world, (0.2, 0.05), 10)
        under = fx.under(world, 1.0, ships.DEFAULT).copy()
        over = fx.over(world, 1.0).copy()
        self.assertGreater(len(over), 0)
        before = world.digest()
        fx.update(world, 0.0, 1.0)
        fx.update(world, 0.0, 0.25)
        self.assertEqual(before, world.digest())
        np.testing.assert_array_equal(fx.under(world, 1.0, ships.DEFAULT), under)
        np.testing.assert_array_equal(fx.over(world, 1.0), over)

    def test_explosions_die_out(self):
        fx = Fx(6)
        world = _world()
        fx.feed([Event("kill", 16.0, 9.0, float(GUNNER), 250),
                 Event("kill", -12.0, 4.0, float(BRUTE), 600)], world)
        fx.update(world, DT, 1.0)
        self.assertGreater(len(fx.over(world, 1.0)), 0)
        _advance(fx, world, 3.6, dt=0.05)
        self.assertEqual(len(fx.over(world, 1.0)), 0)

    def test_trail_does_not_span_a_respawn(self):
        fx = Fx(7)
        world = _world()
        world.ship.pos[0] = (10.0, 0.0)
        world.ship.prev_pos[0] = (10.0, 0.0)
        world.ship.angle[0] = 0.0
        world.ship.prev_angle[0] = 0.0
        world.thrust[:] = (world.tuning.thrust, 0.0)
        _fly(fx, world, (0.22, 0.05), 40)
        world.ship.alive[0] = False
        world.thrust[:] = 0.0
        _advance(fx, world, 0.1)
        world.ship.alive[0] = True
        world.ship.pos[0] = (-35.0, 28.0)
        world.ship.prev_pos[0] = (-35.0, 28.0)
        world.ship.angle[0] = 1.1
        world.ship.prev_angle[0] = 1.1
        world.thrust[:] = (0.0, world.tuning.boost_thrust)
        _fly(fx, world, (-0.08, 0.18), 30)
        got = fx.under(world, 1.0, ships.DEFAULT, ship_shown=True)
        caps = got[got[:, 5] == STROKE]
        self.assertGreater(len(caps), 0)
        ang = caps[:, 4]
        span = caps[:, 2]                   # a stroke's flat ends are at +-half length
        along = np.stack((np.cos(ang), np.sin(ang)), axis=1) * span[:, None]
        a, b = caps[:, 0:2] - along, caps[:, 0:2] + along
        length = np.hypot(b[:, 0] - a[:, 0], b[:, 1] - a[:, 1])
        self.assertLess(float(length.max()), 8.0)

        def near(pts: np.ndarray, x: float, z: float, radius: float) -> np.ndarray:
            return np.hypot(pts[:, 0] - x, pts[:, 1] - z) < radius

        self.assertTrue(bool(near(caps[:, 0:2], 18.0, 2.0, 12.0).any()))
        self.assertTrue(bool(near(caps[:, 0:2], -35.0, 28.0, 12.0).any()))
        spans = (near(a, 18.0, 2.0, 10.0) & near(b, -35.0, 28.0, 12.0)) | (
            near(b, 18.0, 2.0, 10.0) & near(a, -35.0, 28.0, 12.0))
        self.assertFalse(bool(spans.any()))

    def test_busy_wave_stays_under_2000_rows(self):
        fx = Fx(8)
        world = _world()
        world.thrust[:] = (world.tuning.boost_thrust, 0.0)
        _fly(fx, world, (0.3, -0.1), 20)
        kinds = (DRONE, DART, GUNNER, BRUTE)
        events = [Event("kill", -24.0 + (i % 8) * 6.0, -18.0 + (i // 8) * 7.0, float(kinds[i % 4]), 100)
                  for i in range(20)]
        fx.feed(events, world)
        fx.update(world, DT, 1.0)
        under = fx.under(world, 1.0, ships.CORSAIR)
        over = fx.over(world, 1.0)
        self.assert_rows(under)
        self.assert_rows(over)
        self.assertGreater(len(over), 400)
        self.assertLess(len(under) + len(over), 2000)

    def test_brute_shockwave_is_the_biggest(self):
        def radius(kind: int) -> float:
            fx = Fx(9)
            world = _world()
            fx.feed([Event("kill", 15.0, 4.0, float(kind), 1)], world)
            fx.update(world, 0.12, 1.0)
            rings = fx.over(world, 1.0)
            rings = rings[rings[:, 5] == RING]
            self.assertGreater(len(rings), 0)
            return float(rings[:, 2].max())

        brute = radius(BRUTE)
        self.assertGreater(brute, radius(DRONE))
        self.assertGreater(brute, radius(DART))
        self.assertGreater(brute, radius(GUNNER))

    def test_shockwaves_keep_a_tint_of_the_enemy(self):
        def colour(kind: int) -> np.ndarray:
            fx = Fx(3)
            world = _world()
            fx.feed([Event("kill", 12.0, -8.0, float(kind), 1)], world)
            fx.update(world, 0.08, 1.0)
            rings = fx.over(world, 1.0)
            rings = rings[rings[:, 5] == RING]
            return rings[0, 6:9]

        drone, dart, gunner = colour(DRONE), colour(DART), colour(GUNNER)
        self.assertGreater(float(drone[0]), float(drone[1]))
        self.assertGreater(float(gunner[1]), float(gunner[0]))
        self.assertGreater(float(dart[0]), float(dart[1]))
        self.assertGreater(float(dart[2]), float(dart[1]))

    def test_embers_cool_toward_deep_red(self):
        def embers(seconds: float) -> np.ndarray:
            fx = Fx(3)
            world = _world()
            fx.feed([Event("kill", 30.0, 10.0, float(BRUTE), 600)], world)
            _advance(fx, world, seconds)
            over = fx.over(world, 1.0)
            return over[over[:, 5] == CIRCLE][:, 6:9]

        early, late = embers(0.12), embers(2.0)
        self.assertGreater(len(early), 0)
        self.assertGreater(len(late), 0)
        self.assertGreater(float(early[:, 1].mean()), float(late[:, 1].mean()) * 3.0)
        self.assertGreater(float(late[:, 0].mean()), float(late[:, 1].mean()) * 5.0)

    def test_trail_uses_the_style_colour(self):
        fx = Fx(4)
        world = _world()
        style = ships.MANTA
        world.ship.pos[0] = (12.0, 8.0)
        world.ship.prev_pos[0] = (12.0, 8.0)
        world.thrust[:] = (0.0, world.tuning.boost_thrust)
        _fly(fx, world, (0.35, 0.12), 30)
        got = fx.under(world, 1.0, style, ship_shown=True)
        caps = got[got[:, 5] == STROKE]
        near = caps[np.hypot(caps[:, 0] - 16.0, caps[:, 1] - 10.0) < 18.0]
        self.assertGreater(len(near), 0)
        rgb = near[np.argmax(near[:, 6:9].max(axis=1)), 6:9]
        hue = rgb / rgb.max()
        trail = np.asarray(style.trail, dtype=np.float32)
        np.testing.assert_allclose(hue, trail / trail.max(), atol=0.05)

    def test_dust_is_faint_warm_near_the_hole_and_small(self):
        fx = Fx(1)
        world = _world()
        fx.update(world, DT, 1.0)
        under = fx.under(world, 1.0, ships.DEFAULT, ship_shown=False)
        dust = under[under[:, 5] == CIRCLE]
        edge = under[under[:, 5] == STROKE]
        self.assertGreater(len(dust), 60)
        self.assertGreater(len(edge), 0)
        self.assertLessEqual(float(dust[:, 6:9].max()), 0.15)
        self.assertLessEqual(float(edge[:, 6:9].max()), 0.15)
        self.assertTrue(bool((dust[:, 2] >= 0.04 - 1e-5).all()))
        self.assertTrue(bool((dust[:, 2] <= 0.12 + 1e-5).all()))
        radius = np.hypot(dust[:, 0], dust[:, 1])
        inner = dust[radius < 18.0, 6:9]
        outer = dust[radius > 46.0, 6:9]
        self.assertGreater(len(inner), 0)
        self.assertGreater(len(outer), 0)
        self.assertGreater(float(inner[:, 0].mean() / inner[:, 2].mean()),
                           float(outer[:, 0].mean() / outer[:, 2].mean()))

    def test_reset_drops_explosions_and_keeps_the_dust(self):
        fx = Fx(1)
        world = _world()
        fx.feed([Event("kill", 18.0, -5.0, float(BRUTE), 400)], world)
        fx.update(world, 0.2, 1.0)
        _fly(fx, world, (0.2, 0.0), 8)
        self.assertGreater(len(fx.over(world, 1.0)), 0)
        flown = fx.under(world, 1.0, ships.DEFAULT, ship_shown=True)
        flown_near = flown[np.hypot(flown[:, 0] - 0.8, flown[:, 1] - 40.0) < 8.0]
        self.assertTrue(bool((flown_near[:, 5] == STROKE).any()))
        dust = fx.under(world, 1.0, ships.DEFAULT, ship_shown=False).copy()
        fx.reset()
        np.testing.assert_array_equal(fx.under(world, 1.0, ships.DEFAULT, ship_shown=False), dust)
        self.assertEqual(len(fx.over(world, 1.0)), 0)
        # The ship has just flown a short way south of the hole; that trail must be gone.
        trail = fx.under(world, 1.0, ships.DEFAULT, ship_shown=True)
        near = trail[np.hypot(trail[:, 0] - 0.8, trail[:, 1] - 40.0) < 8.0]
        self.assertFalse(bool((near[:, 5] == STROKE).any()))


if __name__ == "__main__":
    unittest.main()
