"""Checks the game world and the camera maths, without opening a window.

Run from the project folder:
    .venv\\Scripts\\python.exe -m unittest discover -s tests -v
"""
import math
import pathlib
import sys
import unittest

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from infall.input.bindings import to_actions  # noqa: E402
from infall.input.devices import RawInput  # noqa: E402
from infall.render.camera import CameraRig, fixed_view, pick  # noqa: E402
from infall.sim import waves  # noqa: E402
from infall.sim.actions import Actions  # noqa: E402
from infall.sim.autopilot import autopilot  # noqa: E402
from infall.sim.kinds import BRUTE, DRONE  # noqa: E402
from infall.sim.tuning import ARCADE, DT, NEWTONIAN, STEP_RATE, Tuning  # noqa: E402
from infall.sim.world import World  # noqa: E402


def scripted(t: float) -> Actions:
    """A busy pilot: circles, boosts now and then, fires all the time."""
    a = 0.7 * t
    return Actions(move=(math.cos(a), math.sin(a)), aim=(math.cos(3 * a), math.sin(3 * a)),
                   fire=True, boost=int(t) % 4 == 0)


def run(world: World, seconds: float, script=scripted) -> list:
    events = []
    for i in range(int(seconds * STEP_RATE)):
        world.step(script(i * DT))
        events += world.events
    return events


class Determinism(unittest.TestCase):
    def test_same_seed_and_inputs_give_the_same_game(self):
        a, b, c = World(seed=3), World(seed=3), World(seed=4)
        for w in (a, b, c):
            run(w, 15.0)
        self.assertEqual(a.digest(), b.digest())
        self.assertNotEqual(a.digest(), c.digest())


class Play(unittest.TestCase):
    def test_a_minute_of_play_stays_finite_and_things_happen(self):
        for rs in (1.0, 2.0):
            w = World(seed=11, tuning=Tuning(rs=rs))
            events = run(w, 60.0)
            kinds = {e.kind for e in events}
            for pool in w.pools:
                idx = pool.live()
                self.assertTrue(np.isfinite(pool.pos[idx]).all() and np.isfinite(pool.vel[idx]).all())
                self.assertTrue((np.hypot(*pool.pos[idx].T) >= w.swallow_radius).all())
            print(f"\n  r_s {rs:g}: wave {w.director.wave}, score {w.score}, kills {w.kills}, "
                  f"swallowed {w.swallowed}, deaths {w.deaths}, events {sorted(kinds)}")
            self.assertIn("shot", kinds)
            self.assertIn("spawn", kinds)
            self.assertGreater(w.kills + w.swallowed, 0)

    def test_diving_into_the_hole_swallows_the_ship(self):
        # From rest: a ship that is orbiting can't fall in by pushing straight at the hole,
        # because a push toward the centre doesn't change its angular momentum.
        w = World(seed=2, tuning=Tuning(flight=NEWTONIAN, waves=False))
        w.ship.vel[0] = (0.0, 0.0)

        def dive(t):
            p = w.ship.pos[0]
            return Actions(move=tuple(-p / max(np.hypot(*p), 1e-9)), boost=True)
        events = run(w, 6.0, dive)
        self.assertIn("player_swallowed", [e.kind for e in events])
        self.assertIn("respawn", [e.kind for e in events])

    def test_drones_that_follow_you_near_the_hole_fall_in(self):
        # Their engines are weaker than the pull inside about 16 r_s, so luring works.
        w = World(seed=5, tuning=Tuning(waves=False, gravity_scale=1.0))
        w.enemies.spawn(8, pos=np.array([[12.0 * math.cos(a), 12.0 * math.sin(a)] for a in np.linspace(0, 6, 8)]),
                        radius=1.1, hp=2.0, kind=DRONE)
        w.ship.pos[0] = (0.0, 9.0)      # bait, just inside them
        swallowed = 0
        for _ in range(int(3.0 * STEP_RATE)):
            w.step(Actions())
            swallowed = w.swallowed
        self.assertGreaterEqual(swallowed, 6)


class Runs(unittest.TestCase):
    """Waves, lives and score: how a run goes, whatever the enemies and waves look like inside."""

    def test_waves_arrive_and_the_hole_grows_between_them(self):
        w = World(seed=21, tuning=Tuning(invincible=True))
        events = []
        for _ in range(int(240 * STEP_RATE)):
            w.step(autopilot(w))
            events += [(e.kind, int(e.value)) for e in w.events if e.kind in ("wave_start", "wave_clear")]
            if w.director.wave == 3 and w.director.state == "fighting":
                break
        print(f"\n  wave 3 began at {w.time:.1f} s; score {w.score}, kills {w.kills}, swallowed {w.swallowed}, "
              f"r_s {w.rs:.2f}")
        self.assertEqual(events, [("wave_start", 1), ("wave_clear", 1), ("wave_start", 2), ("wave_clear", 2),
                                  ("wave_start", 3)])
        self.assertAlmostEqual(w.rs, w.tuning.rs * waves.hole_growth(3), places=9)

    def test_running_out_of_lives_ends_the_game(self):
        w = World(seed=2, tuning=Tuning(waves=False, lives=2, hull=1))
        kinds = []
        for _ in range(2):
            for _ in range(10 * STEP_RATE):                 # wait until the ship can be hurt
                if w.player_alive and w.invulnerable <= 0.0:
                    break
                w.step(Actions())
                kinds += [e.kind for e in w.events]
            w.enemies.spawn(1, pos=w.ship.pos[0], radius=1.1, hp=2.0, kind=DRONE)   # rammed
            w.step(Actions())
            kinds += [e.kind for e in w.events]
        self.assertEqual(kinds.count("player_died"), 2)
        self.assertIn("game_over", kinds)
        self.assertTrue(w.game_over)
        self.assertEqual(w.lives, 0)
        later = run(w, 5.0, lambda t: Actions())
        self.assertNotIn("respawn", [e.kind for e in later])
        self.assertFalse(w.player_alive)

    def test_points_give_extra_lives_and_a_hit_resets_the_multiplier(self):
        w = World(seed=3, tuning=Tuning(waves=False))
        lives = w.lives
        w._award(w.tuning.extra_life_every)
        self.assertEqual(w.lives, lives + 1)
        self.assertIn("extra_life", [e.kind for e in w.events])
        w.chain = 2 * w.tuning.chain_per_level
        self.assertEqual(w.multiplier, 3)
        w.invulnerable = 0.0
        w.enemies.spawn(1, pos=w.ship.pos[0], radius=1.1, hp=2.0, kind=DRONE)
        w.step(Actions())
        self.assertEqual(w.multiplier, 1)

    def test_the_players_shots_push_a_brute(self):
        def brute_speed_north(fire: bool) -> float:
            w = World(seed=4, tuning=Tuning(waves=False, gravity_scale=0.0, flight=NEWTONIAN))
            w.ship.pos[0], w.ship.vel[0] = (0.0, 30.0), (0.0, 0.0)
            w.invulnerable = 0.0
            k = w.spawn_enemy(BRUTE, 0.0, 10.0)
            w.enemies.vel[k] = (0.0, 0.0)
            for _ in range(int(0.6 * STEP_RATE)):
                w.step(Actions(aim=(0.0, -1.0), fire=fire))
            return -float(w.enemies.vel[k][1])
        pushed, left_alone = brute_speed_north(True), brute_speed_north(False)
        print(f"\n  brute's speed toward the north after 0.6 s: {pushed:.2f} u/s under fire, {left_alone:.2f} without")
        self.assertGreater(pushed - left_alone, 3.0)


class Axes(unittest.TestCase):
    """Up on the stick must be up on the screen, and a plane point must show where the camera says."""

    def test_north_up_camera_axes(self):
        v = fixed_view(0.0, 20.0, 80.0, 50.0)
        (rx, rz), (ux, uz) = v.ground_axes()
        self.assertAlmostEqual(rx, 1.0)
        self.assertAlmostEqual(rz, 0.0)
        self.assertAlmostEqual(ux, 0.0)
        self.assertAlmostEqual(uz, -1.0)                       # screen up = north = -z
        nx, ny = v.project(0.0, 10.0, 16 / 9)                  # 10 u north of the look-at point
        self.assertAlmostEqual(nx, 0.0, places=6)
        self.assertGreater(ny, 0.0)
        nx, ny = v.project(10.0, 20.0, 16 / 9)                 # 10 u east
        self.assertGreater(nx, 0.0)

    def test_pushing_up_moves_the_ship_up_the_screen(self):
        v = fixed_view(0.0, 30.0, 80.0, 50.0)
        right, up = v.ground_axes()
        w = World(seed=1, tuning=Tuning(gravity_scale=0.0, flight=NEWTONIAN, waves=False))
        w.ship.vel[0] = (0.0, 0.0)
        start = w.ship.pos[0].copy()
        act = to_actions(RawInput(move=(0.0, 1.0)), right, up, w.ship.pos[0], None)
        for _ in range(STEP_RATE):
            w.step(act)
        moved = w.ship.pos[0] - start
        print(f"\n  1 s of 'up' with gravity off moved the ship {moved.round(2)} (expected about (0, -22.5))")
        self.assertAlmostEqual(moved[0], 0.0, places=6)
        self.assertAlmostEqual(moved[1], -0.5 * w.tuning.thrust, delta=0.5)
        y0 = v.project(*start, 16 / 9)[1]
        y1 = v.project(*w.ship.pos[0], 16 / 9)[1]
        self.assertGreater(y1, y0)

    def test_picking_inverts_the_projection_when_the_lens_is_tiny(self):
        # With a tiny hole, light goes straight, so picking a projected point must give it back.
        v = fixed_view(5.0, 25.0, 80.0, 50.0)
        aspect = 16 / 9
        for x, z in ((0.0, 25.0), (30.0, 10.0), (-40.0, 45.0), (20.0, -30.0)):
            nx, ny = v.project(x, z, aspect)
            how, px, pz = pick(v, nx, ny, aspect, rs=1e-3)
            self.assertEqual(how, "lens")
            self.assertAlmostEqual(px, x, delta=1e-3)
            self.assertAlmostEqual(pz, z, delta=1e-3)

    def test_rig_tilts_lower_near_the_hole_but_not_below_its_floor(self):
        rig = CameraRig()
        rig.update((0.0, 50.0), (0.0, 0.0), 1.0, 1.0)
        far = rig.elevation
        for _ in range(200):
            rig.update((0.0, 4.0), (0.0, 0.0), 1.0, 1 / 60)
        self.assertAlmostEqual(far, rig.elev_far)
        self.assertAlmostEqual(rig.elevation, rig.elev_near, delta=0.5)


class FlightModels(unittest.TestCase):
    def test_arcade_drag_stops_the_ship_far_from_the_hole(self):
        w = World(seed=1, tuning=Tuning(gravity_scale=0.0, flight=ARCADE, waves=False))
        w.ship.vel[0] = (30.0, 0.0)
        for _ in range(3 * STEP_RATE):
            w.step(Actions())
        self.assertLess(np.hypot(*w.ship.vel[0]), 1.0)

    def test_orbital_assist_settles_into_a_circular_orbit(self):
        w = World(seed=1, tuning=Tuning(waves=False))
        w.ship.vel[0] = (0.0, 0.0)              # dropped from rest at r = 40
        for _ in range(8 * STEP_RATE):
            w.step(Actions())
        r = float(np.hypot(*w.ship.pos[0]))
        v = float(np.hypot(*w.ship.vel[0]))
        from infall.sim.gravity import circular_speed
        vc = float(circular_speed(r, w.rs, w.gm))
        print(f"\n  dropped at r = 40: after 8 s r = {r:.1f}, speed {v:.2f}, circular speed there {vc:.2f}")
        self.assertAlmostEqual(v / vc, 1.0, delta=0.05)


if __name__ == "__main__":
    unittest.main()
