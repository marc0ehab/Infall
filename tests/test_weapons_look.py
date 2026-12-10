"""Checks the second weapons' look (phase 4, step 1b; docs/briefs/weapons.md, Part C): the shock
wave's uniforms and its shader slot, the pulse's ring, the lance's light, the meter's moments and
the weapon and improvement cards' drawings. No window: the rows and the uniforms are plain numpy.

Run from the project folder:
    .venv\\Scripts\\python.exe -m unittest tests.test_weapons_look -v
"""
import math
import pathlib
import re
import sys
import unittest

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from infall import screens  # noqa: E402
from infall.render import beam as beam_look  # noqa: E402
from infall.render import hud, moments, scene  # noqa: E402
from infall.render import weapons as look  # noqa: E402
from infall.sim import lance, pulse, upgrades, weapons  # noqa: E402
from infall.sim.actions import Actions  # noqa: E402
from infall.sim.kinds import WEAPON_LANCE, WEAPON_PULSE  # noqa: E402
from infall.sim.tuning import DT, Tuning  # noqa: E402
from infall.sim.world import Event, World  # noqa: E402

PULSE, LANCE = weapons.PULSE, weapons.LANCE
SIZES = ((1920, 1080), (1680, 1050), (1280, 720), (2560, 1440))
SHADER = pathlib.Path(moments.__file__).resolve().parent / "shaders" / "blackhole.frag"
OFF = {"uShock": moments.SHOCK_OFF, "uShockPush": 0.0}


def armed(weapon: str | None, **tuning) -> World:
    """The sandbox (no waves), the ship invincible, starting with this weapon (or none)."""
    return World(seed=1, tuning=Tuning(waves=False, invincible=True, weapon=weapon, **tuning))


def give(world: World, key: str) -> None:
    world.offers = (key,)
    world.step(Actions(pick=0))


def shock_of(u: dict) -> dict:
    return {name: u[name] for name in OFF}


class TheShockWave(unittest.TestCase):
    def burst(self, world: World, m: moments.Moments, now: float) -> None:
        """One step with the weapon's button down, fed to the moments as the game feeds a frame."""
        world.step(Actions(weapon=True))
        m.feed(list(world.events), now, world)
        world.step(Actions())

    def test_off_with_no_pulse_live(self):
        self.assertEqual(shock_of(moments.quiet()), OFF)
        w, m = armed(PULSE), moments.Moments()
        for n in range(30):                                             # armed, nothing pressed
            w.step(Actions())
            m.feed(list(w.events), n / 60.0, w)
            self.assertEqual(m.uniforms(n / 60.0, w.rs), moments.quiet())
        self.assertEqual(m.uniforms(10.0), moments.quiet())

    def test_on_while_a_pulse_is_live_centred_on_pulse_at(self):
        for rs in (1.0, 2.5):
            w, m = armed(PULSE), moments.Moments()
            w.ship.pos[0] = (12.0, -31.0)
            self.burst(w, m, 5.0)
            x, z, _ = w.pulse_at
            self.assertAlmostEqual(x, 12.0, delta=0.5)
            for age in (0.02, 0.1, 0.25, 0.4, look.RING_TIME - 0.01):
                u = m.uniforms(5.0 + age, rs)
                cx, cz, front, width = u["uShock"]
                self.assertAlmostEqual(cx, x / rs)                      # in r_s, as the shader measures
                self.assertAlmostEqual(cz, z / rs)
                self.assertAlmostEqual(front, look.ring_radius(age, pulse.REACH) / rs)     # where the ring is
                self.assertAlmostEqual(width, moments.SHOCK_WIDTH / rs)
                self.assertGreater(u["uShockPush"], 0.0)
                self.assertAlmostEqual(u["uShockPush"], moments.SHOCK_PUSH * moments.shock_strength(age) / rs)
                self.assertEqual({k: v for k, v in u.items() if k not in OFF},
                                 {k: v for k, v in moments.quiet().items() if k not in OFF})   # and nothing else
            for now in (4.9, 5.0, 5.0 + look.RING_TIME, 5.0 + look.RING_TIME + 0.3, 60.0):
                self.assertEqual(shock_of(m.uniforms(now, rs)), OFF, now)

    def test_it_rises_fast_and_is_gone_as_the_ring_ends(self):
        s = moments.shock_strength
        self.assertEqual((s(-0.1), s(0.0), s(look.RING_TIME), s(look.RING_TIME + 1.0)), (0.0, 0.0, 0.0, 0.0))
        peak = max(s(look.RING_TIME * k / 200) for k in range(201))
        self.assertGreater(peak, 0.75)
        self.assertLessEqual(peak, 1.0)
        self.assertGreater(s(moments.SHOCK_RISE * look.RING_TIME), 0.9 * peak)      # up within its rise
        self.assertLess(s(0.98 * look.RING_TIME), 0.01)                             # no drop in the last frame

    def test_the_wider_pulse_carries_its_front_farther(self):
        w, m = armed(PULSE), moments.Moments()
        give(w, "pulse_reach")
        self.burst(w, m, 0.0)
        age = 0.8 * look.RING_TIME
        self.assertAlmostEqual(m.uniforms(age)["uShock"][2], look.ring_radius(age, 1.3 * pulse.REACH))
        self.assertAlmostEqual(m.pulse[3], 1.3 * pulse.REACH)

    def test_a_second_pulse_takes_the_slot(self):
        w, m = armed(PULSE), moments.Moments()
        self.burst(w, m, 1.0)
        w.ship.pos[0] = (-20.0, 8.0)
        self.burst(w, m, 1.2)
        u = m.uniforms(1.3)
        self.assertAlmostEqual(u["uShock"][0], w.pulse_at[0])
        self.assertAlmostEqual(u["uShock"][2], look.ring_radius(0.1, pulse.REACH))

    def test_only_a_pulse_starts_one(self):
        w, m = armed(LANCE), moments.Moments()
        w.step(Actions(weapon=True, aim=(1.0, 0.0)))
        self.assertIn(WEAPON_LANCE, [int(e.value) for e in w.events if e.kind == "weapon"])
        m.feed(list(w.events), 0.0, w)
        self.assertEqual(m.uniforms(0.1), moments.quiet())
        m.feed([Event("weapon", 1.0, 2.0, float(WEAPON_PULSE))], 0.0)   # without the world it can't tell its reach
        self.assertEqual(m.uniforms(0.1), moments.quiet())
        m.feed([Event("weapon", 1.0, 2.0, float(WEAPON_PULSE))], 0.0, armed(PULSE))     # nor without a burst in it
        self.assertEqual(m.uniforms(0.1), moments.quiet())

    def test_a_reset_or_a_new_weapon_forgets_it(self):
        w, m = armed(PULSE), moments.Moments()
        self.burst(w, m, 0.0)
        self.assertGreater(m.uniforms(0.1)["uShockPush"], 0.0)
        m.reset()
        self.assertEqual(m.uniforms(0.1), moments.quiet())
        self.burst(w, m, 1.0)
        w.give_weapon(LANCE)                                            # World.pulse_at is None again
        m.feed([], 1.05, w)
        self.assertEqual(m.uniforms(1.1), moments.quiet())

    def test_the_pure_helper_is_what_the_moments_give(self):
        w, m = armed(PULSE), moments.Moments()
        self.burst(w, m, 2.0)
        x, z, _ = w.pulse_at
        self.assertEqual(shock_of(m.uniforms(2.2, 1.7)), moments.shock(x, z, 2.2 - 2.0, pulse.REACH, 1.7))
        self.assertEqual(moments.shock(x, z, -0.1, pulse.REACH), OFF)
        self.assertEqual(moments.shock(x, z, look.RING_TIME, pulse.REACH), OFF)

    def test_the_plane_is_never_looked_up_backwards(self):
        """The lookup's distance from the burst, dist - push, must grow with dist everywhere, for
        every front the ring passes through, or the picture would fold over itself."""
        dist = np.linspace(0.0, 40.0, 8001)
        steepest = 0.0
        for reach in (pulse.REACH, 1.3 * pulse.REACH):
            for k in range(1, 100):
                age = look.RING_TIME * k / 100
                front, push = look.ring_radius(age, reach), moments.SHOCK_PUSH * moments.shock_strength(age)
                seen = dist - np.array([moments.shock_push(float(d), front, push) for d in dist])
                self.assertTrue((np.diff(seen) > 0.0).all(), age)
                self.assertGreaterEqual(float(seen.min()), 0.0)
                steepest = max(steepest, float(1.0 - np.diff(seen).min() / (dist[1] - dist[0])))
        self.assertLess(steepest, 0.9)
        self.assertLessEqual(moments.SHOCK_PUSH / moments.SHOCK_WIDTH, 0.7)         # the shader's note
        self.assertEqual(moments.shock_push(0.0, 3.0, 1.0), 0.0)                     # nothing at the ship itself
        self.assertAlmostEqual(moments.shock_push(6.0, 6.0, 1.0), 1.0)              # all of it at the front


class TheShaderSlot(unittest.TestCase):
    def setUp(self):
        self.text = SHADER.read_text(encoding="utf-8")

    def test_one_switch_and_its_constants_agree(self):
        self.assertEqual(self.text.count("#define SHOCK 1"), 1)         # tools/check_companion.py swaps it for 0
        found = re.search(r"const float SHOCK_CORE = ([\d.]+);", self.text)
        self.assertIsNotNone(found)
        self.assertEqual(float(found.group(1)), moments.SHOCK_CORE)
        self.assertIn("smoothstep(0.0, SHOCK_CORE * uShock.w, rho)", self.text)
        self.assertIn("exp(-0.5 * d * d)", self.text)

    def test_all_of_it_sits_inside_the_switch(self):
        """With SHOCK 0 the shader must be the one it was: outside the #if SHOCK blocks no line of
        code names the shock wave."""
        outside, depth = [], 0
        stack = []
        for line in self.text.splitlines():
            stripped = line.strip()
            if stripped.startswith("#if"):
                stack.append(stripped == "#if SHOCK")
                depth += stack[-1]
                continue
            if stripped.startswith("#endif"):
                depth -= stack.pop()
                continue
            if depth == 0 and stripped != "#define SHOCK 1":
                outside.append(line.split("//")[0])
        code = "\n".join(outside)
        self.assertNotRegex(code, r"(?i)shock")
        self.assertGreaterEqual(self.text.count("#if SHOCK"), 3)
        self.assertEqual(self.text.count("if (uShockPush > 0.0)"), 2)   # each use is switched off by the uniform


class TheRing(unittest.TestCase):
    def test_the_front_runs_out_to_the_reach(self):
        r = look.ring_radius
        self.assertEqual((r(-1.0, 9.0), r(0.0, 9.0)), (0.0, 0.0))
        self.assertAlmostEqual(r(look.RING_TIME, 9.0), 9.0)
        self.assertAlmostEqual(r(look.RING_TIME + 5.0, 9.0), 9.0)
        radii = [r(look.RING_TIME * k / 50, 9.0) for k in range(51)]
        self.assertTrue(all(b > a for a, b in zip(radii, radii[1:])))
        self.assertGreater(radii[25], 0.7 * 9.0)                        # out fast, then slowing

    def test_the_ring_grows_from_pulse_at_to_the_pulses_reach(self):
        for card, factor in ((None, 1.0), ("pulse_reach", 1.3)):
            w = armed(PULSE)
            if card:
                give(w, card)
            w.step(Actions(weapon=True))
            x, z, at = w.pulse_at
            reach = pulse.reach(w.boons)
            self.assertAlmostEqual(reach, factor * pulse.REACH)
            last = 0.0
            for k in range(1, 40):
                rows = look.rows(w, 1.0, at + look.RING_TIME * k / 40)
                ring = rows[1]                                          # the wake, then the ring
                self.assertEqual(int(ring[5]), scene.RING)
                np.testing.assert_allclose(ring[0:2], (x, z), atol=1e-5)
                np.testing.assert_allclose(rows[0, 0:2], (x, z), atol=1e-5)
                self.assertLess(float(rows[0, 2]), float(ring[2]))      # the wake stays inside it
                self.assertGreaterEqual(float(ring[2]), last)
                last = float(ring[2])
                self.assertEqual(float(ring[9]), 0.0)                   # light only
            end = look.rows(w, 1.0, at + look.RING_TIME - 1e-4)[1]
            self.assertAlmostEqual(float(end[2]), reach, delta=0.01)    # it reaches the reach...
            self.assertLess(float(end[6:9].max()), 0.01)                # ...as it goes dark

    def test_it_is_the_ships_colour_and_starts_with_a_flash(self):
        rows = look.pulse_rows(3.0, 4.0, 0.02, 9.0)
        self.assertEqual(len(rows), 3)
        ship = np.array(scene.SHIP_COLOUR)
        for row in rows:
            np.testing.assert_allclose(row[6:9] / row[6:9].max(), ship / ship.max(), rtol=1e-5)
        self.assertEqual(int(rows[2, 5]), scene.CIRCLE)
        np.testing.assert_allclose(rows[2, 0:2], (3.0, 4.0))
        self.assertEqual(len(look.pulse_rows(3.0, 4.0, look.BURST[3] * look.RING_TIME + 0.01, 9.0)), 2)
        self.assertEqual(len(look.pulse_rows(3.0, 4.0, -0.01, 9.0)), 0)
        self.assertEqual(len(look.pulse_rows(3.0, 4.0, look.RING_TIME, 9.0)), 0)


def gap_to_path(points: np.ndarray, path: np.ndarray) -> np.ndarray:
    """Each point's distance to the nearest piece of a polyline."""
    a, d = path[:-1], path[1:] - path[:-1]
    w = points[:, None, :] - a[None]
    t = np.clip((w * d[None]).sum(axis=2) / np.maximum((d * d).sum(axis=1), 1e-12), 0.0, 1.0)
    return np.hypot(*np.moveaxis(w - t[:, :, None] * d[None], 2, 0)).min(axis=1)


def bent_path() -> np.ndarray:
    """A path as the true lance's will be: many points, straight, then round a bend, then straight."""
    turn = np.radians(np.linspace(200.0, 340.0, 60))
    bend = np.stack([6.0 * np.cos(turn), 6.0 * np.sin(turn)], axis=1)
    return np.concatenate([[bend[0] + (-9.0, 22.0)], bend, [bend[-1] + (11.0, 27.0)]])


class TheLance(unittest.TestCase):
    def strokes(self, rows: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """The body's pieces and the core's (the ribbons are the stroke rows, the body's first)."""
        ribbon = rows[rows[:, 5] == scene.STROKE]
        self.assertEqual(len(ribbon) % 2, 0)
        half = len(ribbon) // 2
        np.testing.assert_array_equal(rows[:len(ribbon)], ribbon)       # the ribbons come first, under the rest
        return ribbon[:half], ribbon[half:]

    def ends(self, layer: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        along = np.stack([np.cos(layer[:, 4]), np.sin(layer[:, 4])], axis=1) * layer[:, 2:3]
        return layer[:, 0:2] - along, layer[:, 0:2] + along

    def test_the_rows_follow_lance_points(self):
        for path in (bent_path(), np.array([[0.0, 40.0], [55.0, 24.0]]), np.array([[3.0, 3.0], [3.5, 3.2]])):
            rows = look.lance_rows(path, lance.ENDS, lance.TIME, 0.0)
            body, core = self.strokes(rows)
            length = float(np.hypot(*np.diff(path, axis=0).T).sum())
            for layer in (body, core):
                a, b = self.ends(layer)
                np.testing.assert_allclose(a[0], path[0], atol=1e-4)                # from the nose...
                np.testing.assert_allclose(b[-1], path[-1], atol=1e-4)              # ...to its end...
                np.testing.assert_allclose(a[1:], b[:-1], atol=1e-4)                # ...with no gap
                self.assertLess(float(gap_to_path(np.concatenate([a, b]).astype(float), path).max()), 1e-4)
                self.assertAlmostEqual(float(2.0 * layer[:, 2].sum()), length, delta=1e-3 * length + 1e-4)
                self.assertLessEqual(float(2.0 * layer[:, 2].max()), look.LANCE_PIECE + 1e-4)
                self.assertTrue((layer[:, 9] == 0.0).all())                         # light only
                self.assertTrue((layer[:, 11] > 0.0).all())                         # scene.ribbon needs a halo
            a, _ = self.ends(core)                                                  # every point of the path is kept
            self.assertLess(float(gap_to_path(path, np.concatenate([a, path[-1:]]).astype(float)).max()), 1e-4)

    def test_a_bright_core_over_a_dim_body(self):
        body, core = self.strokes(look.lance_rows(bent_path(), lance.FALLS, 0.5 * lance.TIME, 0.0))
        self.assertEqual(len(body), len(core))
        np.testing.assert_array_equal(body[:, [0, 1, 2, 4]], core[:, [0, 1, 2, 4]])
        self.assertTrue((core[:, 3] < 0.5 * body[:, 3]).all())
        self.assertTrue((core[:, 6:9].min(axis=1) > body[:, 6:9].max(axis=1)).all())
        np.testing.assert_allclose(core[0, 6:9], look.LANCE_CORE, rtol=1e-5)
        np.testing.assert_allclose(body[0, 6:9], look.LANCE_BODY, rtol=1e-5)

    def test_its_colour_is_its_own(self):
        """Gold round a white-hot core: the pulsar's rays and the ship's shots and ring are bluer
        than they are red, and the lance's body is the other way round by far."""
        r, g, b = look.LANCE_BODY
        self.assertGreater(r, 3.0 * b)
        self.assertGreater(r, g)
        for other in (beam_look.BEAM_COLOUR, beam_look.WARN_COLOUR, scene.SHOT_COLOUR, scene.SHIP_COLOUR):
            self.assertGreater(other[2], other[0])
        self.assertGreater(min(look.LANCE_CORE), max(look.LANCE_BODY))
        self.assertGreater(look.LANCE_CORE[0], look.LANCE_CORE[2])                  # and its core leans warm

    def test_it_fades_where_it_ends(self):
        for path in (bent_path(), np.array([[0.0, 40.0], [55.0, 24.0]])):
            for layer in self.strokes(look.lance_rows(path, lance.ENDS, 0.6 * lance.TIME, 0.0)):
                bright = layer[:, 6:9].max(axis=1)
                n = len(bright)
                self.assertTrue((np.diff(bright) <= 1e-6).all())                    # never brighter farther on
                self.assertTrue((bright[:int(0.6 * n)] == bright[0]).all())         # whole for most of its length
                self.assertLess(float(bright[-1]), 0.12 * float(bright[0]))         # and all but dark at the end
                self.assertLess(float(layer[-1, 10]), 0.12 * float(layer[0, 10]))   # its halo with it
            self.assertFalse((look.lance_rows(path, lance.ENDS, 0.6 * lance.TIME, 0.0)[:, 5] == scene.RING).any())

    def test_a_flare_only_where_it_falls_in(self):
        path = bent_path()
        ends = look.lance_rows(path, lance.ENDS, 0.6 * lance.TIME, 0.0)
        for status in (lance.FALLS, "falls into the companion"):                    # any status but ENDS
            falls = look.lance_rows(path, status, 0.6 * lance.TIME, 0.0)
            self.assertEqual(len(falls), len(ends) + 2)
            heart, ring = falls[-2], falls[-1]
            self.assertEqual((int(heart[5]), int(ring[5])), (scene.CIRCLE, scene.RING))
            np.testing.assert_allclose(heart[0:2], path[-1], atol=1e-5)
            np.testing.assert_allclose(ring[0:2], path[-1], atol=1e-5)
            self.assertGreater(float(heart[10] * heart[11]), float(falls[-3][10] * falls[-3][11]))   # more than the nose's spark
            for layer in self.strokes(falls):
                bright = layer[:, 6:9].max(axis=1)
                np.testing.assert_allclose(bright, bright[0])                       # bright all the way in
        spark = ends[-1]                                                            # the nose's spark is always there
        self.assertEqual(int(spark[5]), scene.CIRCLE)
        np.testing.assert_allclose(spark[0:2], path[0], atol=1e-5)

    def test_it_swells_as_it_fires_and_goes_out_thin(self):
        path = np.array([[0.0, 40.0], [20.0, 40.0]])
        wide, bright = [], []
        for k in range(49):
            core = self.strokes(look.lance_rows(path, lance.FALLS, lance.TIME * (1.0 - k / 48), 0.0))[1]
            wide.append(float(core[0, 3]))
            bright.append(float(core[0, 6]))
        self.assertAlmostEqual(wide[0], look.LANCE_CORE_HALF * (1.0 + look.LANCE_SWELL), places=5)
        self.assertAlmostEqual(wide[24], look.LANCE_CORE_HALF, places=5)            # settled by the middle
        self.assertAlmostEqual(wide[-1], look.LANCE_CORE_HALF * look.LANCE_THIN, places=5)
        self.assertTrue(all(b <= a + 1e-6 for a, b in zip(wide, wide[1:])))
        self.assertAlmostEqual(bright[24], look.LANCE_CORE[0], places=4)
        self.assertEqual(bright[-1], 0.0)                                           # dark on its last step
        self.assertTrue(all(b <= a + 1e-6 for a, b in zip(bright, bright[1:])))

    def test_no_path_no_rows(self):
        self.assertEqual(len(look.lance_rows(np.zeros((0, 2)), "", 0.0, 0.0)), 0)
        self.assertEqual(len(look.lance_rows(np.zeros((1, 2)), lance.ENDS, 0.2, 0.0)), 0)
        same = np.array([[4.0, 4.0], [4.0, 4.0]])                                   # no length (an aim of nothing)
        self.assertTrue(np.isfinite(look.lance_rows(same, lance.ENDS, 0.2, 0.0)).all())
        self.assertTrue(np.isfinite(look.lance_rows(same, lance.FALLS, 0.2, 0.0)).all())

    def test_the_worlds_lance_is_drawn_from_its_own_state(self):
        w = armed(LANCE)
        self.assertEqual(len(look.rows(w, 1.0, w.time)), 0)
        w.step(Actions(weapon=True, aim=(1.0, 0.0)))
        w.step(Actions(aim=(1.0, 0.0)))
        got = look.rows(w, 1.0, w.time)
        np.testing.assert_array_equal(got, look.lance_rows(w.lance_points, w.lance_status, w.lance_left, w.time))
        body, _ = self.strokes(got)
        a, b = self.ends(body)
        np.testing.assert_allclose(a[0], w.lance_points[0], atol=1e-4)
        np.testing.assert_allclose(b[-1], w.lance_points[-1], atol=1e-3)
        self.assertEqual((got[:, 5] == scene.RING).sum(), 0 if w.lance_status == lance.ENDS else 1)
        w.step(Actions(aim=(0.0, -1.0)))                                # turned at the hole: it falls in
        self.assertNotEqual(w.lance_status, lance.ENDS)
        got = look.rows(w, 1.0, w.time)
        np.testing.assert_allclose(got[-1, 0:2], w.lance_points[-1], atol=1e-4)     # the flare, where it ends
        self.assertEqual(int(got[-1, 5]), scene.RING)
        while len(w.lance_points):
            self.assertTrue(np.isfinite(look.rows(w, 1.0, w.time)).all())
            w.step(Actions(aim=(0.0, -1.0)))
        self.assertEqual(len(look.rows(w, 1.0, w.time)), 0)


def press(world: World) -> None:
    world.step(Actions(weapon=True))
    world.step(Actions())


class TheMeter(unittest.TestCase):
    """Its two moments are timed on the world's clock, from World.charged_at and World.empty_at."""

    def meter(self, world: World) -> list[np.ndarray]:
        return screens.weapon_meter(world, 1920, 1080)

    def wait(self, world: World, seconds: float, **act) -> None:
        for _ in range(round(seconds / DT)):
            world.step(Actions(**act))

    def test_none_without_a_weapon(self):
        w = armed(None)
        self.assertEqual(self.meter(w), [])
        w.step(Actions(weapon=True))                                    # nor for its button
        self.assertEqual(self.meter(w), [])
        self.assertEqual((w.charged_at, w.empty_at), (None, None))

    def test_full(self):
        for weapon in weapons.KEYS:
            parts = self.meter(armed(weapon))
            self.assertEqual(len(parts), 1 + 2)
            np.testing.assert_array_equal(parts[0], hud.text(weapons.NAMES[weapon], 40.0, 1080 - 40 - 100 - 7.5, 15.0,
                                                             screens.DIM))
            for pip in parts[1:]:
                self.assertEqual(len(pip), 1)
                np.testing.assert_allclose(pip[0, 8:11], screens.METER_COLOUR)
                self.assertEqual(float(pip[0, 11]), 1.0)
            self.assertAlmostEqual(float(parts[2][0, 0] - parts[1][0, 0]), 32.0)    # a pip's step, as the hull's

    def test_refilling(self):
        w = armed(PULSE)
        press(w)
        self.wait(w, 0.25 * weapons.REFILL[PULSE] - 2 * DT)
        name, ready, spent, coming = self.meter(w)
        np.testing.assert_allclose(ready[0, 8:11], screens.METER_COLOUR)
        np.testing.assert_allclose(spent[0, 8:11], screens.DIM)
        self.assertAlmostEqual(float(spent[0, 11]), 0.3)
        np.testing.assert_allclose(coming[0, 8:11], screens.METER_COLOUR)
        self.assertAlmostEqual(float(coming[0, 11]), screens.METER_FILLING)         # dimmer than a charge ready
        self.assertLess(screens.METER_FILLING, 1.0)
        whole = float(spent[0, 2] - spent[0, 0])
        self.assertAlmostEqual(float(coming[0, 2] - coming[0, 0]), 0.25 * whole, delta=0.1)
        self.assertEqual(float(coming[0, 0]), float(spent[0, 0]))                   # it fills from the pip's left
        last = 0.0
        for _ in range(40):                                                         # and only ever grows
            self.wait(w, 20 * DT)
            if w.charges == 2:
                break
            coming = self.meter(w)[3]
            self.assertGreater(float(coming[0, 2] - coming[0, 0]), last)
            last = float(coming[0, 2] - coming[0, 0])

    def test_empty(self):
        w = armed(LANCE)
        press(w)
        self.wait(w, lance.TIME + 0.1)                                  # a press while the lance burns does nothing
        press(w)
        self.wait(w, lance.TIME + 0.1)
        self.assertEqual(w.charges, 0)
        parts = self.meter(w)
        self.assertEqual(len(parts), 1 + 2 + 1)                         # two spent, the first of them refilling
        np.testing.assert_allclose(parts[1][0, 8:11], screens.DIM)
        np.testing.assert_allclose(parts[3][0, 8:11], screens.DIM)
        self.assertEqual(float(parts[2][0, 0]), float(parts[1][0, 0]))  # the part come back lies on the first

    def test_a_charge_coming_back_flashes(self):
        w = armed(PULSE)
        w.step(Actions(weapon=True))
        calm = self.meter(armed(PULSE))
        while w.charges < 2:
            w.step(Actions())
        self.assertIsNotNone(w.charged_at)
        since = w.time - w.charged_at
        self.assertLessEqual(abs(since), DT + 1e-9)
        parts = self.meter(w)
        self.assertEqual(len(parts), 1 + 2)
        old, new = parts[1], parts[2]
        share = 1.0 - since / screens.METER_FLASH
        np.testing.assert_array_equal(old, calm[1])                                 # only the one that came back
        want = np.array(screens.METER_COLOUR) + (np.array(screens.WHITE) - screens.METER_COLOUR) * share
        np.testing.assert_allclose(new[0, 8:11], want, atol=1e-5)
        self.assertGreater(float(new[0, 8:11].min()), 0.9 * min(screens.WHITE))     # all but white
        self.assertAlmostEqual(float(new[0, 4] / old[0, 4]), 1.0 + (screens.METER_FLASH_WEIGHT - 1.0) * share, places=4)
        np.testing.assert_array_equal(new[:, 0:4], calm[2][:, 0:4])                 # in its place
        np.testing.assert_array_equal(parts[0], calm[0])                            # the name never flashes
        heavy = float(new[0, 4])
        for _ in range(3):                                                          # easing back to its gold
            self.wait(w, 0.25 * screens.METER_FLASH)
            pip = self.meter(w)[2]
            left = 1.0 - (w.time - w.charged_at) / screens.METER_FLASH
            if left > 0.01:
                want = np.array(screens.METER_COLOUR) + (np.array(screens.WHITE) - screens.METER_COLOUR) * left
                np.testing.assert_allclose(pip[0, 8:11], want, atol=1e-5)
                self.assertLess(float(pip[0, 4]), heavy)
                heavy = float(pip[0, 4])
        self.wait(w, 0.3 * screens.METER_FLASH)
        for a, b in zip(self.meter(w), calm):                                       # and then as any charge ready
            np.testing.assert_array_equal(a, b)

    def test_the_charge_that_flashes_is_the_newest_ready(self):
        w = armed(PULSE)
        give(w, "pulse_charge")
        while w.charges < 3:
            w.step(Actions())
        press(w)
        press(w)                                                        # one ready, two spent
        while w.charges < 2:
            w.step(Actions())
        parts = self.meter(w)                                           # name, ready, ready (new), spent, its part
        np.testing.assert_allclose(parts[1][0, 8:11], screens.METER_COLOUR)
        self.assertGreater(float(parts[2][0, 10]), 0.9)                 # white: its blue is up
        np.testing.assert_allclose(parts[3][0, 8:11], screens.DIM)

    def test_a_press_that_fires_is_no_flash_and_no_refusal(self):
        w = armed(PULSE)
        for want in (1, 0):                                             # both charges, each held a few steps
            for _ in range(6):
                w.step(Actions(weapon=True))
                self.assertEqual((w.charges, w.charged_at, w.empty_at), (want, None, None))
                parts = self.meter(w)
                np.testing.assert_allclose(parts[0][:, 8:11], np.tile(screens.DIM, (len(parts[0]), 1)))
                for pip in parts[1:1 + want]:
                    np.testing.assert_allclose(pip[0, 8:11], screens.METER_COLOUR)
                    self.assertAlmostEqual(float(pip[0, 4]), float(self.meter(armed(PULSE))[1][0, 4]))
                np.testing.assert_allclose(parts[1 + want][0, 8:11], screens.DIM)
            w.step(Actions())

    def test_a_press_with_none_ready_shows_red(self):
        w = armed(PULSE)
        press(w)
        press(w)
        calm = self.meter(w)
        w.step(Actions(weapon=True))                                    # the dry click
        self.assertIsNotNone(w.empty_at)
        dry = self.meter(w)
        self.assertEqual([len(p) for p in dry], [len(p) for p in calm])             # the same strokes...
        for n, (a, b) in enumerate(zip(dry, calm)):
            if n != 2:                                                              # (the part come back has grown)
                np.testing.assert_array_equal(a[:, 0:8], b[:, 0:8])                 # ...in the same places and weights
        share = 1.0 - (w.time - w.empty_at) / screens.METER_DRY
        self.assertGreater(share, 0.95)
        red = np.array(screens.DIM) + (np.array(screens.RED) - screens.DIM) * share
        np.testing.assert_allclose(dry[0][:, 8:11], np.tile(red, (len(dry[0]), 1)), atol=1e-5)     # the name
        for spent in (dry[1], dry[3]):
            np.testing.assert_allclose(spent[0, 8:11], red, atol=1e-5)
            self.assertAlmostEqual(float(spent[0, 11]), 0.3 + 0.7 * share, places=5)
        np.testing.assert_allclose(dry[2][0, 8:11], screens.METER_COLOUR)           # the part come back stays gold
        at = w.empty_at
        self.wait(w, 0.5 * screens.METER_DRY, weapon=True)              # held on: no second refusal
        self.assertEqual(w.empty_at, at)
        half = self.meter(w)
        self.assertAlmostEqual(float(half[1][0, 11]), 0.3 + 0.7 * (1.0 - (w.time - at) / screens.METER_DRY), places=5)
        self.assertGreater(float(half[1][0, 8]), screens.DIM[0])
        self.assertLess(float(half[1][0, 8]), screens.RED[0])
        self.wait(w, 0.6 * screens.METER_DRY, weapon=True)
        after = self.meter(w)
        np.testing.assert_allclose(after[1][0, 8:11], screens.DIM)
        self.assertAlmostEqual(float(after[1][0, 11]), 0.3)
        np.testing.assert_array_equal(after[0], calm[0])
        w.step(Actions())
        w.step(Actions(weapon=True))                                    # let go and pressed again: refused again
        self.assertGreater(w.empty_at, at)
        self.assertGreater(float(self.meter(w)[1][0, 8]), 0.9 * screens.RED[0])

    def test_a_new_weapon_shows_neither(self):
        w = armed(PULSE)
        press(w)
        press(w)
        w.step(Actions(weapon=True))
        self.assertIsNotNone(w.empty_at)
        w.give_weapon(LANCE)                                            # armed anew: both moments are forgotten
        self.assertEqual((w.charged_at, w.empty_at), (None, None))
        for a, b in zip(self.meter(w), self.meter(armed(LANCE))):
            np.testing.assert_array_equal(a, b)

    def test_the_hud_shows_them_and_never_adds_a_stroke(self):
        w = armed(PULSE)
        press(w)
        press(w)
        calm = screens.play_hud(w, 0, "orbital", 1920, 1080, 5.0)
        w.step(Actions(weapon=True))
        dry = screens.play_hud(w, 0, "orbital", 1920, 1080, 5.0)
        self.assertEqual(len(dry), len(calm))
        self.assertTrue((dry[:, 8:11] != calm[:, 8:11]).any())          # the refusal reached the HUD
        np.testing.assert_array_equal(dry[:, 4], calm[:, 4])

class TheCards(unittest.TestCase):
    NEW = [c.key for c in upgrades.CARDS[6:]]

    def chains(self, key: str) -> tuple:
        return screens.PICK_ICONS[key] + screens.PICK_MARKS.get(key, ())

    def test_every_drawing_stays_in_its_box(self):
        for key in self.NEW:
            for chain in self.chains(key):
                self.assertGreaterEqual(len(chain), 2, key)
                pts = np.array(chain)
                self.assertLessEqual(float(np.abs(pts).max()), 1.0, key)
        self.assertEqual(set(screens.PICK_MARKS), set(self.NEW[2:]))    # each improvement has a mark; no other card

    def test_each_weapon_card_shows_its_weapon(self):
        ring, burst = screens.PICK_ICONS[PULSE][1], screens.PICK_ICONS[PULSE][2:]
        np.testing.assert_allclose(np.hypot(*np.array(ring).T), 0.54)               # a ring round the ship...
        np.testing.assert_allclose(ring[0], ring[-1], atol=1e-9)
        self.assertEqual(len(burst), 4)                                             # ...and the burst going out
        for arc in burst:
            np.testing.assert_allclose(np.hypot(*np.array(arc).T), 0.93)
        np.testing.assert_allclose(np.array(screens.PICK_ICONS[PULSE][0]), 0.26 * hud.SHIP_ICON)
        disc, light = screens.PICK_ICONS[LANCE]
        cx, cy, r = screens.ICON_DISC
        np.testing.assert_allclose(np.hypot(*(np.array(disc) - (cx, cy)).T), r)     # the dark disc...
        from_disc = np.hypot(*(np.array(light) - (cx, cy)).T)
        self.assertAlmostEqual(float(from_disc.min()), screens.ICON_BEND[0])        # ...and light bending round it,
        self.assertGreater(float(from_disc.min()), 1.5 * r)                         # clear of it
        steps = np.diff(np.array(light), axis=0)
        turn = np.degrees(np.arctan2(steps[:, 1], steps[:, 0]))
        self.assertAlmostEqual(float(turn[-1] - turn[0]), screens.ICON_BEND[2] - screens.ICON_BEND[1], delta=1.0)
        self.assertTrue((np.diff(turn) > -1e-6).all())                              # one way round, no kink back
        self.assertLess(float(np.array(light)[:, 1].min()), cy - r)                 # over the top of the disc
        self.assertGreater(light[0][1], cy + r)                                     # from below it, and back below
        self.assertGreater(light[-1][1], cy + r)

    def test_each_improvement_reads_as_its_weapons(self):
        k, dx, dy = screens.ICON_SMALL
        for weapon in weapons.KEYS:
            own = screens.PICK_ICONS[weapon]
            for key in (f"{weapon}_charge", f"{weapon}_quick"):
                small = screens.PICK_ICONS[key]
                self.assertEqual(len(small), len(own))
                for a, b in zip(small, own):                            # its weapon's drawing, small
                    np.testing.assert_allclose(np.array(a), np.array(b) * k + (dx, dy))
                drawing = np.array([p for chain in small for p in chain])
                for chain in screens.PICK_MARKS[key]:                   # and its mark clear of that, lower right
                    pts = np.array(chain)
                    self.assertGreater(float(pts[:, 0].min()), float(drawing[:, 0].max()))
        self.assertEqual(screens.PICK_MARKS["pulse_charge"], screens.PICK_MARKS["lance_charge"])
        self.assertEqual(screens.PICK_MARKS["pulse_quick"], screens.PICK_MARKS["lance_quick"])
        self.assertNotEqual(screens.PICK_MARKS["pulse_charge"], screens.PICK_MARKS["pulse_quick"])
        self.assertEqual(screens.PICK_ICONS["pulse_reach"][0], screens.PICK_ICONS[PULSE][0])      # the ship,
        wide = np.array(screens.PICK_MARKS["pulse_reach"][0])                                     # and a wider ring
        self.assertGreater(float(np.hypot(*wide.T).min()), 1.5 * 0.54)
        self.assertEqual(screens.PICK_ICONS["lance_power"], screens.PICK_ICONS[LANCE])            # the lance,
        hot = np.array(screens.PICK_MARKS["lance_power"][0])                                      # and a second line
        self.assertAlmostEqual(float(np.hypot(*(hot - screens.ICON_DISC[:2]).T).min()), screens.ICON_HOT)
        drawings = [self.chains(key) for key in self.NEW]
        self.assertEqual(len(set(drawings)), len(drawings))             # no two cards look alike

    def test_a_card_draws_its_drawing_in_cyan_and_its_mark_in_gold(self):
        rect = screens.pick_cards(3, 1920, 1080)[1]
        cx, cy = (rect[0] + rect[2]) / 2.0, rect[1] + screens.PICK_ICON_FROM
        for key in self.NEW:
            rows = screens.pick_card_rows(key, 1, 1, rect, 1080, 100.0, 0.0)
            drawn = sum(len(chain) - 1 for chain in screens.PICK_ICONS[key])
            marked = sum(len(chain) - 1 for chain in screens.PICK_MARKS.get(key, ()))
            icon = screens._icon(key, cx, cy, screens.PICK_ICON_BOX, 1.0, screens._tone(screens.CYAN, 100.0, True), 1.0,
                                 screens._tone(screens.GOLD, 100.0, True))
            self.assertEqual(len(icon), drawn + marked)
            self.assertTrue(any(np.array_equal(rows[i:i + len(icon)], icon) for i in range(len(rows) - len(icon) + 1)), key)
            self.assertGreater(float(icon[0, 10]), float(icon[0, 8]))               # cyan: more blue than red
            if marked:
                self.assertGreater(float(icon[-1, 8]), float(icon[-1, 10]))         # gold: more red than blue
            box = screens.PICK_ICON_BOX
            for col, mid in ((0, cx), (1, cy)):
                self.assertLessEqual(float(np.abs(icon[:, [col, col + 2]] - mid).max()), box + 1e-3, key)

    def test_the_cards_fit_at_every_size(self):
        w = World(seed=3)
        new = self.NEW
        for width, height in SIZES:
            s = height / 1080.0
            for offers, taken in ((upgrades.WEAPONS, []), (tuple(new[2:5]), [PULSE]), (tuple(new[5:8]), [LANCE]),
                                  (("twin", "lance_power", "armour"), [LANCE])):
                w.offers, w.taken = tuple(offers), list(taken)
                cards = screens.pick_cards(len(w.offers), width, height)
                self.assertGreaterEqual(cards[0][0], 0.0)
                self.assertLessEqual(cards[-1][2], width)
                for (left, top, right, bottom), key in zip(cards, w.offers):
                    cx = (left + right) / 2.0
                    icon = screens._icon(key, cx, top + screens.PICK_ICON_FROM * s, screens.PICK_ICON_BOX * s, s,
                                         screens.CYAN, 1.0, screens.GOLD)
                    reach = icon[:, 4:5] + icon[:, 5:6]                 # each stroke with its glow
                    xs, ys = icon[:, [0, 2]], icon[:, [1, 3]]
                    self.assertGreater(float((xs - reach).min()), left + screens.PICK_FRAME_IN * s, (width, key))
                    self.assertLess(float((xs + reach).max()), right - screens.PICK_FRAME_IN * s, (width, key))
                    self.assertGreater(float((ys - icon[:, 4:5]).min()),
                                       top + (screens.PICK_NUM_FROM + screens.PICK_NUM) * s, (width, key))   # under its key
                    self.assertLess(float((ys + icon[:, 4:5]).max()), top + screens.PICK_NAME_FROM * s, (width, key))
                for chosen in range(len(w.offers)):
                    rows = screens.pick_hud(w, chosen, width, height, 100.0, 0.0)
                    x, y, r = rows[:, [0, 2]], rows[:, [1, 3]], rows[:, 4:5]
                    self.assertTrue(bool((x - r >= 0).all() and (x + r <= width).all()
                                         and (y - r >= 0).all() and (y + r <= height).all()), (width, height, offers))
        w.offers = upgrades.WEAPONS
        self.assertEqual(screens.pick_heading(w), "CHOOSE A SECOND WEAPON")


if __name__ == "__main__":
    unittest.main()
