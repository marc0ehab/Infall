"""The tides' look and the flare's (phase 4, step 2, part 1): the sprite's stretch (render/tides.py,
the three columns at the end of a sprite's row), the stream of a swallowed body (render/fx.py) and
the feeding glow (render/moments.py). Looks only: nothing here may change the game.

Run from the project folder:
    .venv\\Scripts\\python.exe -m unittest discover -s tests -p test_tides_look.py -v
"""
from __future__ import annotations

import math
import pathlib
import unittest
from unittest import mock

import numpy as np

from infall.render import bosses as draw_bosses
from infall.render import fx as fx_module
from infall.render import moments, rocks, scene, ships, tides
from infall.render.fx import Fx
from infall.render.plane import INSTANCE_FLOATS
from infall.sim import bosses, gravity
from infall.sim.kinds import BRUTE, DART, DRONE, GIANT, GUNNER, ORBITER, ROCK_BIG, SHADE
from infall.sim.tuning import Tuning
from infall.sim.world import EVENT_KINDS, Event, World

SHADER = pathlib.Path(scene.__file__).resolve().parent / "shaders" / "sprite.vert"
T = slice(tides.FIRST, tides.FIRST + 3)     # a row's stretch columns
FRAME = 1.0 / 60.0


RS = {1: 1.0, 2: 1.6, 3: 2.2, 4: 2.5}      # each sector's hole as its first wave opens (u)


def world(sector: int = 1) -> World:
    """A sandbox world (no waves, so nothing comes in or grows) round a hole of that sector's size."""
    w = World(seed=3, tuning=Tuning(waves=False, start_sector=sector))
    w.rs = RS[sector]
    w.invulnerable = 0.0                     # no blink: the ship is drawn whole
    return w


def unstretched(draw):
    """What draw() gives with the stretch's caps at zero: the rows as they were before the tides' look."""
    with mock.patch.object(tides, "STRETCH", 0.0), mock.patch.object(tides, "SQUEEZE", 0.0):
        return draw()


def put(w: World, kind: int, x: float, z: float) -> int:
    k = w.spawn_enemy(kind, x, z)
    w.enemies.pos[k] = w.enemies.prev_pos[k] = (x, z)
    return int(k)


def ship_at(w: World, x: float, z: float) -> None:
    w.ship.pos[0] = w.ship.prev_pos[0] = (x, z)


def moved(centre, off, line: float, along: float, across: float) -> np.ndarray:
    """Where sprite.vert puts a corner that is off from a sprite's centre: the stretch added to it."""
    n = np.array([math.cos(line), math.sin(line)])
    t = np.array([-n[1], n[0]])
    off = np.asarray(off, dtype=float)
    return np.asarray(centre) + off + along * (off @ n)[:, None] * n - across * (off @ t)[:, None] * t


class TheRow(unittest.TestCase):
    def test_a_row_has_three_more_floats_and_the_old_columns_keep_their_meaning(self):
        self.assertEqual(INSTANCE_FLOATS, 15)
        self.assertEqual(tides.FIRST, 12)
        row = scene.one(1.0, 2.0, 3.0, 4.0, 5.0, scene.CAPSULE, (6.0, 7.0, 8.0), 0.5, 0.25, 0.75)
        np.testing.assert_array_equal(row[0, :12], np.float32([1, 2, 3, 4, 5, scene.CAPSULE, 6, 7, 8, 0.5, 0.25, 0.75]))

    def test_zeros_mean_no_stretch_and_the_builders_start_from_zeros(self):
        self.assertEqual(scene.rows(4).shape, (4, INSTANCE_FLOATS))
        self.assertFalse(scene.rows(4).any())
        self.assertFalse(scene.one(1.0, 2.0, 1.0, 1.0, 0.3, scene.CIRCLE, (1, 1, 1), 1.0, 0.2, 0.4)[:, T].any())
        for style in ships.STYLES:
            rows = ships.draw(style, 3.0, 4.0, 0.7, thrust=1.0)
            self.assertEqual(rows.shape[1], INSTANCE_FLOATS)
            self.assertFalse(rows[:, T].any(), style.key)
        np.testing.assert_array_equal(scene.one(0, 0, 1, 1, 0, scene.CIRCLE, (1, 1, 1), 1.0, tide=(0.4, 0.5, 0.2))[0, T],
                                      np.float32([0.4, 0.5, 0.2]))

    def test_the_shader_adds_the_stretch_to_the_place_it_had(self):
        """Added, so that zeros add exactly nothing, with vLocal left as the place before it."""
        text = SHADER.read_text(encoding="utf-8")
        self.assertIn("layout(location = 5) in vec3 iTide;", text)
        self.assertIn("vec2 d = world - iPosSize.xy;", text)
        self.assertIn("world += iTide.y * dot(n, d) * n - iTide.z * dot(t, d) * t;", text)
        self.assertLess(text.index("vec2 world = iPosSize.xy"), text.index("world += iTide.y"))
        self.assertIn("vLocal = local;", text)


class TheStretch(unittest.TestCase):
    def test_it_follows_the_tides_line(self):
        w = world()
        pos = np.array([[4.0, 0.0], [0.0, -3.5], [2.5, 2.5], [-3.0, 1.0]])
        cols = tides.columns(pos, *tides.of(w))
        _, axis = gravity.tide(pos, w.rs, w.gm, None)
        for c, a in zip(cols, axis):
            self.assertGreater(c[1], 0.0)
            self.assertAlmostEqual(abs(math.cos(c[0]) * a[0] + math.sin(c[0]) * a[1]), 1.0, places=5)
        self.assertAlmostEqual(abs(math.cos(cols[0, 0])), 1.0, places=5, msg="round one hole, the line to the hole")

    def test_it_grows_with_the_tide_up_to_the_cap(self):
        w = world()
        r = np.linspace(40.0, 1.5 * w.rs, 200)
        cols = tides.columns(np.stack([r, np.zeros_like(r)], axis=1), *tides.of(w))
        tide, _ = gravity.tide(np.stack([r, np.zeros_like(r)], axis=1), w.rs, w.gm, None)
        self.assertTrue((np.diff(tide) > 0.0).all())
        self.assertTrue((np.diff(cols[:, 1]) >= 0.0).all() and (np.diff(cols[:, 2]) >= 0.0).all())
        self.assertTrue((cols[:, 1] <= tides.STRETCH).all() and (cols[:, 2] <= tides.SQUEEZE).all())
        self.assertGreater(cols[-1, 1], 0.99 * tides.STRETCH, "at the swallow radius it is at the cap")
        self.assertGreater(cols[-1, 2], 0.99 * tides.SQUEEZE)
        np.testing.assert_allclose(cols[:, 2] * tides.STRETCH, cols[:, 1] * tides.SQUEEZE, rtol=1e-5)

    def test_the_cap_keeps_a_body_near_its_hit_circle(self):
        self.assertLessEqual(tides.STRETCH, 0.5)
        self.assertLessEqual(tides.SQUEEZE, 0.2)
        self.assertEqual(float(tides.strain(tides.TIDE_FROM)), 0.0)
        self.assertAlmostEqual(float(tides.strain(tides.TIDE_FROM + tides.TIDE_HALF)), 0.5)
        self.assertLess(float(tides.strain(1e9)), 1.0 + 1e-12)

    def test_nothing_stretches_far_out(self):
        """Under TIDE_FROM all three columns are exactly zero, the angle too, so the row is the old one."""
        for sector in (1, 2, 3, 4):
            w = world(sector)
            far = w.rs + (2.0 * w.gm / tides.TIDE_FROM) ** (1.0 / 3.0)      # where one hole's tide is TIDE_FROM
            pos = np.array([[far + 0.1, 0.0], [0.0, 30.0], [-45.0, 20.0]])
            self.assertFalse(tides.columns(pos, *tides.of(w)).any(), f"sector {sector}")
            self.assertTrue(tides.columns([[far - 0.5, 0.0]], *tides.of(w))[0, 1] > 0.0)
        w = world()
        ship_at(w, 0.0, 30.0)
        for kind, x in ((DRONE, 25.0), (DART, -30.0), (GUNNER, 35.0), (BRUTE, -40.0)):
            put(w, kind, x, 12.0)
        w.shots.spawn(1, pos=(20.0, 20.0), vel=(30.0, 0.0))
        w.bullets.spawn(1, pos=(-20.0, 20.0), vel=(0.0, 5.0), radius=0.35)
        self.assertFalse(scene.build(w, 1.0, 0.0)[:, T].any())

    def test_the_titles_ship_is_as_it_was(self):
        """The title's ship circles 16 u from the first sector's hole, where the tide is under TIDE_FROM."""
        from infall import screens
        w = world()
        self.assertFalse(tides.columns([[screens.HANGAR_ORBIT, 0.0]], *tides.of(w)).any())

    def test_both_holes_add_in_sector_4(self):
        w = world(4)
        second = gravity.Second(30.0, 0.0, 1.0, 0.4, 2.0, 1.5)
        pos = np.array([[27.0, 0.0], [30.0, 3.0], [26.0, 2.0]])
        cols = tides.columns(pos, w.rs, w.gm, second)
        _, axis = gravity.tide(pos, w.rs, w.gm, second)
        alone = tides.columns(pos, w.rs, w.gm, None)
        for c, a, one in zip(cols, axis, alone):
            self.assertGreater(c[1], one[1], "the companion's tide shows where the main hole's alone hardly does")
            self.assertAlmostEqual(abs(math.cos(c[0]) * a[0] + math.sin(c[0]) * a[1]), 1.0, places=5)

    def test_every_body_near_the_hole_is_stretched(self):
        w = world()
        ship_at(w, 0.0, 30.0)
        hole = tides.of(w)
        slots = {kind: put(w, kind, x, z) for kind, (x, z) in
                 {DRONE: (3.0, 0.5), DART: (-2.5, 2.0), GUNNER: (0.5, -3.5), BRUTE: (-3.0, -3.0)}.items()}
        got = scene.enemies(w.enemies, 1.0, hole=hole)
        for kind, k in slots.items():
            want = tides.columns(w.enemies.pos[[k]], *hole)[0]
            self.assertGreater(want[1], 0.1 * tides.STRETCH)
            here = np.all(got[:, 0:2] == np.float32(w.enemies.pos[k]), axis=1)
            self.assertEqual(int(here.sum()), 2 if kind in (GUNNER, BRUTE) else 1, "the body, and the tougher kinds' outline")
            for row in got[here]:
                np.testing.assert_array_equal(row[T], want)
        self.assertFalse(scene.enemies(w.enemies, 1.0)[:, T].any(), "no holes given, no stretch")

        w.shots.spawn(1, pos=(2.5, 1.0), vel=(30.0, 0.0))
        w.bullets.spawn(1, pos=(-2.0, 2.0), vel=(0.0, 5.0), radius=0.35)
        w.rocks.spawn(1, pos=(3.0, -2.0), radius=1.5, hp=3.0, kind=ROCK_BIG, aux=(0.0, 1.3))
        w.rocks.age[:] = 10.0
        for rows, pool in ((scene.shots(w.shots, 1.0, hole), w.shots), (scene.bullets(w.bullets, 1.0, hole), w.bullets),
                           (rocks.rows(w.rocks, 1.0, 0.0, hole), w.rocks)):
            np.testing.assert_array_equal(rows[0, T], tides.columns(pool.pos[pool.live()], *hole)[0])
            self.assertGreater(rows[0, tides.FIRST + 1], 0.0)
        for rows in (scene.shots(w.shots, 1.0), scene.bullets(w.bullets, 1.0), rocks.rows(w.rocks, 1.0, 0.0)):
            self.assertFalse(rows[:, T].any())
        built = scene.build(w, 1.0, 0.0)
        self.assertEqual(int((built[:, tides.FIRST + 1] > 0.0).sum()), 4 + 2 + 3, "the bodies, two outlines, a shot, a slug, a rock")

    def test_the_stretch_only_adds_columns(self):
        """With the holes given, every row's first 12 columns are what they are without them."""
        w = world()
        hole = tides.of(w)
        for kind, (x, z) in {DRONE: (3.0, 0.5), DART: (-2.5, 2.0), GUNNER: (0.5, -3.5), BRUTE: (-3.0, -3.0)}.items():
            put(w, kind, x, z)
        np.testing.assert_array_equal(scene.enemies(w.enemies, 1.0, hole=hole)[:, :12], scene.enemies(w.enemies, 1.0)[:, :12])

    def test_the_ship_stretches_as_one_body(self):
        w = world()
        x, z = 2.2, 2.6
        ship_at(w, x, z)
        w.ship.angle[0] = w.ship.prev_angle[0] = 0.9
        for style in ships.STYLES:
            got = scene.ship(w, 1.0, 0.0, style)
            marker, body = got[0], got[1:]
            plain = ships.draw(style, x, z, 0.9, thrust=float(np.hypot(*w.thrust)) / w.tuning.thrust)
            line, along, across = (float(v) for v in tides.columns([[x, z]], *tides.of(w))[0])
            self.assertGreater(along, 0.5 * tides.STRETCH)
            self.assertFalse(marker[T].any(), "the aim marker is a mark, not a body")
            np.testing.assert_array_equal(body[:, T], np.tile(np.float32([line, along, across]), (len(body), 1)))
            np.testing.assert_array_equal(body[:, 2:12], plain[:, 2:12])
            off = plain[:, 0:2].astype(float) - (x, z)
            np.testing.assert_allclose(body[:, 0:2], moved((x, z), off, line, along, across), atol=1e-5)
            self.assertTrue(np.any(np.hypot(*off.T) > 0.3), "some part sits off the centre")
            n = np.array([math.cos(line), math.sin(line)])
            new = body[:, 0:2].astype(float) - (x, z)
            np.testing.assert_allclose(new @ n, (1.0 + along) * (off @ n), atol=1e-5)
            np.testing.assert_allclose(new @ [-n[1], n[0]], (1.0 - across) * (off @ [-n[1], n[0]]), atol=1e-5)
        ship_at(w, 0.0, 40.0)
        np.testing.assert_array_equal(scene.ship(w, 1.0, 0.0)[1:], ships.draw(ships.DEFAULT, 0.0, 40.0, 0.9, thrust=0.0))

    def test_the_orbiter_and_the_shade_stretch_as_one_body_each(self):
        for kind, rows_of in ((ORBITER, draw_bosses._orbiter_rows), (SHADE, draw_bosses._shade_rows)):
            w = world(2)
            ship_at(w, 0.0, 40.0)
            k = put(w, kind, 50.0, 0.0)
            self.assertFalse(rows_of(w, 1.0, 0.0)[:, T].any(), "far out it is drawn as it was")
            c = (4.5 * w.rs, 0.0)
            w.enemies.pos[k] = w.enemies.prev_pos[k] = c
            far = unstretched(lambda: rows_of(w, 1.0, 0.0))     # here, as it was drawn before the look
            self.assertFalse(far[:, T].any())
            line, along, across = (float(v) for v in tides.columns([c], *tides.of(w))[0])
            self.assertGreater(along, 0.05)
            near = rows_of(w, 1.0, 0.0)
            self.assertEqual(len(near), len(far))
            np.testing.assert_array_equal(near[:, T], np.tile(np.float32([line, along, across]), (len(near), 1)))
            np.testing.assert_array_equal(near[:, 2:12], far[:, 2:12])
            off = far[:, 0:2].astype(float) - c
            np.testing.assert_allclose(near[:, 0:2], moved(c, off, line, along, across), atol=1e-4)
            self.assertTrue(np.any(np.hypot(*off.T) > 1.0), "its pods or its plates sit off the centre")
            body = scene.enemies(w.enemies, 1.0, hole=tides.of(w))
            np.testing.assert_array_equal(body[:, T], np.tile(np.float32([line, along, across]), (len(body), 1)))

    def test_the_giant_keeps_its_own_drawing(self):
        w = world(4)
        ship_at(w, 0.0, 40.0)
        k = put(w, GIANT, 9.0, 2.0)
        self.assertGreater(tides.columns(w.enemies.pos[[k]], *tides.of(w))[0, 1], 0.1)
        self.assertFalse(scene.enemies(w.enemies, 1.0, hole=tides.of(w))[:, T].any(), "its dark disk")
        self.assertFalse(draw_bosses.over_rows(w, 1.0, 0.0)[:, T].any(), "its hull, plates and core")
        self.assertFalse(draw_bosses.under_rows(w, 1.0, 0.0)[:, T].any(), "its rings")

    def test_rings_the_grid_text_and_marks_carry_no_stretch(self):
        w = world(2)
        ship_at(w, 3.0, 3.0)
        dart = put(w, DART, 4.0, -3.0)
        w.enemies.state[dart] = scene.DART_WINDUP
        w.enemies.aux[dart] = (0.0, 1.0)
        orbiter = put(w, ORBITER, 4.5 * w.rs, 0.0)
        w.enemies.state[orbiter] = bosses.ORBITER_HOLD
        w.enemies.aux[orbiter, 0] = 4.5 * w.rs
        w.step(w_actions())                                  # particles: the engine's exhaust
        w.particles.pos[w.particles.live()] = (3.0, 2.0)
        fx = Fx(1)
        fx.feed([Event("kill", 3.0, 1.0, float(BRUTE), 100), Event("swallow", 0.0, 1.5 * w.rs, float(DRONE), 100)], w)
        fx.update(w, FRAME, 1.0)
        for name, rows in (("grid", scene.grid(60.0)), ("guide rings", scene.guide_rings(w.rs, 60.0)),
                           ("text", scene.plane_text("TIDES", 3.0, 3.0, 2.0, (1, 1, 1))),
                           ("strokes", scene.segments([[1.0, 1.0, 3.0, 2.0]], 0.1, (1, 1, 1))),
                           ("a ribbon", scene.ribbon([[1.0, 1.0], [2.0, 2.0], [3.0, 2.0]], 0.2, (1, 1, 1), 0.3, 0.3)),
                           ("warning lines", scene.warning_lines(w.enemies, 1.0)),
                           ("their backing", scene.warning_backing(w.enemies, 1.0)),
                           ("particles", scene.particles(w.particles, 1.0, show_exhaust=True)),
                           ("the Orbiter's rings", draw_bosses.under_rows(w, 1.0, 0.0)),
                           ("the effects beneath", fx.under(w, 1.0, ships.DEFAULT)),
                           ("the effects above", fx.over(w, 1.0))):
            self.assertGreater(len(rows), 0, name)
            self.assertEqual(rows.shape[1], INSTANCE_FLOATS, name)
            self.assertFalse(rows[:, T].any(), name)
        built = scene.build(w, 1.0, 0.0, show_grid=True, show_rings=True, under=fx.under(w, 1.0, ships.DEFAULT),
                            over=fx.over(w, 1.0))
        stretched = built[built[:, tides.FIRST + 1] > 0.0]
        self.assertGreater(len(stretched), 0)
        self.assertFalse(np.isin(stretched[:, 5], (scene.GRID, scene.STROKE)).any())
        near_bodies = np.float32([w.enemies.pos[dart], w.enemies.pos[orbiter], w.ship.pos[0]])
        for row in stretched:                               # every stretched row belongs to a body: it is within its reach
            self.assertLess(float(np.hypot(*(near_bodies - row[0:2]).T).min()), 6.5)

    def test_the_look_leaves_the_world_alone(self):
        w = world(4)
        ship_at(w, 4.0, 5.0)
        for kind, x in ((DRONE, 6.0), (BRUTE, -7.0), (GIANT, 12.0)):
            put(w, kind, x, 3.0)
        before = w.digest()
        scene.build(w, 0.5, 1.0)
        self.assertEqual(w.digest(), before)


def w_actions():
    from infall.sim.actions import Actions
    return Actions(move=(1.0, 0.0))


def swallow(x: float, z: float, kind: int = DRONE) -> Event:
    return Event("swallow", x, z, float(kind), 100)


class TheStream(unittest.TestCase):
    def setUp(self):
        self.world = world()
        self.fx = Fx(2)

    def test_it_starts_on_a_swallow_where_the_body_was(self):
        r = 1.5 * self.world.rs
        self.assertEqual(len(self.fx._stream_rows()), 0)
        self.fx.feed([swallow(r, 0.0, BRUTE)], self.world)
        self.assertEqual(int(self.fx.stream_alive.sum()), 1)
        self.fx.update(self.world, 0.2 * fx_module.STREAM_LIFE, 1.0)
        rows = self.fx._stream_rows()
        self.assertEqual(len(rows), fx_module.STREAM_PIECES)
        self.assertTrue((rows[:, 5] == scene.STROKE).all())
        self.assertTrue((rows[:, 9] == 0.0).all(), "light only")
        self.assertFalse(rows[:, T].any(), "an effect: it carries no stretch")
        tail = rows[0, 0:2] - rows[0, 2] * np.array([math.cos(rows[0, 4]), math.sin(rows[0, 4])])
        np.testing.assert_allclose(tail, (r, 0.0), atol=1e-5, err_msg="it starts where the body was swallowed")
        dist = np.hypot(rows[:, 0], rows[:, 1])
        self.assertTrue((np.diff(dist) < 0.0).all(), "it winds in toward the shadow")
        self.assertTrue((dist <= r + 1e-6).all() and (dist > fx_module.STREAM_END * r).all())
        self.assertTrue((np.diff(rows[:, 3]) < 0.0).all(), "it thins")
        self.assertTrue((np.diff(rows[:, 6:9].max(axis=1)) < 0.0).all(), "and dims toward its end")
        look = np.asarray(scene.ENEMY_LOOK[BRUTE][3])
        np.testing.assert_allclose(rows[0, 6:9] / rows[0, 6:9].max(), look / look.max(), rtol=1e-5, err_msg="in its colour")
        self.assertTrue(any(np.array_equal(row, rows[0]) for row in self.fx.over(self.world, 1.0)))

    def test_it_ends_on_time(self):
        self.assertLess(fx_module.STREAM_LIFE, 1.0, "well under a second")
        self.fx.feed([Event("player_swallowed", 0.0, 1.5)], self.world)
        frames = 0
        while len(self.fx._stream_rows()) or frames == 0:
            self.fx.update(self.world, FRAME, 1.0)
            frames += 1
            self.assertLess(frames, 200)
        self.assertLessEqual(frames * FRAME, fx_module.STREAM_LIFE + FRAME)
        self.assertGreater(frames * FRAME, 0.8 * fx_module.STREAM_LIFE)
        self.fx.update(self.world, FRAME, 1.0)
        self.assertFalse(self.fx.stream_alive.any())

    def test_it_winds_the_way_the_body_was_moving(self):
        w = self.world
        r = 1.5 * w.rs
        heads = {}
        for way, vel in ((1.0, (0.0, 20.0)), (-1.0, (-3.0, -20.0))):
            fx = Fx(2)
            k = put(w, DRONE, r, 0.0)
            w.enemies.vel[k] = vel
            w.enemies.kill(k)                        # as World does when the hole takes it: the slot keeps its numbers
            fx.feed([swallow(r, 0.0)], w)
            self.assertEqual(float(fx.stream_way[0]), way)
            fx.update(w, 0.3 * fx_module.STREAM_LIFE, 1.0)
            rows = fx._stream_rows()
            heads[way] = math.atan2(rows[-1, 1], rows[-1, 0])
        self.assertGreater(heads[1.0], 0.2)
        self.assertLess(heads[-1.0], -0.2)
        fx = Fx(2)
        fx.feed([swallow(0.3, 1.4)], w)              # no slot holds this place: prograde, as the disk turns
        self.assertEqual(float(fx.stream_way[0]), 1.0)

    def test_the_ships_own_fall_gets_one_in_its_hulls_colour(self):
        self.fx.under(self.world, 1.0, ships.MANTA)
        self.fx.feed([Event("player_swallowed", 1.5, 0.0)], self.world)
        self.fx.update(self.world, FRAME, 1.0)
        rows = self.fx._stream_rows()
        self.assertGreater(len(rows), 0)
        hull = np.asarray(ships.MANTA.parts[0].rgb)
        np.testing.assert_allclose(rows[0, 6:9] / rows[0, 6:9].max(), hull / hull.max(), rtol=1e-5)
        for style in ships.STYLES:
            self.assertIn(fx_module._hull_colour(style), [p.rgb for p in style.parts if p.glow_r == ships.HULL_HALO[1]])

    def test_none_for_what_the_companion_takes(self):
        w = world(4)
        w.companion.on, w.companion.strength = True, 1.0
        second = w.second
        self.assertIsNotNone(second)
        self.fx.feed([swallow(second.x + second.swallow, second.z, BRUTE),
                      Event("player_swallowed", second.x, second.z - second.swallow)], w)
        self.assertFalse(self.fx.stream_alive.any())
        self.assertTrue(self.fx.ember_alive.any(), "its embers and sparks are thrown as before")
        self.fx.feed([swallow(1.5 * w.rs, 0.0)], w)
        self.assertEqual(int(self.fx.stream_alive.sum()), 1, "the main hole's still get theirs")

    def test_other_events_start_none(self):
        self.fx.feed([Event(kind, 2.0, 1.0, float(DRONE), 5) for kind in EVENT_KINDS
                      if kind not in ("swallow", "player_swallowed", "torn")], self.world)
        self.assertFalse(self.fx.stream_alive.any())

    def test_it_takes_no_draws_from_the_effects_generator(self):
        """Every ember and spark after a swallow comes out as it does with no stream at all."""
        state = self.fx.rng.bit_generator.state
        self.fx.feed([Event("player_swallowed", 1.5, 0.0)], self.world)
        self.fx.update(self.world, 0.0, 1.0)
        self.fx._stream_rows()
        self.assertEqual(self.fx.rng.bit_generator.state, state)

        events = [swallow(1.5, 0.0, GUNNER), Event("kill", 9.0, 2.0, float(DRONE), 100), swallow(-1.0, 1.1, BRUTE)]
        with_stream, without = Fx(7), Fx(7)
        without._stream = lambda *a, **k: None
        for fx in (with_stream, without):
            fx.feed(events, self.world)
            for _ in range(20):
                fx.update(self.world, FRAME, 1.0)
        self.assertEqual(int(without.stream_alive.sum()), 0)
        self.assertEqual(int(with_stream.stream_alive.sum()), 2)
        for name in ("ember_pos", "ember_vel", "ember_life", "spark_pos", "spark_vel", "spark_rgb", "dust_r", "dust_theta"):
            np.testing.assert_array_equal(getattr(with_stream, name), getattr(without, name), err_msg=name)
        self.assertEqual(with_stream.rng.bit_generator.state, without.rng.bit_generator.state)

    def test_a_pause_holds_it_and_a_reset_forgets_it(self):
        self.fx.feed([swallow(1.5, 0.0)], self.world)
        self.fx.update(self.world, 0.2, 1.0)
        rows = self.fx._stream_rows().copy()
        self.fx.update(self.world, 0.0, 1.0)
        np.testing.assert_array_equal(self.fx._stream_rows(), rows)
        self.fx.reset()
        self.assertEqual(len(self.fx._stream_rows()), 0)

    def test_the_oldest_goes_when_there_are_too_many(self):
        for i in range(fx_module.STREAM_CAP + 3):
            self.fx.feed([swallow(1.5 * math.cos(i), 1.5 * math.sin(i))], self.world)
            self.fx.update(self.world, 0.01, 1.0)
        self.assertEqual(int(self.fx.stream_alive.sum()), fx_module.STREAM_CAP)
        self.assertAlmostEqual(float(self.fx.stream_age.min()), 0.01)
        self.assertTrue(np.isfinite(self.fx._stream_rows()).all())

    def test_the_world_is_left_alone(self):
        before = self.world.digest()
        self.fx.feed([swallow(1.5, 0.0), Event("player_swallowed", 0.0, 1.5)], self.world)
        self.fx.update(self.world, FRAME, 1.0)
        self.fx.over(self.world, 1.0)
        self.assertEqual(self.world.digest(), before)


class TheGlow(unittest.TestCase):
    def flash(self, m: moments.Moments, now: float) -> float:
        return m.uniforms(now)["uDiskFlash"]

    def test_with_no_swallows_moments_gives_what_it_did(self):
        m = moments.Moments()
        self.assertEqual(m.uniforms(1.0), moments.quiet())
        w = World(seed=0)
        m.feed([Event("wave_clear", 0.0, 0.0, 1.0, 500), Event("kill", 1.0, 1.0, float(DRONE), 10)], 0.0, w)
        for age in (0.1, 0.5, 1.5, 3.0):
            now = moments.RIPPLE_DELAY + age
            u = m.uniforms(now)
            self.assertEqual(u["uDiskFlash"], moments.DISK_FLASH * moments.ripple_strength(now - moments.RIPPLE_DELAY))
        self.assertEqual(m.meals, [])

    def test_it_rises_with_swallows(self):
        one, three = moments.Moments(), moments.Moments()
        one.feed([swallow(3.0, 0.0)], 0.0)
        three.feed([swallow(3.0, 0.0), swallow(0.0, 3.0), swallow(-3.0, 0.0)], 0.0)
        at = moments.FEED_RISE
        self.assertEqual(self.flash(one, 0.0), 0.0, "it comes up; the disk doesn't jump")
        self.assertGreater(self.flash(one, at), 0.5 * moments.FEED_FLASH)
        self.assertAlmostEqual(self.flash(three, at), 3.0 * self.flash(one, at))
        self.assertGreater(self.flash(three, at), self.flash(one, at) + 0.1)
        brute = moments.Moments()
        brute.feed([swallow(3.0, 0.0, BRUTE)], 0.0)
        self.assertAlmostEqual(self.flash(brute, at), moments.STRENGTH[BRUTE] * self.flash(one, at), msg="by the flare's strength")
        ship = moments.Moments()
        ship.feed([Event("player_swallowed", 3.0, 0.0)], 0.0)
        self.assertAlmostEqual(self.flash(ship, at), moments.SHIP_STRENGTH * self.flash(one, at))
        later = moments.Moments()                    # swallows close together stack on what is left of the last
        later.feed([swallow(3.0, 0.0)], 0.0)
        later.feed([swallow(0.0, 3.0)], 0.5)
        self.assertGreater(self.flash(later, 0.5 + at), 1.5 * self.flash(one, at))

    def test_it_falls_when_they_stop(self):
        m = moments.Moments()
        m.feed([swallow(3.0, 0.0, BRUTE), swallow(0.0, 3.0, BRUTE)], 0.0)
        seen = [self.flash(m, moments.FEED_RISE + 0.25 * i) for i in range(40)]
        self.assertTrue(all(b < a for a, b in zip(seen, seen[1:])))
        self.assertLess(seen[8] / seen[0], 0.5, "a couple of seconds")
        self.assertLess(seen[-1], 0.01)
        m.feed([], moments.FEED_LIFE + 0.1)
        self.assertEqual(m.meals, [])
        self.assertEqual(self.flash(m, moments.FEED_LIFE + 0.1), 0.0)
        frame = [abs(self.flash(m2, t + FRAME) - self.flash(m2, t)) for m2 in [self._fed()] for t in np.arange(0.0, 4.0, FRAME)]
        self.assertLess(max(frame), 0.03, "no frame changes the disk by more than a few percent")

    def _fed(self) -> moments.Moments:
        m = moments.Moments()
        m.feed([swallow(3.0, 0.0, BRUTE), swallow(0.0, 3.0)], 0.0)
        return m

    def test_it_stays_under_its_cap(self):
        m = moments.Moments()
        for i in range(60):
            m.feed([swallow(3.0, 0.0, BRUTE), Event("player_swallowed", 0.0, 3.0)], 0.05 * i)
        top = max(self.flash(m, 0.05 * i) for i in range(200))
        self.assertEqual(top, moments.FEED_CAP)
        self.assertLessEqual(moments.FEED_CAP, moments.DISK_FLASH * max(moments.ripple_strength(0.01 * i) for i in range(300)),
                             "never more than the ripple's own flash at its peak")
        self.assertEqual(moments.feeding_glow(1e9), moments.FEED_CAP)
        self.assertEqual(moments.feeding_glow(0.0), 0.0)

    def test_the_stronger_of_it_and_the_ripple_wins(self):
        w = World(seed=0)
        m = moments.Moments()
        m.feed([Event("wave_clear", 0.0, 0.0, 1.0, 500)], 0.0, w)
        m.feed([swallow(3.0, 0.0)], moments.RIPPLE_DELAY, w)
        now = moments.RIPPLE_DELAY + moments.FEED_RISE
        ripple = moments.DISK_FLASH * moments.ripple_strength(moments.FEED_RISE)
        glow = moments.feeding_glow(m.feeding(now))
        self.assertGreater(ripple, glow)
        self.assertEqual(m.uniforms(now)["uDiskFlash"], ripple)
        late = moments.RIPPLE_DELAY + moments.RIPPLE_LIFE - 0.2
        m.feed([swallow(3.0, 0.0, BRUTE), swallow(0.0, 3.0, BRUTE)], late - moments.FEED_RISE, w)
        self.assertEqual(m.uniforms(late)["uDiskFlash"], moments.feeding_glow(m.feeding(late)))
        self.assertGreater(m.uniforms(late)["uDiskFlash"], moments.DISK_FLASH * moments.ripple_strength(late - moments.RIPPLE_DELAY))

    def test_what_the_companion_takes_feeds_nothing(self):
        w = world(4)
        w.companion.on, w.companion.strength = True, 1.0
        second = w.second
        m = moments.Moments()
        m.feed([swallow(second.x + second.swallow, second.z, BRUTE)], 0.0, w)
        self.assertEqual(m.meals, [])
        self.assertEqual(m.uniforms(moments.FEED_RISE), moments.quiet())

    def test_it_changes_nothing_but_the_disks_flash(self):
        fed = moments.Moments()
        fed.feed([swallow(3.0, 1.0, BRUTE), swallow(0.0, 3.0)], 0.0)
        u = fed.uniforms(0.4)
        plain = dict(u)
        plain["uDiskFlash"] = 0.0
        flares = moments.Moments()
        flares.feed([swallow(3.0, 1.0, BRUTE), swallow(0.0, 3.0)], 0.0)
        flares.meals.clear()
        self.assertEqual(plain, flares.uniforms(0.4))
        self.assertEqual(u, fed.uniforms(0.4), "the same at the same moment: a pause holds it")

    def test_a_reset_forgets_it(self):
        m = moments.Moments()
        m.feed([swallow(3.0, 0.0)], 0.0)
        m.reset()
        self.assertEqual(m.uniforms(0.3), moments.quiet())


if __name__ == "__main__":
    unittest.main()
