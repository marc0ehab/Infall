"""Checks the HUD rows, text on the plane, the messages and every screen's layout, without
opening a window.

Run from the project folder:
    .venv\\Scripts\\python.exe -m unittest tests.test_screens -v
"""
import math
import pathlib
import sys
import unittest

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from infall import screens  # noqa: E402
from infall.render import font, hud, scene, ships  # noqa: E402
from infall.sim import difficulty  # noqa: E402
from infall.sim.autopilot import autopilot  # noqa: E402
from infall.sim.enemies import STATS  # noqa: E402
from infall.sim.kinds import BRUTE, DART, DART_WINDUP, DRONE, SLUG  # noqa: E402
from infall.sim.tuning import DT, STEP_RATE, Tuning  # noqa: E402
from infall.sim.world import Event, World  # noqa: E402

SIZES = ((1920, 1080), (1680, 1050), (1280, 720))


def inside(rows: np.ndarray, width: int, height: int) -> bool:
    """Every stroke, with its width, lies inside the image."""
    if not len(rows):
        return True
    x = rows[:, [0, 2]]
    y = rows[:, [1, 3]]
    r = rows[:, 4:5]
    return bool((x - r >= 0).all() and (x + r <= width).all() and (y - r >= 0).all() and (y + r <= height).all())


class HudRows(unittest.TestCase):
    def test_text_rows_follow_the_layout(self):
        rows = hud.text("SCORE 123", 100.0, 50.0, 20.0, (1, 1, 1))
        segs = font.layout("SCORE 123", 100.0, 50.0, 20.0)
        self.assertEqual(rows.shape, (len(segs), hud.HUD_FLOATS))
        self.assertEqual(rows.dtype, np.float32)
        np.testing.assert_allclose(rows[:, 0:4], segs, atol=1e-4)
        self.assertTrue(np.isfinite(rows).all())
        self.assertAlmostEqual(float(rows[0, 4]), 20.0 * hud.STROKE, places=5)

    def test_alignment(self):
        w = font.measure("WAVE 12", 30.0)
        left = hud.text("WAVE 12", 500.0, 10.0, 30.0, (1, 1, 1), "left")
        centre = hud.text("WAVE 12", 500.0, 10.0, 30.0, (1, 1, 1), "center")
        right = hud.text("WAVE 12", 500.0, 10.0, 30.0, (1, 1, 1), "right")
        self.assertAlmostEqual(float(left[:, [0, 2]].min()), 500.0, places=3)
        self.assertAlmostEqual(float(right[:, [0, 2]].max()), 500.0, places=3)
        self.assertAlmostEqual(float(centre[:, [0, 2]].min()), 500.0 - w / 2, places=3)

    def test_the_cache_is_not_changed_by_moving_text(self):
        a = hud.text("HULL", 0.0, 0.0, 15.0, (1, 1, 1)).copy()
        hud.text("HULL", 300.0, 200.0, 15.0, (1, 1, 1))
        b = hud.text("HULL", 0.0, 0.0, 15.0, (1, 1, 1))
        np.testing.assert_array_equal(a, b)

    def test_nothing_for_hidden_or_empty_text(self):
        self.assertEqual(len(hud.text("GONE", 0, 0, 10, (1, 1, 1), fade=0.0)), 0)
        self.assertEqual(len(hud.text("", 0, 0, 10, (1, 1, 1))), 0)
        self.assertEqual(len(hud.bar(0, 0, 0.0, 10, (1, 1, 1))), 0)

    def test_thin_text_keeps_a_solid_stroke(self):
        rows = hud.text("TINY", 0, 0, 4.0, (1, 1, 1))
        self.assertTrue((rows[:, 4] >= hud.MIN_RADIUS).all())

    def test_ship_icon_is_a_closed_outline(self):
        rows = hud.ship_icon(50.0, 60.0, 26.0, (1, 1, 1))
        self.assertEqual(len(rows), 4)
        np.testing.assert_allclose(rows[0, 0:2], rows[-1, 2:4], atol=1e-4)
        self.assertAlmostEqual(float(rows[:, [1, 3]].min()), 60.0 - 13.0, places=3)


class PlaneText(unittest.TestCase):
    def test_a_segment_becomes_a_capsule_tip_to_tip(self):
        r = scene.segments(np.array([[0.0, 0.0, 4.0, 0.0], [1.0, 1.0, 1.0, 3.0]]), 0.5, (1, 2, 3))
        self.assertEqual(r.shape, (2, 15))
        np.testing.assert_allclose(r[0, 0:5], [2.0, 0.0, 2.5, 0.5, 0.0], atol=1e-6)
        np.testing.assert_allclose(r[1, 0:5], [1.0, 2.0, 1.5, 0.5, math.pi / 2], atol=1e-6)
        self.assertTrue((r[:, 5] == scene.CAPSULE).all())

    def test_the_title_is_on_the_plane_north_of_the_hole(self):
        rows = screens.title_plane()
        self.assertEqual(len(rows), len(font.layout(screens.TITLE_TEXT, 0, 0, 1)))
        self.assertTrue((rows[:, 1] < 0).all())                         # north
        self.assertTrue((np.abs(rows[:, 0:2]) < 64 - 2).all())          # inside the plane's texture


class WarningLines(unittest.TestCase):
    """A dart's warning line is red light over a dark, mostly opaque stroke: added red alone was
    lost on the bright disk (tools/check_brightness.py)."""

    def setUp(self):
        self.world = World(seed=5, tuning=Tuning(waves=False))
        self.world.spawn_enemy(DART, 20.0, 0.0)
        self.world.spawn_enemy(DRONE, -20.0, 0.0)
        self.pool = self.world.enemies
        live = self.pool.live()
        self.dart = int(live[self.pool.kind[live] == DART][0])

    def wind_up(self, direction):
        self.pool.state[self.dart] = DART_WINDUP
        self.pool.aux[self.dart] = direction

    def test_no_line_until_the_dart_winds_up(self):
        self.assertEqual(len(scene.warning_lines(self.pool, 1.0)), 0)
        self.assertEqual(len(scene.warning_backing(self.pool, 1.0)), 0)

    def test_a_red_line_over_a_wider_dark_stroke_along_the_dash(self):
        self.wind_up((0.0, 1.0))
        (line,) = scene.warning_lines(self.pool, 1.0)
        (back,) = scene.warning_backing(self.pool, 1.0)
        np.testing.assert_allclose(line[6:9], scene.WARNING_COLOUR)
        self.assertEqual(line[9], 0.0)                                  # the line is light only
        np.testing.assert_allclose(back[6:9], 0.0)                      # the stroke is dark
        self.assertGreaterEqual(back[9], 0.5)                           # and dims what is under it
        self.assertGreater(back[2], line[2])
        self.assertGreater(back[3], line[3])
        np.testing.assert_allclose(back[[0, 1, 4]], line[[0, 1, 4]])     # same place and heading
        np.testing.assert_allclose(line[0:2], self.pool.pos[self.dart] + (0.0, 6.5), atol=1e-4)
        self.assertAlmostEqual(float(line[4]), math.pi / 2, places=5)

    def test_enemies_put_the_lines_beneath_the_bodies_unless_told_not_to(self):
        self.wind_up((1.0, 0.0))
        full = scene.enemies(self.pool, 1.0)
        quiet = scene.enemies(self.pool, 1.0, warnings=False)
        lines = scene.warning_lines(self.pool, 1.0)
        np.testing.assert_array_equal(full, np.concatenate([lines, quiet]))

    def test_the_dark_stroke_is_drawn_first_so_it_hides_no_slug(self):
        self.wind_up((1.0, 0.0))
        self.world.bullets.spawn(1, pos=(26.0, 0.0), vel=(0.0, 1.0), radius=0.45, life=4.0, kind=SLUG)
        built = scene.build(self.world, 1.0, 0.0)
        back = scene.warning_backing(self.pool, 1.0)
        self.assertEqual(len(back), 1)
        np.testing.assert_array_equal(built[:1], back)                  # beneath everything
        (slug,) = scene.bullets(self.world.bullets, 1.0)
        self.assertTrue((built[1:] == slug).all(axis=1).any())          # the slug is drawn over it


def event(kind, x=0.0, z=0.0, value=0.0, points=0):
    return Event(kind, x, z, value, points)


class MessagesFromEvents(unittest.TestCase):
    def setUp(self):
        self.world = World(seed=1, tuning=Tuning())
        self.m = screens.Messages()

    def test_wave_banners(self):
        self.m.feed([event("wave_start", value=5)], self.world, 10.0)
        self.assertEqual((self.m.banners[-1].text, self.m.banners[-1].sub), ("WAVE 5", "HEAVY WAVE"))
        self.m.feed([event("wave_clear", value=5, points=1250)], self.world, 20.0)
        self.assertEqual(self.m.banners[-1].text, "WAVE 5 CLEAR")
        self.assertTrue(self.m.banners[-1].sub.startswith("+1,250"))
        self.assertIn("HOLE GROWS", self.m.banners[-1].sub)

    def test_banners_in_one_moment_queue_up(self):
        self.m.feed([event("extra_life", value=4), event("wave_clear", value=2, points=500)], self.world, 5.0)
        first, second = self.m.banners
        self.assertAlmostEqual(second.start, 5.0 + screens.BANNER_MIN)
        self.assertAlmostEqual(first.start + first.length, second.start)

    def test_one_tip_per_new_kind(self):
        self.m.feed([event("spawn", value=DRONE), event("spawn", value=DRONE), event("spawn", value=DART)],
                    self.world, 1.0)
        self.assertEqual([t.sub for t in self.m.tips], ["NEW: DRONE", "NEW: DART"])
        self.assertAlmostEqual(self.m.tips[1].start, self.m.tips[0].start + screens.TIP_TIME)
        self.m.feed([event("spawn", value=DRONE)], self.world, 2.0)
        self.assertEqual(len(self.m.tips), 2)

    def test_popups_for_points_and_swallows_show_outside_the_hole(self):
        self.m.feed([event("kill", 10.0, 5.0, DRONE, 200), event("kill", 0.0, 0.0, DRONE, 0),
                     event("swallow", 0.5, 0.0, BRUTE, 900)], self.world, 3.0)
        self.assertEqual([p.text for p in self.m.popups], ["200", "900"])
        swallow = self.m.popups[1]
        self.assertAlmostEqual(math.hypot(swallow.x, swallow.z), 5.0 * self.world.rs)
        rows = self.m.plane_rows(3.2)
        self.assertGreater(len(rows), 0)
        self.assertEqual(len(self.m.plane_rows(3.0 + screens.POPUP_TIME + 0.1)), 0)

    def test_old_messages_are_forgotten(self):
        self.m.feed([event("wave_start", value=1), event("spawn", value=DRONE), event("kill", 1, 1, DRONE, 100)],
                    self.world, 0.0)
        self.m.feed([], self.world, 100.0)
        self.assertEqual((self.m.banners, self.m.tips, self.m.popups), ([], [], []))

    def test_fades(self):
        self.assertEqual(screens.fade(0.0, 1.0, 2.0), 0.0)
        self.assertEqual(screens.fade(2.0, 1.0, 2.0), 1.0)
        self.assertEqual(screens.fade(3.5, 1.0, 2.0), 0.0)
        self.assertGreater(screens.fade(1.1, 1.0, 2.0), 0.0)


class Screens(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.world = World(seed=4, tuning=Tuning(invincible=True))
        cls.messages = screens.Messages()
        for i in range(int(20 * STEP_RATE)):              # some waves, so every block has something to show
            cls.world.step(autopilot(cls.world))
            cls.messages.feed(cls.world.events, cls.world, i * DT)
        cls.now = 20.0

    def check(self, rows, w, h, name):
        self.assertGreater(len(rows), 0, name)
        self.assertTrue(np.isfinite(rows).all(), name)
        self.assertTrue(inside(rows, w, h), f"{name} at {w}x{h} reaches past the image's edge")

    def test_every_screen_fits_every_size(self):
        world, now = self.world, self.now
        for w, h in SIZES:
            for level in range(len(difficulty.LEVELS)):        # the longest names must fit too
                for ship in range(len(ships.STYLES)):
                    hangar = screens.Hangar(row=ship % (screens.VOLUME_ROW + len(screens.VOLUMES)), level=level,
                                            ship=ship, volumes=[ship * 2, screens.VOLUME_STEPS - ship])
                    self.check(screens.title_hud(hangar, 12345, "orbital", w, h, now, muted=ship == 1), w, h, "title")
            self.check(screens.play_hud(world, world.score, "orbital", w, h, now), w, h, "play")
            for volumes, chosen, muted in (((10, 10), 0, False), ((0, 3), 1, False), ((4, 0), 1, True)):
                self.check(screens.pause_hud(world, world.score, "orbital", "north", (50.0, 30.0), w, h, now, "MANTA",
                                             volumes, chosen, muted), w, h, "pause")
            self.check(screens.game_over_hud(world, 99999, False, 5.0, w, h, now), w, h, "game over")
            self.check(screens.cat([self.messages.hud_rows(now - 0.5, w, h), hud.text("X", 10, 10, 10, (1, 1, 1))]),
                       w, h, "messages")

    def test_the_screens_name_the_difficulty(self):
        strokes = lambda s: len(hud.text(s, 1, 1, 10, (1, 1, 1)))      # noqa: E731
        pilot = World(seed=1)
        for level in difficulty.LEVELS:
            tuning = difficulty.tuning_for(level)
            tuning.lives, tuning.hull = 3, 3                     # Pilot's, so only the name differs
            world = World(seed=1, tuning=tuning)
            extra = strokes(level.name) - strokes("PILOT")
            for times, make in ((1, lambda wd: screens.play_hud(wd, 0, "orbital", 1920, 1080, 0.0)),
                                (2, lambda wd: screens.pause_hud(wd, 0, "orbital", "north", (50.0, 30.0),
                                                                 1920, 1080, 0.0)),   # its own line + play's
                                (1, lambda wd: screens.game_over_hud(wd, 0, False, 5.0, 1920, 1080, 0.0))):
                self.assertEqual(len(make(world)) - len(make(pilot)), times * extra, level.name)

    def test_game_over_waits_for_the_explosion(self):
        self.assertEqual(len(screens.game_over_hud(self.world, 0, False, 0.5, 1920, 1080, 0.0)), 0)
        early = screens.game_over_hud(self.world, 0, False, screens.GAME_OVER_DELAY + 0.2, 1920, 1080, 0.0)
        self.assertLess(screens.GAME_OVER_DELAY + 0.2, screens.RESTART_LOCK)
        late = screens.game_over_hud(self.world, 0, False, screens.RESTART_LOCK + 0.1, 1920, 1080, 0.0)
        self.assertGreater(len(late), len(early))          # the "play again" prompt only after the lock

    def test_the_sandbox_shows_no_wave(self):
        world = World(seed=1, tuning=Tuning(waves=False))
        block = screens.cat(screens._wave_block(world, 1920, 1080))
        m = screens.MARGIN
        np.testing.assert_array_equal(block, hud.text("SANDBOX", 1920 - m, m, screens.LABEL, screens.DIM, "right"))

    def test_game_over_names_the_last_wave_fought(self):
        world = World(seed=1)
        d = world.director
        d.wave, d.state = 4, "intermission"       # wave 3 cleared, wave 4 not started
        self.assertEqual(screens.wave_reached(world), 3)
        d.state = "fighting"
        self.assertEqual(screens.wave_reached(world), 4)
        d.wave, d.state = 1, "intermission"       # lost before the first wave began
        self.assertEqual(screens.wave_reached(world), 1)


class ShipsRow(unittest.TestCase):
    """The ships left, bottom left: one icon a ship up to SHIPS_SHOWN, then a count of the rest,
    so a long run's row stops well short of the level's name and the flight at the bottom right.
    Uncapped, about 53 ships reached the name at 1920x1080."""

    ICON = len(hud.ship_icon(0.0, 0.0, 26.0, screens.CYAN))          # strokes an icon

    def row(self, lives: int, w: int = 1920, h: int = 1080, tuning: Tuning | None = None) -> np.ndarray:
        """The ship block's strokes level with the icons; the hull's pips sit 51 px higher."""
        world = World(seed=1, tuning=tuning)
        world.lives = lives
        s = h / 1080.0
        y = h - screens.MARGIN * s - 13 * s
        rows = screens.cat(screens._ship_block(world, w, h, 0.0))
        return rows[(np.abs(rows[:, [1, 3]] - y) <= 14 * s).all(axis=1)]

    def test_one_icon_a_ship_up_to_the_cap(self):
        for lives in range(screens.SHIPS_SHOWN + 1):
            self.assertEqual(len(self.row(lives)), self.ICON * lives, f"{lives} ships")

    def test_past_the_cap_the_rest_are_counted(self):
        n = screens.SHIPS_SHOWN
        m, y = float(screens.MARGIN), 1080.0 - screens.MARGIN - 13.0
        for lives in (n + 1, 26, 53, 999):
            row = self.row(lives)
            self.assertEqual(len(row), self.ICON * n + len(hud.text(f"+{lives - n}", 0.0, 0.0, 20.0, screens.CYAN)),
                             f"{lives} ships")
            np.testing.assert_array_equal(row[self.ICON * n:],
                                          hud.text(f"+{lives - n}", m + n * 32, y - 10, 20, screens.CYAN),
                                          f"{lives} ships: the count follows the last icon")

    def test_a_long_runs_row_stays_clear_of_the_bottom_right(self):
        for w, h in SIZES:
            s = h / 1080.0
            for level in difficulty.LEVELS:
                tuning = difficulty.tuning_for(level)
                none = World(seed=1, tuning=tuning)
                none.lives = 0
                rest = screens.play_hud(none, 0, "newtonian", w, h, 0.0)       # the longest flight's name
                corner = rest[(rest[:, [0, 2]].min(axis=1) > w / 2) & (rest[:, [1, 3]].min(axis=1) > h - 100 * s)]
                self.assertGreater(len(corner), 0, "the level's name and the flight line")
                left = float((corner[:, [0, 2]] - corner[:, 4:5]).min())
                for lives in (screens.SHIPS_SHOWN, 26, 53, 999):
                    row = self.row(lives, w, h, tuning)
                    right = float((row[:, [0, 2]] + row[:, 4:5]).max())
                    self.assertLess(right, left - 100 * s, f"{lives} ships at {w}x{h}, {level.name}")


class Hangar(unittest.TestCase):
    def test_choices_wrap_around(self):
        h = screens.Hangar()
        self.assertEqual(h.chosen_level, difficulty.PILOT)
        self.assertEqual(h.chosen_ship, ships.DEFAULT)
        h.change(screens.ROW_DIFFICULTY, -1, 1.0)
        self.assertEqual(h.chosen_level, difficulty.CADET)
        h.change(screens.ROW_DIFFICULTY, -1, 2.0)
        self.assertEqual(h.chosen_level, difficulty.EVENT_HORIZON)
        h.change(screens.ROW_SHIP, -1, 3.0)
        self.assertEqual((h.row, h.chosen_ship, h.changed), (screens.ROW_SHIP, ships.STYLES[-1], 3.0))
        h.move_row(1)
        self.assertEqual(h.row, screens.VOLUME_ROW, "the music's volume comes after the ship")
        h.move_row(1)
        self.assertEqual(h.row, screens.VOLUME_ROW + 1, "then the effects', the last row")
        h.move_row(1)
        self.assertEqual(h.row, 0)

    def test_clicks_land_where_the_menu_is_drawn(self):
        for w, h in SIZES:
            rows = screens.menu_rows(w, h)
            for i, r in enumerate(rows):
                self.assertEqual(screens.menu_hit(r.left_x, r.middle, w, h), (i, -1))
                self.assertEqual(screens.menu_hit(r.right_x, r.middle, w, h), (i, 1))
                self.assertEqual(screens.menu_hit(r.value_x, r.middle, w, h), (i, 1))     # the value steps on
                self.assertEqual(screens.menu_hit(r.label_x - 20, r.middle, w, h), (i, 0))
            self.assertIsNone(screens.menu_hit(w / 2, h * 0.3, w, h))                    # elsewhere starts the run
            self.assertIsNone(screens.menu_hit(w / 2, h * screens.MENU_PROMPT + 5, w, h))

    def test_a_press_anywhere_on_the_menu_starts_no_run(self):
        """Between the ship row and the first slider's reach there was a strip 2 to 3 px tall where
        a press landed on nothing and started a run, and the same on each slider's level. The
        whole block counts as the menu (over_menu); the start prompt still starts a run."""
        for w, h in SIZES:
            s = h / 1080.0
            rows, sliders = screens.menu_rows(w, h), screens.title_sliders(w, h)
            top, bottom = rows[0].band[0], sliders[-1].middle + sliders[-1].hit
            gap = (rows[-1].band[1] + sliders[0].middle - sliders[0].hit) / 2
            self.assertIsNone(screens.menu_hit(w / 2, gap, w, h), "the strip is on no row...")
            self.assertFalse(screens.over_sliders(sliders, w / 2, gap), "...and on no slider")
            levels = max(extent(screens.slider_hud(sl, "music", screens.VOLUME_STEPS, muted, False, s)[-1])[2]
                         for sl in sliders for muted in (False, True))     # "100%" or "MUTED", as drawn
            for py in np.arange(top, bottom, 0.25):
                for px in (sliders[0].row_left, rows[0].label_x - 20 * s, w / 2, rows[0].right_x, levels):
                    self.assertTrue(screens.over_menu(px, py, w, h), f"{w}x{h}: a press at ({px:.1f}, {py:.2f})")
            self.assertFalse(screens.over_menu(w / 2, top - 1, w, h))
            self.assertFalse(screens.over_menu(w / 2, bottom + 1, w, h))
            self.assertFalse(screens.over_menu(sliders[0].row_left - 1, gap, w, h))
            box_left, _, _ = screens.preview_box(w, h)
            self.assertLess(levels, box_left)
            self.assertFalse(screens.over_menu(box_left + 1, gap, w, h), "it ends at the ship's preview, whose presses "
                                                                         "are menu_hit's")
            self.assertFalse(screens.over_menu(w / 2, h * screens.MENU_PROMPT + 5, w, h), "the prompt still starts a run")

    def test_the_chosen_ship_circles_the_hole(self):
        h = screens.Hangar()
        for ship in range(len(ships.STYLES)):
            h.ship = ship
            for now in (0.0, 7.5, 21.0):
                rows = screens.hangar_plane(h, now)
                self.assertTrue(np.isfinite(rows).all())
                self.assertEqual(rows.shape[1], 15)
                body = rows[-1]
                self.assertAlmostEqual(math.hypot(body[0], body[1]), screens.HANGAR_ORBIT, delta=6.0)

    def test_the_circling_ship_hides_as_it_passes_nearest_the_camera(self):
        """Near the title camera it would cross the tagline; far from it, it shows."""
        h = screens.Hangar()

        def off_near(now: float) -> float:          # radians between the ship and the orbit's nearest point
            cam = screens.title_view(now).pos
            a = 2.0 * math.pi * now / screens.HANGAR_PERIOD
            return abs((a - math.atan2(cam.z, cam.x) + math.pi) % (2.0 * math.pi) - math.pi)

        times = np.linspace(0.0, 4.0 * screens.HANGAR_PERIOD, 4001)
        gaps = np.array([off_near(t) for t in times])
        nearest, farthest = times[np.argmin(gaps)], times[np.argmax(gaps)]
        n_body = len(ships.draw(ships.DEFAULT, 0.0, 0.0, 0.0))
        near = screens.hangar_plane(h, nearest)[-n_body:]
        far = screens.hangar_plane(h, farthest)[-n_body:]
        self.assertLess(float(np.abs(near[:, 6:9]).max()), 1e-6)
        self.assertLess(float(near[:, 9].max()), 1e-6, "no dark silhouette left behind either")
        self.assertGreater(float(far[:, 6:9].max()), 0.5)

    def test_the_circling_ships_trail_is_one_smooth_ribbon(self):
        rows = screens.hangar_plane(screens.Hangar(), 3.0)
        trail = rows[rows[:, 5] == scene.STROKE]
        self.assertEqual(len(trail), screens.HANGAR_TRAIL_POINTS - 1)
        ends = trail[:, 0:2] + np.stack([np.cos(trail[:, 4]), np.sin(trail[:, 4])], axis=1) * trail[:, 2:3]
        starts = trail[:, 0:2] - np.stack([np.cos(trail[:, 4]), np.sin(trail[:, 4])], axis=1) * trail[:, 2:3]
        np.testing.assert_allclose(ends[:-1], starts[1:], atol=1e-4, err_msg="each piece ends where the next starts")


def extent(rows: np.ndarray) -> tuple[float, float, float, float]:
    """The box around some HUD strokes, their widths included: left, top, right, bottom."""
    r = rows[:, 4]
    x, y = rows[:, [0, 2]], rows[:, [1, 3]]
    return (float((x.min(axis=1) - r).min()), float((y.min(axis=1) - r).min()),
            float((x.max(axis=1) + r).max()), float((y.max(axis=1) + r).max()))


class VolumeSliders(unittest.TestCase):
    """The music and effects sliders: the title menu's last two rows, and on the pause screen."""

    def test_they_stop_at_their_ends_and_leave_the_ship_alone(self):
        h = screens.Hangar()
        music, effects = screens.VOLUME_ROW, screens.VOLUME_ROW + 1
        self.assertEqual(h.volumes, [screens.VOLUME_STEPS] * 2, "full to start with: the mix as it was")
        h.change(music, 1, 5.0)
        self.assertEqual((h.row, h.volumes), (music, [10, 10]), "no wrapping round to 0")
        h.change(effects, -3, 6.0)
        self.assertEqual((h.row, h.volumes), (effects, [10, 7]), "each row moves its own slider")
        self.assertEqual((h.changed, h.chosen_level, h.chosen_ship), (-math.inf, difficulty.PILOT, ships.DEFAULT),
                         "a change of volume neither flashes the ship nor changes another row")
        h.set_volume(0, -5)
        h.set_volume(1, 99)
        self.assertEqual(h.volumes, [0, screens.VOLUME_STEPS])
        self.assertEqual(screens.Hangar().volumes, [screens.VOLUME_STEPS] * 2, "each hangar has its own volumes")

    def test_on_the_title_they_sit_between_the_ship_row_and_the_start_prompt(self):
        for w, h in SIZES:
            s = h / 1080.0
            sliders = screens.title_sliders(w, h)
            ship = screens.menu_rows(w, h)[screens.ROW_SHIP]
            blurb_bottom = ship.top + (screens.MENU_VALUE + 16 + screens.MENU_BLURB) * s
            box_left, box_top, size = screens.preview_box(w, h)
            drawn = []
            for i, sl in enumerate(sliders):
                for muted in (False, True):
                    rows = screens.cat(screens.slider_hud(sl, screens.VOLUMES[i], screens.VOLUME_STEPS, muted, True, s))
                    left, top, right, bottom = extent(rows)
                    self.assertGreater(top, blurb_bottom + 8 * s, "clear of the ship's blurb")
                    self.assertLess(bottom, h * screens.MENU_PROMPT - 8 * s, "clear of the start prompt")
                    self.assertTrue(right < box_left or top > box_top + size, "clear of the ship's preview")
                drawn.append((top, bottom))
                self.assertIsNone(screens.slider_hit(sl, w / 2, h * screens.MENU_PROMPT + 5), "the prompt still starts a run")
                self.assertIsNone(screens.menu_hit(w / 2, sl.middle, w, h), "the menu's own clicks leave it alone")
            first, second = sliders
            self.assertGreater(first.middle - first.hit, ship.band[1], "their presses don't reach the ship row's...")
            self.assertLess(first.middle + first.hit, second.middle - second.hit, "...or each other's")
            self.assertLess(drawn[0][1], drawn[1][0], "one is drawn above the other")
            controls_bottom = h * screens.MENU_PROMPT + (screens.MENU_CONTROLS + screens.SMALL) * s
            self.assertLess(controls_bottom, h - (screens.MARGIN + screens.SMALL) * s,
                            "the controls line ends above the line along the bottom")

    def test_presses_land_where_they_are_drawn(self):
        for w, h in SIZES:
            for sliders in (screens.title_sliders(w, h), screens.pause_sliders(w, h)):
                first, second = sliders
                self.assertLess(first.middle + first.hit, second.middle - second.hit, "no press lands on both")
                between = (first.middle + second.middle) / 2
                self.assertEqual([screens.slider_hit(sl, first.left, between) for sl in sliders], [None, None])
                self.assertTrue(screens.over_sliders(sliders, first.left, between),
                                "a press between them lands on neither, but it is still on them: it starts no run")
                self.assertFalse(screens.over_sliders(sliders, first.left, first.middle - first.hit - 1))
                self.assertFalse(screens.over_sliders(sliders, first.right_x + first.hit + 1, between))
            self.assertFalse(screens.over_sliders(screens.title_sliders(w, h), w / 2, h * screens.MENU_PROMPT + 5),
                             "the prompt still starts a run")
            for sl in (*screens.title_sliders(w, h), *screens.pause_sliders(w, h)):
                y = sl.middle
                self.assertEqual(screens.slider_hit(sl, sl.left_x, y), (-1, None))
                self.assertEqual(screens.slider_hit(sl, sl.right_x, y + sl.hit * 0.9), (1, None))
                self.assertEqual(screens.slider_hit(sl, sl.left, y), (0, 0.0))
                self.assertEqual(screens.slider_hit(sl, sl.right, y), (0, 1.0))
                self.assertAlmostEqual(screens.slider_hit(sl, (sl.left + sl.right) / 2, y)[1], 0.5)
                self.assertEqual(screens.slider_hit(sl, sl.label_x - 10, y), (0, None), "the label picks the row")
                self.assertIsNone(screens.slider_hit(sl, sl.left, y - sl.hit - 1))
                self.assertIsNone(screens.slider_hit(sl, sl.right_x + sl.hit + 1, y))
                self.assertEqual(screens.slider_share(sl, sl.left - 500), 0.0, "a drag past an end holds there")
                self.assertEqual(screens.slider_share(sl, sl.right + 500), 1.0)

    def test_each_shows_its_name_its_level_and_the_mute(self):
        sl, s = screens.title_sliders(1920, 1080)[0], 1.0

        def lit_length(volume: int) -> float:
            rows = screens.cat(screens.slider_hud(sl, "music", volume, False, True, s))
            bars = rows[(rows[:, 1] == rows[:, 3]) & np.isclose(rows[:, 0], sl.left)]   # the track and the lit part
            return float((bars[:, 2] - bars[:, 0]).min()) if len(bars) > 1 else 0.0

        self.assertAlmostEqual(lit_length(screens.VOLUME_STEPS), sl.right - sl.left, places=3)
        self.assertAlmostEqual(lit_length(3), 0.3 * (sl.right - sl.left), places=3)
        self.assertEqual(lit_length(0), 0.0)
        label = lambda text: len(hud.text(text, 0, 0, screens.LABEL, screens.DIM))    # noqa: E731
        level = lambda text: len(hud.text(text, 0, 0, screens.SMALL, screens.DIM))    # noqa: E731
        rows = screens.cat(screens.slider_hud(sl, "music", 7, False, True, s))
        other = screens.cat(screens.slider_hud(sl, "effects", 7, False, True, s))
        self.assertEqual(len(other) - len(rows), label("EFFECTS") - label("MUSIC"), "each is named")
        muted = screens.cat(screens.slider_hud(sl, "music", 7, True, True, s))
        self.assertEqual(len(muted) - len(rows), level("MUTED") - level("70%"))
        self.assertTrue(np.allclose(muted[-level("MUTED"):, 8:11], screens.RED), "MUTED is written in red")

    def test_the_pause_screen_lights_the_chosen_one(self):
        world = World(seed=1)

        def lit(chosen: int) -> list[float]:
            rows = screens.pause_hud(world, 0, "orbital", "north", (50.0, 30.0), 1920, 1080, 0.0, chosen=chosen)
            light = rows[:, 8:11].max(axis=1) * rows[:, 11]                 # colour times fade
            return [float(light[np.isclose(rows[:, 1], sl.middle) & np.isclose(rows[:, 3], sl.middle)].max())
                    for sl in screens.pause_sliders(1920, 1080)]          # the brightest stroke along each track

        self.assertGreater(lit(0)[0], lit(0)[1])
        self.assertGreater(lit(1)[1], lit(1)[0])

    def test_what_isnt_chosen_is_dimmed_but_keeps_its_dark_backing(self):
        """A fade thins a stroke's dark backing as well (hud.frag), and the faded labels of the
        rows not chosen sank into the bright nebula behind the menu at 1280x720. So they are drawn
        in a dimmer colour at full strength, on the title and the pause screen alike."""
        world = World(seed=1)

        def drawn_at(rows: np.ndarray, like: np.ndarray) -> np.ndarray:
            """The strokes of rows drawn exactly where like's are, whatever their colour and fade."""
            at = {tuple(r) for r in like[:, :4].round(3)}
            return rows[np.array([tuple(r) in at for r in rows[:, :4].round(3)])]

        for w, h in SIZES:
            s = h / 1080.0
            ship, music = screens.menu_rows(w, h)[screens.ROW_SHIP], screens.title_sliders(w, h)[0]
            title = screens.title_hud(screens.Hangar(row=0), 0, "orbital", w, h, 0.0)      # the first row chosen
            paused = screens.pause_hud(world, 0, "orbital", "north", (50.0, 30.0), w, h, 0.0, chosen=1)
            pause_music = screens.pause_sliders(w, h)[0]
            for rows, text, right, middle in ((title, screens.MENU_ROWS[screens.ROW_SHIP], ship.label_x, ship.middle),
                                              (title, "MUSIC", music.label_x, music.middle),
                                              (paused, "MUSIC", pause_music.label_x, pause_music.middle)):
                like = hud.text(text, right, middle - screens.LABEL * s * 0.5, screens.LABEL * s, screens.DIM, "right")
                label = drawn_at(rows, like)
                self.assertEqual(len(label), len(like), f"{text} at {w}x{h}")
                self.assertTrue((label[:, 11] == 1.0).all(), f"{text}: drawn at full strength")
                np.testing.assert_allclose(label[:, 8:11], np.tile(np.multiply(screens.DIM, screens.MENU_UNCHOSEN),
                                                                   (len(label), 1)), rtol=1e-6, err_msg=f"{text}: dimmed")


class ShipPreview(unittest.TestCase):
    """The chosen ship drawn big beside the menu (screens.hangar_inset, drawn as a plane.Inset)."""

    def test_the_box_is_clear_of_the_menu_and_inside_the_image(self):
        def half_width(text: str, size: float) -> float:
            segs = font.layout(text, 0.0, 0.0, size, "center")
            return float(np.abs(segs[:, [0, 2]]).max())

        blurb = max(half_width(c.blurb, screens.MENU_BLURB) for c in (*difficulty.LEVELS, *ships.STYLES))
        tagline = half_width(screens.TAGLINE, 20)
        for w, h in SIZES:
            s = h / 1080.0
            left, top, size = screens.preview_box(w, h)
            self.assertGreater(left, w / 2 + blurb * s + 20 * s, "past the longest blurb")
            rows = screens.menu_rows(w, h)
            self.assertGreater(left, max(r.right_x for r in rows) + screens.MENU_HIT * s, "past the arrows' click zones")
            self.assertGreater(left, w / 2 + tagline * s)
            self.assertLess(top + size, h * screens.MENU_PROMPT, "above the start prompt")
            self.assertGreater(top, 0.0)
            self.assertLess(left + size, w)

    def test_every_ship_fits_inside_its_box(self):
        """Anything reaching past PREVIEW_HALF would be cut off in a hard square by the box."""
        for i in range(len(ships.STYLES)):
            for row in (0, screens.ROW_SHIP):
                h = screens.Hangar(row=row, ship=i)
                for now in (0.0, 2.2, 4.5, 6.8):
                    for changed in (now, now - 0.3, -math.inf):     # just changed: spun and flaring
                        h.changed = changed
                        rows = screens.hangar_inset(h, now, 1920, 1080).rows
                        self.assertTrue(np.isfinite(rows).all())
                        ring = rows[:, 5] == scene.RING
                        size = np.where(ring, rows[:, 2] + rows[:, 3], np.maximum(rows[:, 2], rows[:, 3]))
                        reach = np.hypot(rows[:, 0], rows[:, 1]) + size + rows[:, 11]
                        self.assertLessEqual(float(reach.max()), screens.PREVIEW_HALF,
                                             f"{ships.STYLES[i].name} at {now}, changed {changed}")

    def test_it_is_brightest_while_the_ship_row_is_chosen(self):
        on = screens.hangar_inset(screens.Hangar(row=screens.ROW_SHIP), 1.0, 1920, 1080).rows
        off = screens.hangar_inset(screens.Hangar(row=0), 1.0, 1920, 1080).rows
        self.assertGreater(float(on[:, 6:9].max()), float(off[:, 6:9].max()))

    def test_a_click_on_it_shows_the_next_ship(self):
        for w, h in SIZES:
            left, top, size = screens.preview_box(w, h)
            self.assertEqual(screens.menu_hit(left + size / 2, top + size / 2, w, h), (screens.ROW_SHIP, 1))
            self.assertEqual(screens.menu_hit(left + 2, top + 2, w, h), (screens.ROW_SHIP, 1))
            self.assertIsNone(screens.menu_hit(left + size + 5, top + size / 2, w, h))


class TitleFall(unittest.TestCase):
    def test_the_letters_fall_in(self):
        world = World(seed=1, tuning=Tuning())
        fall = screens.TitleFall(world, np.random.default_rng(0))
        n = len(fall.mid)
        r0 = np.hypot(*fall.mid.T).mean()
        for _ in range(int(3.0 / (4 * DT))):
            fall.update(4 * DT, world)
        r1 = np.hypot(*fall.mid[fall.alive].T).mean() if fall.alive.any() else 0.0
        self.assertLess(r1, r0)
        while not fall.done:
            fall.update(4 * DT, world)
        self.assertTrue(np.isfinite(fall.mid).all())
        self.assertGreater(n - int(fall.alive.sum()), n // 2, "most strokes should end up in the hole")
        self.assertEqual(len(fall.rows()), 0)


class EventPoints(unittest.TestCase):
    def test_kills_swallows_and_clears_carry_their_points(self):
        world = World(seed=2, tuning=Tuning(invincible=True))
        events = []
        for _ in range(int(40 * STEP_RATE)):
            world.step(autopilot(world))
            events += world.events
        scored = [e for e in events if e.kind in ("kill", "swallow", "wave_clear")]
        self.assertTrue(any(e.kind == "kill" for e in scored) and any(e.kind == "wave_clear" for e in scored))
        for e in scored:
            if e.kind == "wave_clear":
                self.assertEqual(e.points, world.tuning.wave_clear_bonus * int(e.value))
            elif e.kind == "kill" and e.points == 0:
                pass                                         # rammed the ship: destroyed, but scores nothing
            else:
                base = STATS[int(e.value)].score
                if e.kind == "swallow":
                    base = int(base * world.tuning.swallow_bonus)
                self.assertEqual(e.points % base, 0, e)
                self.assertTrue(1 <= e.points // base <= world.tuning.max_multiplier, e)
        bonus = sum(e.points for e in scored)
        self.assertEqual(bonus, world.score)                 # every point scored shows in some event


if __name__ == "__main__":
    unittest.main()
