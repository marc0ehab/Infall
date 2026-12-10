"""Checks the title's MODE row (09-12-2026): CAMPAIGN or ENDLESS, chosen like the difficulty and the
ship, taken by each run, kept in settings.json, with a best score for each mode and difficulty; and
the menu's layout with the row in it. No window is opened: the Game here is a bare one, with only
what the title's menu and a run's start read.

Run from the project folder:
    .venv\\Scripts\\python.exe -m unittest tests.test_mode -v
"""
import contextlib
import io
import json
import math
import pathlib
import sys
import tempfile
import types
import unittest

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from infall import app, screens, settings  # noqa: E402
from infall.input.devices import RawInput  # noqa: E402
from infall.render import font, hud, ships  # noqa: E402
from infall.render.camera import CameraRig  # noqa: E402
from infall.render.fx import Fx  # noqa: E402
from infall.render.moments import Moments  # noqa: E402
from infall.sim import difficulty  # noqa: E402
from infall.sim.kinds import BOSS_FALLS, GIANT  # noqa: E402
from infall.sim.tuning import Tuning  # noqa: E402
from infall.sim.world import Event, World  # noqa: E402

SIZES = ((1920, 1080), (1680, 1050), (1280, 720))
MODE, LEVEL, SHIP = screens.ROW_MODE, screens.ROW_DIFFICULTY, screens.ROW_SHIP


def bare_game(width: int = 1920, height: int = 1080, **tuning) -> app.Game:
    """A Game without a window or a renderer: the title's menu and new_run work on it. The cursor is
    taken in image pixels."""
    g = object.__new__(app.Game)
    g.window, g.sound, g.settings_path = None, None, None
    g.renderer = types.SimpleNamespace(width=width, height=height, window_to_image=lambda win, x, y: (x, y))
    g.tuning = Tuning(**tuning)
    g.seed, g.runs, g.clock = 1, 0, 10.0
    g.state, g.state_since = screens.TITLE, 0.0
    g.hangar = screens.Hangar()
    g.messages, g.fx, g.moments, g.rig = screens.Messages(), Fx(), Moments(), CameraRig()
    g.world = g.title_world()
    g.best, g.new_best = {}, False
    g.dragging, g.fall, g.shown_companion = None, None, None
    return g


def keys(g: app.Game, x: int = 0, y: int = 0) -> None:
    """A press of left or right (x) or up or down (y), as hangar_input takes the menu's keys."""
    g.hangar_input(RawInput(), False, (x, y), False)


def click(g: app.Game, px: float, py: float) -> bool:
    """A click at an image pixel; True if it landed on the menu, so it starts no run."""
    return g.hangar_input(RawInput(cursor=(px, py), click=True), True, (0, 0), True)


def extent(rows: np.ndarray) -> tuple[float, float, float, float]:
    """The box around some HUD strokes, their widths included: left, top, right, bottom."""
    r = rows[:, 4]
    x, y = rows[:, [0, 2]], rows[:, [1, 3]]
    return (float((x.min(axis=1) - r).min()), float((y.min(axis=1) - r).min()),
            float((x.max(axis=1) + r).max()), float((y.max(axis=1) + r).max()))


def overlap(a, b) -> bool:
    return a[0] < b[2] and b[0] < a[2] and a[1] < b[3] and b[1] < a[3]


class TheModes(unittest.TestCase):
    def test_campaign_comes_first_and_only_endless_is_endless(self):
        self.assertEqual([m.key for m in screens.MODES], ["campaign", "endless"])
        self.assertEqual([m.endless for m in screens.MODES], [False, True])
        self.assertIs(screens.Hangar().chosen_mode, screens.CAMPAIGN)
        self.assertEqual(screens.MENU_ROWS, ("MODE", "DIFFICULTY", "SHIP"))
        self.assertEqual((MODE, LEVEL, SHIP, screens.VOLUME_ROW), (0, 1, 2, 3))

    def test_a_run_s_tuning_names_its_mode(self):
        self.assertIs(screens.mode_of(Tuning()), screens.CAMPAIGN)
        self.assertIs(screens.mode_of(Tuning(endless=True)), screens.ENDLESS)


class TheRow(unittest.TestCase):
    def test_the_hangar_s_mode_wraps_round_both_ways_and_leaves_the_rest(self):
        h = screens.Hangar(row=SHIP)
        seen = []
        for by in (1, 1, -1, -1):           # (with two modes either way is the other one: a slip of
                                            # change's sign would only show once there is a third)
            h.change(MODE, by, 5.0)
            seen.append(h.chosen_mode.key)
        self.assertEqual(seen, ["endless", "campaign", "endless", "campaign"])
        self.assertEqual(h.row, MODE, "changing it chooses its row")
        self.assertEqual((h.chosen_level, h.chosen_ship, h.volumes),
                         (difficulty.PILOT, ships.DEFAULT, [screens.VOLUME_STEPS] * 2))
        self.assertEqual(h.changed, -math.inf, "a change of mode doesn't flash the ship")

    def test_the_other_rows_still_change_their_own_values(self):
        h = screens.Hangar()
        h.change(LEVEL, 1, 1.0)
        h.change(SHIP, 1, 2.0)
        self.assertEqual((h.chosen_mode, h.chosen_level, h.chosen_ship, h.changed),
                         (screens.CAMPAIGN, difficulty.VETERAN, ships.STYLES[1], 2.0))

    def test_the_keys_on_the_title(self):
        g = bare_game()
        h = g.hangar
        self.assertEqual(h.row, MODE, "the title opens on the mode's row")
        seen = []
        for x in (1, 1, -1, -1):
            keys(g, x=x)
            seen.append(h.chosen_mode.key)
        self.assertEqual(seen, ["endless", "campaign", "endless", "campaign"])
        walked = []
        for _ in range(screens.VOLUME_ROW + len(screens.VOLUMES)):
            keys(g, y=-1)                               # down
            walked.append(h.row)
        self.assertEqual(walked, [LEVEL, SHIP, screens.VOLUME_ROW, screens.VOLUME_ROW + 1, MODE])
        keys(g, y=1)                                    # up from the mode's row: round to the last
        self.assertEqual(h.row, screens.VOLUME_ROW + 1)
        keys(g, y=-1)
        keys(g, x=1)
        self.assertIs(h.chosen_mode, screens.ENDLESS)
        self.assertEqual((h.chosen_level, h.chosen_ship), (difficulty.PILOT, ships.DEFAULT))

    def test_clicks_on_the_title(self):
        for w, ht in SIZES:
            g = bare_game(w, ht)
            h = g.hangar
            h.row = SHIP
            r = screens.menu_rows(w, ht)[MODE]
            seen = []
            for x in (r.right_x, r.value_x, r.left_x, r.left_x):
                self.assertTrue(click(g, x, r.middle), "a click on the row starts no run")
                seen.append(h.chosen_mode.key)
            self.assertEqual(seen, ["endless", "campaign", "endless", "campaign"], f"{w}x{ht}")
            self.assertEqual(h.row, MODE)
            self.assertTrue(click(g, r.label_x - 20, r.middle))
            self.assertIs(h.chosen_mode, screens.CAMPAIGN, "its label picks the row and changes nothing")
            h.row = SHIP
            g.hangar_input(RawInput(cursor=(r.value_x, r.middle)), False, (0, 0), True)
            self.assertEqual(h.row, MODE, "hovering picks the row")
            self.assertEqual((h.chosen_level, h.chosen_ship), (difficulty.PILOT, ships.DEFAULT))


class ARun(unittest.TestCase):
    def test_a_run_takes_its_mode_from_the_hangar(self):
        base = Tuning(flight="arcade")
        for i, mode in enumerate(screens.MODES):
            for level in range(len(difficulty.LEVELS)):
                h = screens.Hangar(mode=i, level=level)
                t = app.run_tuning(h, base)
                self.assertEqual(t.endless, mode.endless, mode.name)
                self.assertEqual(t.difficulty, difficulty.LEVELS[level].key)
                self.assertEqual(t.flight, "arcade", "the game's live changes carry over")
                self.assertIsNot(t, base)
        self.assertFalse(base.endless, "the game's own Tuning is left alone")

    def test_new_run_sets_endless_for_each_mode_whatever_the_game_s_tuning_says(self):
        for was in (False, True):                       # a tool may have set it: the hangar's mode wins
            for i, mode in enumerate(screens.MODES):
                g = bare_game(endless=was)
                g.hangar.mode = i
                g.new_run()
                self.assertEqual(g.state, screens.PLAYING)
                self.assertEqual(g.world.tuning.endless, mode.endless, f"{mode.name}, the game's endless {was}")
                self.assertEqual(g.tuning.endless, was)

    def test_the_title_s_world_is_never_changed_by_the_mode(self):
        g = bare_game()
        g.hangar.mode = screens.MODES.index(screens.ENDLESS)
        g.new_run()                                     # an endless run, then back to the title's world
        self.assertTrue(g.world.tuning.endless)
        self.assertFalse(g.title_world().tuning.endless)
        self.assertFalse(g.tuning.endless)


class BestScores(unittest.TestCase):
    def run_over(self, score: int, **tuning) -> World:
        w = World(seed=1, tuning=Tuning(**tuning))
        w.score, w.game_over = score, True
        return w

    def test_one_for_each_mode_and_difficulty(self):
        best = {}
        self.assertTrue(app.record_best(best, self.run_over(500)))
        self.assertTrue(app.record_best(best, self.run_over(300, endless=True)), "endless has its own")
        self.assertTrue(app.record_best(best, self.run_over(200, difficulty="veteran")), "and so has each level")
        self.assertTrue(app.record_best(best, self.run_over(100, difficulty="veteran", endless=True)))
        self.assertFalse(app.record_best(best, self.run_over(400)), "below the campaign's on Pilot")
        self.assertFalse(app.record_best(best, self.run_over(500)), "equal to it is no new best")
        self.assertTrue(app.record_best(best, self.run_over(350, endless=True)))
        self.assertEqual(best, {("campaign", "pilot"): 500, ("endless", "pilot"): 350,
                                ("campaign", "veteran"): 200, ("endless", "veteran"): 100})

    def test_a_run_started_at_a_later_sector_sets_none(self):
        best = {("campaign", "pilot"): 10}
        for start in (2, 4, 5):
            for endless in (False, True):
                w = self.run_over(9999, start_sector=start, endless=endless)
                self.assertFalse(app.record_best(best, w), f"--sector {start}")
        self.assertEqual(best, {("campaign", "pilot"): 10})
        self.assertTrue(app.record_best(best, self.run_over(9999, campaign=False)), "the classic game has no sectors")

    def test_the_title_reads_the_key_its_run_will_write(self):
        """The title's BEST is read by the hangar's mode and level, a finished run's by its Tuning."""
        for i, mode in enumerate(screens.MODES):
            for j, level in enumerate(difficulty.LEVELS):
                h = screens.Hangar(mode=i, level=j)
                self.assertEqual(app.best_key(app.run_tuning(h, Tuning())), (h.chosen_mode.key, h.chosen_level.key))
                self.assertEqual(app.best_key(app.run_tuning(h, Tuning())), (mode.key, level.key))

    def test_the_game_keeps_them_apart_from_a_run_s_end_to_the_title(self):
        g = bare_game()
        for i, score in ((0, 700), (1, 400)):
            g.hangar.mode = i
            g.new_run()
            g.world.score = score
            self.assertTrue(app.record_best(g.best, g.world))
        self.assertEqual(g.best, {("campaign", "pilot"): 700, ("endless", "pilot"): 400})
        strokes = lambda text: len(hud.text(text, 0, 0, 18, screens.GOLD))      # noqa: E731
        none = len(screens.title_hud(screens.Hangar(level=0), 0, "orbital", 1920, 1080, 0.0))
        for i, shown in ((0, "BEST 700"), (1, "BEST 400")):
            h = screens.Hangar(mode=i, level=0)
            blurbs = len(hud.text(h.chosen_mode.blurb + h.chosen_mode.name, 0, 0, 10, screens.DIM)) - \
                len(hud.text(screens.CAMPAIGN.blurb + screens.CAMPAIGN.name, 0, 0, 10, screens.DIM))
            best = g.best.get((h.chosen_mode.key, "pilot"), 0)
            rows = screens.title_hud(h, best, "orbital", 1920, 1080, 0.0)
            self.assertEqual(len(rows) - none - blurbs, strokes(shown), shown)


class GameWiring(unittest.TestCase):
    """The Game's own reading of these, through app.py: the title's BEST (draw_lists), and the win
    screen's clock and its lock (over_for, can_restart)."""

    def test_the_title_shows_the_best_of_the_mode_and_level_chosen(self):
        for i, mode in enumerate(screens.MODES):
            for j, level in enumerate(difficulty.LEVELS):
                g = bare_game()
                g.show_grid = False
                g.hangar.mode, g.hangar.level = i, j
                g.best = {(mode.key, level.key): 4321}
                _, rows = g.draw_lists(0.0)
                want = screens.title_hud(g.hangar, 4321, g.tuning.flight, 1920, 1080, g.clock, g.muted)
                np.testing.assert_array_equal(rows, want, f"{mode.name}, {level.name}")
                blank = screens.title_hud(g.hangar, 0, g.tuning.flight, 1920, 1080, g.clock, g.muted)
                self.assertNotEqual(len(rows), len(blank), "the BEST line is drawn")

    def over(self, world: World) -> app.Game:
        """A bare game whose run has just ended in `world`."""
        g = bare_game()
        g.world, g.state, g.state_since = world, screens.GAME_OVER, g.clock
        return g

    def test_a_won_game_waits_for_the_giants_banner_then_for_its_lock(self):
        world = World(seed=1, tuning=Tuning(start_sector=4))
        world._win()
        g = self.over(world)
        fall = [Event("boss", 5.0, 5.0, float(BOSS_FALLS), 0), Event("kill", 5.0, 5.0, float(GIANT), 4000)]
        g.messages.feed(fall, world, g.clock - 0.3)             # the Giant fell just before the win
        ends = g.messages.banners_end()
        frame, first, last = 1.0 / 60.0, None, g.over_for()
        while not g.can_restart():
            g.clock += frame
            g.messages.feed([], world, g.clock)
            since = g.over_for()
            self.assertLessEqual(since - last, frame + 1e-9, "its clock keeps pace with the frames")
            last = since
            if first is None and len(screens.game_over_hud(world, 0, False, since, 1920, 1080, g.clock)):
                first = g.clock
            self.assertLess(g.clock - g.state_since, 20.0)
        self.assertIsNotNone(first, "the screen came in before fire could restart")
        self.assertGreaterEqual(first, ends - 1e-6, "after the Giant's banner")
        self.assertAlmostEqual(g.clock - first, screens.WIN_LOCK, delta=2 * frame, msg="and its lock after that")

    def test_a_lost_game_takes_fire_after_its_lock(self):
        world = World(seed=1)
        world.game_over = True
        g = self.over(world)
        g.clock += screens.RESTART_LOCK - 0.01
        self.assertFalse(g.can_restart())
        g.clock += 0.02
        self.assertTrue(g.can_restart())


class Kept(unittest.TestCase):
    """settings.json keeps the mode by its key; every file here is in a folder of the test's own."""

    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.path = pathlib.Path(self.dir.name) / "settings.json"

    def tearDown(self):
        self.dir.cleanup()

    def loaded(self) -> tuple[screens.Hangar, str]:
        h, out = screens.Hangar(), io.StringIO()
        with contextlib.redirect_stdout(out):
            settings.load(self.path, h)
        return h, out.getvalue()

    def test_each_mode_reads_back_the_same(self):
        for i, mode in enumerate(screens.MODES):
            h = screens.Hangar(mode=i, level=2, ship=3, volumes=[4, 9])
            self.assertEqual(settings.of(h)["mode"], mode.key)
            self.assertTrue(settings.save(settings.of(h), self.path))
            self.assertEqual(json.loads(self.path.read_text("utf-8"))["mode"], mode.key)
            back, out = self.loaded()
            self.assertEqual((back.mode, back.level, back.ship, back.volumes), (i, 2, 3, [4, 9]))
            self.assertEqual(out, "", "a good file loads without a word")
        self.assertEqual(settings.VERSION, 1, "a new key is no new format")

    def test_a_missing_mode_is_the_campaign_without_a_word(self):
        """A file from before the mode was kept loads as it did."""
        self.path.write_text('{"version": 1, "difficulty": "veteran", "ship": "halo", "music": 30, "effects": 60}',
                             encoding="utf-8")
        h, out = self.loaded()
        self.assertIs(h.chosen_mode, screens.CAMPAIGN)
        self.assertEqual((h.chosen_level.key, h.chosen_ship.key, h.volumes), ("veteran", "halo", [3, 6]))
        self.assertEqual(out, "")

    def test_a_wrong_mode_is_the_campaign_with_one_line_and_the_rest_is_kept(self):
        for wrong in ('"ENDLESS"', '"forever"', '""', "1", "true", "null", '["endless"]', '{"endless": true}'):
            with self.subTest(mode=wrong):
                raw = '{"mode": %s, "difficulty": "cadet", "ship": "manta", "music": 50}' % wrong
                self.path.write_text(raw, encoding="utf-8")
                h, out = self.loaded()
                self.assertIs(h.chosen_mode, screens.CAMPAIGN)
                self.assertEqual((h.chosen_level.key, h.chosen_ship.key, h.volumes),
                                 ("cadet", "manta", [5, screens.VOLUME_STEPS]))
                self.assertTrue(out.startswith("settings: ") and "mode" in out, out)
                self.assertEqual(out.count("\n"), 1, "one line")
                self.assertEqual(self.path.read_text("utf-8"), raw, "loading leaves the file as it was")

    def test_the_mode_alone_in_a_file(self):
        self.path.write_text('{"mode": "endless"}', encoding="utf-8")
        h, out = self.loaded()
        self.assertIs(h.chosen_mode, screens.ENDLESS)
        self.assertEqual((h.chosen_level, h.chosen_ship, out), (difficulty.PILOT, ships.DEFAULT, ""))


def hangars():
    """The menu at its widest: every mode, every level, the ships with the longest name and line."""
    wide = {max(range(len(ships.STYLES)), key=lambda i: font.measure(ships.STYLES[i].blurb, 10)),
            max(range(len(ships.STYLES)), key=lambda i: font.measure(ships.STYLES[i].name, 10))}
    for mode in range(len(screens.MODES)):
        for level in range(len(difficulty.LEVELS)):
            for ship in wide:
                for row in range(screens.VOLUME_ROW + len(screens.VOLUMES)):
                    yield screens.Hangar(row=row, mode=mode, level=level, ship=ship)


class TheLayout(unittest.TestCase):
    """The menu with three rows, at every size: nothing drawn overlaps, and every press lands on the
    row it is drawn in."""

    def parts(self, h: screens.Hangar, w: int, ht: int) -> dict:
        """The title's strokes, sorted into the tagline, each row, the sliders and the rest."""
        s = ht / 1080.0
        rows = screens.title_hud(h, 1_234_567, "newtonian", w, ht, 0.0, muted=True)
        bands = [r.band for r in screens.menu_rows(w, ht)]
        y = rows[:, [1, 3]]
        out = {"tagline": rows[(y.max(axis=1) < bands[0][0]) & (y.min(axis=1) > ht * 0.5)]}
        for i, (lo, hi) in enumerate(bands):
            out[i] = rows[(y.min(axis=1) >= lo) & (y.max(axis=1) < hi)]
        prompt = ht * screens.MENU_PROMPT
        out["sliders"] = rows[(y.min(axis=1) >= bands[-1][1]) & (y.max(axis=1) < prompt - 4 * s)]
        out["below"] = rows[y.min(axis=1) >= prompt - 4 * s]
        out["top"] = rows[y.max(axis=1) <= ht * 0.5]
        self.assertEqual(sum(len(v) for v in out.values()), len(rows), "every stroke is in one part: none straddles two")
        return out

    def test_nothing_overlaps_at_any_size(self):
        for w, ht in SIZES:
            s = ht / 1080.0
            bands = [r.band for r in screens.menu_rows(w, ht)]
            left, top, size = screens.preview_box(w, ht)
            box = (left, top, left + size, top + size)
            for h in hangars():
                where = f"{w}x{ht}, {h.chosen_mode.name}, {h.chosen_level.name}, {h.chosen_ship.name}, row {h.row}"
                p = self.parts(h, w, ht)
                boxes = {k: extent(v) for k, v in p.items()}
                self.assertEqual(len(p["tagline"]), len(hud.text(screens.TAGLINE, 0, 0, 10, screens.DIM)), where)
                self.assertLess(boxes["tagline"][3], boxes[0][1] - 6 * s, "the tagline ends above the mode's row")
                for i, (lo, hi) in enumerate(bands):
                    self.assertGreater(len(p[i]), 0, where)
                    self.assertGreaterEqual(boxes[i][1], lo, f"row {i} starts inside its band: {where}")
                    self.assertLessEqual(boxes[i][3], hi, f"row {i} ends inside its band: {where}")
                    self.assertFalse(overlap(boxes[i], box), f"row {i} is clear of the ship's preview: {where}")
                    self.assertGreaterEqual(boxes[i][0], 0.0)
                for i in range(len(bands) - 1):
                    self.assertLess(boxes[i][3], boxes[i + 1][1] - 6 * s, f"row {i}'s line ends above row {i + 1}: {where}")
                self.assertLess(boxes[SHIP][3], boxes["sliders"][1] - 6 * s, f"the ship's line ends above the sliders: {where}")
                self.assertLess(boxes["sliders"][3], boxes["below"][1] - 6 * s, f"the sliders end above the prompt: {where}")
                self.assertFalse(overlap(boxes["sliders"], box), f"the sliders are clear of the preview: {where}")
                self.assertFalse(overlap(boxes["tagline"], box), where)
                self.assertLess(boxes["top"][3], boxes["tagline"][1], "BEST is far above")
                self.assertLess(box[3], ht * screens.MENU_PROMPT)
                self.assertLess(box[2], w)

    def test_each_row_shows_its_value_and_its_line(self):
        strokes = lambda text: len(hud.text(text, 0, 0, 10, screens.DIM))      # noqa: E731
        arrows = 2 * len(screens._arrow(0, 0, 1, 10, screens.DIM))
        for h in hangars():
            p = self.parts(h, 1920, 1080)
            for i, chosen in ((MODE, h.chosen_mode), (LEVEL, h.chosen_level), (SHIP, h.chosen_ship)):
                self.assertEqual(len(p[i]), strokes(screens.MENU_ROWS[i]) + strokes(chosen.name) + strokes(chosen.blurb)
                                 + arrows, f"{screens.MENU_ROWS[i]}: {chosen.name}")

    def test_the_row_chosen_is_lit_and_the_others_dimmed(self):
        for chosen in (MODE, LEVEL, SHIP):
            p = self.parts(screens.Hangar(row=chosen), 1920, 1080)
            light = [float(p[i][:, 8:11].max()) for i in (MODE, LEVEL, SHIP)]
            for i in (MODE, LEVEL, SHIP):
                if i != chosen:
                    self.assertLess(light[i], light[chosen], f"row {i} while row {chosen} is chosen")
                self.assertTrue((p[i][:, 11] == 1.0).all(), "dimmed, not faded")

    def test_the_rows_bands_meet_and_never_overlap(self):
        for w, ht in SIZES:
            rows = screens.menu_rows(w, ht)
            self.assertEqual(len(rows), len(screens.MENU_ROWS))
            for a, b in zip(rows, rows[1:]):
                self.assertAlmostEqual(a.band[1], b.band[0], places=6)
                self.assertLess(a.band[0], a.band[1])
            sliders = screens.title_sliders(w, ht)
            self.assertLess(rows[-1].band[1], sliders[0].middle - sliders[0].hit, "the sliders' presses start under the rows")

    def test_every_press_lands_on_the_row_it_is_drawn_in(self):
        for w, ht in SIZES:
            s = ht / 1080.0
            hit = screens.MENU_HIT * s
            rows, sliders = screens.menu_rows(w, ht), screens.title_sliders(w, ht)
            for h in (screens.Hangar(mode=1, level=3, ship=4), screens.Hangar()):
                p = self.parts(h, w, ht)
                for i, r in enumerate(rows):
                    lo, hi = r.band
                    up, down = max(lo, r.middle - hit) + 0.01, min(hi, r.middle + hit) - 0.01
                    for py in (up, r.middle, down):         # the arrows' zones, to their edges
                        for dx in (-hit, 0.0, hit):
                            self.assertEqual(screens.menu_hit(r.left_x + dx * 0.99, py, w, ht), (i, -1), f"{w}x{ht} row {i}")
                            self.assertEqual(screens.menu_hit(r.right_x + dx * 0.99, py, w, ht), (i, 1), f"{w}x{ht} row {i}")
                        self.assertEqual(screens.menu_hit(r.value_x, py, w, ht), (i, 1))
                    left, top, right, bottom = extent(p[i])      # everything drawn in the row, label to arrow
                    for px in np.linspace(left, right, 23):
                        for py in np.linspace(top, bottom, 17):
                            landed = screens.menu_hit(px, py, w, ht)
                            self.assertIsNotNone(landed, f"{w}x{ht} row {i} at ({px:.1f}, {py:.1f})")
                            self.assertEqual(landed[0], i, f"{w}x{ht} row {i} at ({px:.1f}, {py:.1f})")
                            self.assertTrue(screens.over_menu(px, py, w, ht))
                            self.assertEqual([screens.slider_hit(sl, px, py) for sl in sliders], [None, None])
                    for px in (r.left_x, r.value_x, r.right_x):  # a pixel past the band is the neighbour's, or nobody's
                        above, below = screens.menu_hit(px, lo - 0.5, w, ht), screens.menu_hit(px, hi + 0.5, w, ht)
                        self.assertEqual(None if above is None else above[0], i - 1 if i else None)
                        self.assertEqual(None if below is None else below[0], i + 1 if i + 1 < len(rows) else None)
                for j, sl in enumerate(sliders):
                    for px in (sl.label_x - 10 * s, sl.left_x, sl.left, (sl.left + sl.right) / 2, sl.right, sl.right_x):
                        for py in (sl.middle - sl.hit * 0.99, sl.middle, sl.middle + sl.hit * 0.99):
                            self.assertIsNone(screens.menu_hit(px, py, w, ht), "a slider's press is on no row")
                            self.assertEqual([screens.slider_hit(x, px, py) is not None for x in sliders],
                                             [k == j for k in range(len(sliders))])
                            self.assertTrue(screens.over_menu(px, py, w, ht))
                first, last = rows[0], sliders[-1]
                self.assertFalse(screens.over_menu(w / 2, first.band[0] - 1, w, ht), "the tagline is off the menu")
                self.assertFalse(screens.over_menu(w / 2, last.middle + last.hit + 1, w, ht))
                self.assertIsNone(screens.menu_hit(w / 2, ht * screens.MENU_PROMPT + 5, w, ht), "the prompt starts a run")
                self.assertIsNone(screens.menu_hit(w / 2, ht * screens.TAGLINE_TOP + 5 * s, w, ht), "so does the tagline")

    def test_the_preview_is_level_with_the_ship_s_row_and_lit_only_while_it_is_chosen(self):
        for w, ht in SIZES:
            left, top, size = screens.preview_box(w, ht)
            ship = screens.menu_rows(w, ht)[SHIP]
            self.assertTrue(top < ship.middle < top + size, "the ship's value is level with the box")
            self.assertTrue(top <= ship.band[0] and ship.band[1] <= top + size + 1e-6, "its whole row is")
            self.assertEqual(screens.menu_hit(left + size / 2, top + size / 2, w, ht), (SHIP, 1))
            lit = [float(screens.hangar_inset(screens.Hangar(row=row), 1.0, w, ht).rows[:, 6:9].max())
                   for row in range(screens.VOLUME_ROW + len(screens.VOLUMES))]
            for row, light in enumerate(lit):
                if row != SHIP:
                    self.assertLess(light, lit[SHIP], f"row {row}")
                    self.assertAlmostEqual(light, lit[MODE], places=6)

    def test_the_modes_lines_are_no_wider_than_a_row_s_presses_reach(self):
        for w, ht in SIZES:
            s = ht / 1080.0
            left, _, _ = screens.preview_box(w, ht)
            row = screens.menu_rows(w, ht)[MODE]
            for mode in screens.MODES:
                half = font.measure(mode.blurb.upper(), screens.MENU_BLURB * s) / 2.0
                self.assertLess(w / 2 + half + 20 * s, left, mode.name)
                self.assertLess(w / 2 + half, row.right_x + screens.MENU_HIT * s, mode.name)
                self.assertGreater(w / 2 - half, w / 2 - screens.MENU_LEFT * s, mode.name)


if __name__ == "__main__":
    unittest.main()
