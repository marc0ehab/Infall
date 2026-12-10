"""Checks the campaign's win screen (09-12-2026): a won run's game-over screen is the win screen,
a lost run's is the screen it always was, the win screen comes in after its delay, and never while
a banner is up. No window is opened.

Run from the project folder:
    .venv\\Scripts\\python.exe -m unittest tests.test_win_screen -v
"""
import copy
import pathlib
import sys
import unittest

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from infall import screens  # noqa: E402
from infall.render import hud  # noqa: E402
from infall.screens import CYAN, DIM, GOLD, LABEL, LEVEL_COLOUR, RED, WHITE  # noqa: E402
from infall.sim import difficulty, sectors  # noqa: E402
from infall.sim.actions import Actions  # noqa: E402
from infall.sim.kinds import BOSS_FALLS, GIANT, ORBITER, SHADE  # noqa: E402
from infall.sim.tuning import DT, Tuning  # noqa: E402
from infall.sim.world import Event, World  # noqa: E402

SIZES = ((1920, 1080), (1680, 1050), (1280, 720))
FRAME = 1.0 / 60.0
SHOWN = screens.WIN_DELAY + 0.9 * screens.WIN_LOCK      # the entrance is over; the prompt isn't up yet


def won_world(start_sector: int = 4, level: str = "pilot", seed: int = 3) -> tuple[World, list]:
    """A campaign won the quick way: started at a late sector, every enemy removed as it comes in.
    The ship sits still, so the hazards may take it: it never runs out of ships (on Event Horizon
    the first loss would end the run). Returns the world and each step's events."""
    world = World(seed=seed, tuning=difficulty.tuning_for(difficulty.by_key(level), Tuning(start_sector=start_sector)))
    steps = []
    for _ in range(200_000):
        world.enemies.kill(world.enemies.live())
        world.lives = max(world.lives, 2)
        world.step(Actions(pick=0))
        steps.append(list(world.events))
        if world.game_over:
            assert world.won, "the run was lost"
            return world, steps
    raise AssertionError("the campaign was never won")


def lost_world(level: str = "pilot", wave: int = 7, **tuning) -> World:
    world = World(seed=1, tuning=difficulty.tuning_for(difficulty.by_key(level), Tuning(**tuning)))
    world.director.wave, world.director.state = wave, "fighting"
    world.score, world.kills, world.swallowed = 123_456, 77, 9
    world.game_over = True
    return world


def old_game_over(world: World, best: int, new_best: bool, since: float, width: int, height: int,
                  now: float) -> np.ndarray:
    """The game-over screen as it was before the win screen (3cb1b35), for a run that wasn't won."""
    s = height / 1080.0
    f = max(0.0, min(1.0, (since - screens.GAME_OVER_DELAY) / 0.5))
    if f <= 0.0:
        return hud.empty()
    y = height * 0.3
    level = difficulty.by_key(world.tuning.difficulty)
    out = [hud.text("GAME OVER", width / 2, y, 76 * s, RED, "center", f, weight=1.1),
           hud.text(level.name, width / 2, y - 40 * s, LABEL * s, LEVEL_COLOUR[level.key], "center", f),
           hud.text(f"{world.score:,}", width / 2, y + 120 * s, 44 * s, WHITE, "center", f)]
    if new_best:
        out.append(hud.text("NEW BEST", width / 2, y + 190 * s, 22 * s, GOLD, "center", f * screens.pulse(now)))
    elif best > 0:
        out.append(hud.text(f"BEST {best:,}", width / 2, y + 190 * s, 20 * s, DIM, "center", f))
    reached = screens.wave_reached(world)
    stats = f"WAVE {reached}     KILLS {world.kills}     LURED IN {world.swallowed}"
    if world.tuning.campaign and world.tuning.waves:
        stats = f"{sectors.label(sectors.number_of(reached))}     {stats}"
    out.append(hud.text(stats, width / 2, y + 240 * s, 16 * s, DIM, "center", f))
    if since > screens.RESTART_LOCK:
        out.append(hud.text("CLICK OR PRESS SPACE TO PLAY AGAIN     ESC FOR THE TITLE", width / 2, height * 0.76,
                            20 * s, CYAN, "center", f * screens.pulse(now)))
    return screens.cat(out)


def drawn(rows: np.ndarray, text: np.ndarray) -> bool:
    """Whether text's strokes are all among rows, where text puts them (colour and fade aside)."""
    at = {tuple(r) for r in rows[:, :4].round(2)}
    return len(text) > 0 and all(tuple(r) in at for r in text[:, :4].round(2))


def extent(rows: np.ndarray) -> tuple[float, float, float, float]:
    r = rows[:, 4]
    x, y = rows[:, [0, 2]], rows[:, [1, 3]]
    return (float((x.min(axis=1) - r).min()), float((y.min(axis=1) - r).min()),
            float((x.max(axis=1) + r).max()), float((y.max(axis=1) + r).max()))


def strokes(text: str) -> int:
    return len(hud.text(text, 0, 0, 10, WHITE))


class ALostRun(unittest.TestCase):
    def test_its_screen_is_row_for_row_what_it_was(self):
        worlds = [lost_world(), lost_world("event_horizon", 20), lost_world(endless=True, wave=33),
                  lost_world(campaign=False), lost_world(waves=False), lost_world(start_sector=3, wave=14)]
        for world in worlds:
            self.assertFalse(world.won)
            for w, h in SIZES:
                for best, new_best in ((0, False), (99_999, False), (123_456, True)):
                    for since in (0.0, screens.GAME_OVER_DELAY, screens.GAME_OVER_DELAY + 0.2, screens.RESTART_LOCK,
                                  screens.RESTART_LOCK + 0.1, screens.WIN_DELAY + 0.1, 5.0, 60.0):
                        for now in (0.0, 3.3):
                            np.testing.assert_array_equal(
                                screens.game_over_hud(world, best, new_best, since, w, h, now),
                                old_game_over(world, best, new_best, since, w, h, now),
                                f"{world.tuning.difficulty} at {w}x{h}, {since} s")

    def test_its_lock_is_what_it_was(self):
        self.assertEqual(screens.restart_lock(lost_world()), screens.RESTART_LOCK)


class AWonRun(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.world, cls.steps = won_world()
        cls.whole, _ = won_world(start_sector=1)            # a whole campaign, as a player wins it

    def test_the_world_was_won(self):
        for world in (self.world, self.whole):
            self.assertTrue(world.won and world.game_over)
        self.assertEqual(self.whole.tuning.start_sector, 1)
        self.assertEqual(screens.wave_reached(self.whole), 20)

    def test_it_draws_the_win_screen_and_not_the_lost_one(self):
        for w, h in SIZES:
            s = h / 1080.0
            rows = screens.game_over_hud(self.whole, 0, False, SHOWN, w, h, 0.0)
            top = h * screens.WIN_TOP
            title = hud.text(screens.WIN_TITLE_TEXT, w / 2, top + screens.WIN_TITLE_FROM * s, screens.WIN_TITLE * s, GOLD,
                             "center", weight=1.1)
            self.assertTrue(drawn(rows, title), f"its title, at {w}x{h}")
            gold = rows[np.isclose(rows[:, 8:11], GOLD).all(axis=1)]
            self.assertGreaterEqual(len(gold), len(title), "in gold")
            self.assertFalse(np.isclose(rows[:, 8:11], RED).all(axis=1).any(), "nothing in GAME OVER's red")
            lost = old_game_over(self.whole, 0, False, SHOWN, w, h, 0.0)
            self.assertFalse(drawn(rows, lost[:strokes("GAME OVER")]), "no GAME OVER")
            self.assertNotEqual(len(rows), len(lost))
            self.assertGreater(screens.WIN_TITLE, 76, "its title is bigger than GAME OVER's")

    def test_it_shows_the_score_the_best_and_the_runs_numbers(self):
        world = self.whole
        world.score, world.kills, world.swallowed = 258_600, 270, 79
        w, h, s = 1920, 1080, 1.0
        top, cx = h * screens.WIN_TOP, w / 2
        plain = screens.game_over_hud(world, 0, False, SHOWN, w, h, 0.0)
        self.assertTrue(drawn(plain, hud.text("258,600", cx, top + screens.WIN_SCORE_FROM, screens.WIN_SCORE, WHITE,
                                              "center", weight=1.05)), "the score")
        self.assertTrue(drawn(plain, hud.text("ALL FOUR SECTORS CLEARED", cx, top + screens.WIN_SUB_FROM, screens.WIN_SUB,
                                              WHITE, "center")))
        level = hud.text("PILOT", cx, top + screens.WIN_LEVEL_FROM, LABEL, LEVEL_COLOUR["pilot"], "center")
        self.assertTrue(drawn(plain, level), "the level it was won on")
        y = top + screens.WIN_STATS_FROM
        for i, (label, number) in enumerate((("SECTORS", "4"), ("KILLS", "270"), ("LURED IN", "79"))):
            x = cx + (i - 1) * screens.WIN_STAT_STEP
            self.assertTrue(drawn(plain, hud.text(number, x, y, screens.WIN_STAT, WHITE, "center")), label)
            self.assertTrue(drawn(plain, hud.text(label, x, y + screens.WIN_STAT + screens.WIN_STAT_LABEL_GAP, LABEL, DIM,
                                                  "center")), label)
        with_best = screens.game_over_hud(world, 300_000, False, SHOWN, w, h, 0.0)
        self.assertEqual(len(with_best) - len(plain), strokes("CAMPAIGN BEST 300,000"), "the campaign's best")
        new_best = screens.game_over_hud(world, 258_600, True, SHOWN, w, h, 0.0)
        self.assertEqual(len(new_best) - len(plain), strokes("NEW CAMPAIGN BEST"))
        self.assertEqual(len(screens.game_over_hud(world, 0, True, SHOWN, w, h, 0.0)), len(new_best))

    def test_it_names_the_bosses_beaten_from_the_sector_the_run_started_at(self):
        self.assertEqual(screens.bosses_beaten(self.whole), [ORBITER, SHADE, GIANT])
        self.assertEqual(screens.bosses_beaten(self.world), [GIANT], "--sector 4 met only the Giant")
        self.assertEqual(screens.win_cleared_line(self.whole), "ALL FOUR SECTORS CLEARED")
        self.assertEqual(screens.win_cleared_line(self.world), "SECTOR 4 CLEARED")
        self.assertEqual(screens.win_cleared_line(World(seed=1, tuning=Tuning(start_sector=2))), "SECTORS 2 TO 4 CLEARED")
        whole = screens.game_over_hud(self.whole, 0, False, SHOWN, 1920, 1080, 0.0)
        late = screens.game_over_hud(self.world, 0, False, SHOWN, 1920, 1080, 0.0)
        names = strokes("THE ORBITER") + strokes("THE SHADE") + strokes("THE GIANT")
        self.assertGreaterEqual(len(whole), names)
        want = (strokes("THE ORBITER") + strokes("THE SHADE") + strokes("ALL FOUR SECTORS CLEARED")
                - strokes("SECTOR 4 CLEARED") + strokes(f"{self.whole.score:,}") - strokes(f"{self.world.score:,}")
                + strokes(f"{self.whole.kills:,}") - strokes(f"{self.world.kills:,}")
                + strokes(f"{self.whole.swallowed:,}") - strokes(f"{self.world.swallowed:,}")
                + strokes("4") - strokes("1"))
        self.assertEqual(len(whole) - len(late), want)

    def test_it_says_the_ways_on_once_fire_can_take_them(self):
        w, h, s = 1920, 1080, 1.0
        lock = screens.restart_lock(self.whole)
        self.assertEqual(lock, screens.WIN_DELAY + screens.WIN_LOCK)
        endless = hud.text(screens.WIN_ENDLESS_TEXT, w / 2, h * screens.WIN_TOP + screens.WIN_ENDLESS_FROM, LABEL, DIM,
                           "center")
        self.assertIn("ENDLESS", screens.WIN_ENDLESS_TEXT)
        self.assertIn("TITLE", screens.WIN_ENDLESS_TEXT)
        before = screens.game_over_hud(self.whole, 0, False, lock - 0.01, w, h, 0.0)
        after = screens.game_over_hud(self.whole, 0, False, lock + screens.WIN_IN + 0.01, w, h, 0.0)
        self.assertTrue(drawn(before, endless) and drawn(after, endless), "ENDLESS is on the title")
        prompt = "CLICK OR PRESS SPACE TO PLAY AGAIN     ESC FOR THE TITLE"
        self.assertEqual(len(after) - len(before), strokes(prompt), "play again, or the title")
        self.assertGreater(screens.WIN_LOCK, screens.WIN_IN + 6 * screens.WIN_STAGGER, "only once every line is in")

    def test_it_fits_every_size_on_every_level_with_the_biggest_numbers(self):
        for key in LEVEL_COLOUR:
            world, _ = won_world(start_sector=4, level=key)
            world.tuning.start_sector = 1                    # every boss's name, and the longest line
            world.score, world.kills, world.swallowed = 99_999_999, 99_999, 99_999
            for w, h in SIZES:
                s = h / 1080.0
                for best, new_best in ((0, False), (99_999_999, False), (99_999_999, True)):
                    rows = screens.game_over_hud(world, best, new_best, screens.restart_lock(world) + 1.0, w, h, 0.4)
                    left, top, right, bottom = extent(rows)
                    self.assertTrue(left >= 0 and top >= 0 and right <= w and bottom <= h, f"{key} at {w}x{h}")
                    plate = rows[(rows[:, 8:11] == 0.0).all(axis=1)]
                    words = rows[~(rows[:, 8:11] == 0.0).all(axis=1)]
                    pl, pt, pr, pb = extent(plate)
                    wl, wt, wr, wb = extent(words)
                    self.assertTrue(pl < wl and pt < wt and wr < pr and wb < pb, f"every word is on the plate: {key}, {w}x{h}")
                    self.assertAlmostEqual(pl + pr, w, delta=1.0, msg="the plate is centred")
                    self.assertLess(pb, h - (screens.MARGIN + 70) * s, "the plate ends above the tips")

    def test_its_lines_stand_clear_of_each_other(self):
        """Each line's box, built as the screen builds it, ends above the next one's."""
        c = screens
        order = [(c.WIN_RULE_TOP, 0), (c.WIN_LEVEL_FROM, LABEL), (c.WIN_TITLE_FROM, c.WIN_TITLE), (c.WIN_SUB_FROM, c.WIN_SUB),
                 (c.WIN_SCORE_FROM, c.WIN_SCORE), (c.WIN_BEST_FROM, c.WIN_BEST), (c.WIN_STATS_FROM, c.WIN_STAT),
                 (c.WIN_STATS_FROM + c.WIN_STAT + c.WIN_STAT_LABEL_GAP, LABEL), (c.WIN_BOSSES_FROM, LABEL),
                 (c.WIN_BOSSES_FROM + LABEL + c.WIN_STAT_LABEL_GAP, c.WIN_BOSSES), (c.WIN_RULE_BOTTOM, 0),
                 (c.WIN_PROMPT_FROM, c.WIN_PROMPT), (c.WIN_ENDLESS_FROM, LABEL)]
        for (top, size), (below, _) in zip(order, order[1:]):
            self.assertGreaterEqual(below - (top + size), 12, f"the line at {top} and the one at {below}")
        self.assertGreater(c.WIN_RULE_TOP, 20)
        self.assertGreaterEqual(c.WIN_PLATE_H - (c.WIN_ENDLESS_FROM + LABEL), 20)


class ItsEntrance(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.world, cls.steps = won_world()

    def test_nothing_is_drawn_until_the_delay_has_passed(self):
        for since in (0.0, 0.5, screens.GAME_OVER_DELAY + 0.3, screens.RESTART_LOCK + 0.1, screens.WIN_DELAY):
            self.assertEqual(len(screens.game_over_hud(self.world, 0, False, since, 1920, 1080, 0.0)), 0, f"{since} s")
        self.assertGreater(len(screens.game_over_hud(self.world, 0, False, screens.WIN_DELAY + 0.02, 1920, 1080, 0.0)), 0)
        self.assertGreater(screens.WIN_DELAY, screens.GAME_OVER_DELAY, "the win's moment gets longer than a loss's")

    def test_its_lines_come_in_from_the_top_down_and_then_stay_put(self):
        def at(t: float) -> np.ndarray:
            return screens.game_over_hud(self.world, 0, False, screens.WIN_DELAY + t, 1920, 1080, 0.0)

        counts = [len(at(t)) for t in np.arange(0.02, screens.WIN_LOCK, 0.05)]
        self.assertEqual(counts, sorted(counts), "lines are only ever added")
        self.assertLess(counts[0], counts[-1])
        over = screens.WIN_IN + 6 * screens.WIN_STAGGER
        a, b = at(over), at(over + 0.1)
        np.testing.assert_array_equal(a, b, "nothing moves once the entrance is over")
        black = a[:, 8:11].max(axis=1) <= 0.0                       # the plate's strokes, drawn first
        plate = int(black.sum())
        self.assertFalse(black[plate:].any())
        self.assertTrue((a[plate:, 11] >= 0.999).all(), "and every line is fully in")
        # Each line as it starts lies below the ones before it, once all have settled.
        ends = [plate] + [len(at(order * screens.WIN_STAGGER + 0.01)) for order in range(7)]
        tops = [float((a[i:j, [1, 3]].min(axis=1) - a[i:j, 4]).min()) for i, j in zip(ends, ends[1:]) if j > i]
        self.assertGreaterEqual(len(tops), 5)
        self.assertEqual(tops, sorted(tops), "from the top down")
        self.assertEqual(len(set(tops)), len(tops))

    def test_with_no_banner_the_screens_clock_is_the_time_since_the_win(self):
        m = screens.Messages()
        for since in (0.0, 1.0, screens.WIN_DELAY, 9.0):
            self.assertEqual(screens.win_since(since, 50.0 + since, m), since)
        self.assertEqual(m.banners_end(), -np.inf)

    def play(self, before: list, gap: float, also: list = ()) -> tuple[float, float, screens.Messages, float]:
        """Feed `before` (events), then `gap` seconds later the events of the step that won the run
        (and `also`), frame by frame as the game does, until the win screen draws its first stroke.
        Returns the clock time of the win, that of the first stroke, the messages then, and the
        screen's own clock then."""
        m = screens.Messages()
        now = 100.0
        m.feed(before, self.world, now)
        while now < 100.0 + gap - 1e-9:
            now += FRAME
            m.feed([], self.world, now)
        won_at = now
        m.feed(list(self.steps[-1]) + list(also), self.world, now)
        self.assertEqual([e.kind for e in self.steps[-1]][-3:], ["wave_clear", "sector_clear", "won"])
        last = -np.inf                              # held far back, the screen's clock can start below zero
        for _ in range(int(20.0 / FRAME)):
            since = screens.win_since(now - won_at, now, m)
            self.assertGreaterEqual(since, last, "the screen's clock never runs back")
            if last > -np.inf:
                self.assertLessEqual(since - last, FRAME + 1e-9, "nor gains more than a frame a frame")
            last = since
            if len(screens.game_over_hud(self.world, 0, False, since, 1920, 1080, now)):
                self.runs_on_to_its_lock(copy.deepcopy(m), won_at, now, since)
                return won_at, now, m, since
            self.assertLessEqual(since, screens.restart_lock(self.world), "no restart before the screen is up")
            now += FRAME
            m.feed([], self.world, now)
        raise AssertionError("the win screen never came in")

    def runs_on_to_its_lock(self, m: screens.Messages, won_at: float, shown_at: float, since: float) -> None:
        """From the first stroke on, the clock keeps pace with the frames, and fire starts a run
        WIN_LOCK after the first stroke: the whole entrance is seen, whatever banners came before."""
        now, last = shown_at, since
        while since <= screens.restart_lock(self.world):
            now += FRAME
            m.feed([], self.world, now)
            since = screens.win_since(now - won_at, now, m)
            self.assertLessEqual(since - last, FRAME + 1e-9, "the screen's clock gains no more than a frame a frame")
            last = since
            self.assertLess(now - shown_at, 10.0)
        self.assertAlmostEqual(now - shown_at, screens.WIN_LOCK, delta=2 * FRAME,
                               msg="fire starts a run its lock after the first stroke")

    def banner_rows(self, m: screens.Messages, now: float) -> int:
        m.tips = []
        return len(m.hud_rows(now, 1920, 1080))

    def test_the_winning_clear_raises_no_banner_of_its_own(self):
        won_at, shown_at, m, _ = self.play([], 0.0)
        self.assertEqual(m.banners, [])
        self.assertAlmostEqual(shown_at - won_at, screens.WIN_DELAY, delta=2 * FRAME, msg="so it comes at its delay")

    def test_no_banner_is_showing_when_it_comes_in_without_a_boss_just_before(self):
        for before, gap in (([], 0.0), ([Event("wave_start", 0.0, 0.0, 20.0, 0)], 0.3),
                            ([Event("extra_life", 0.0, 0.0, 4.0, 0)], 1.0)):
            won_at, shown_at, m, since = self.play(before, gap)
            self.assertEqual(self.banner_rows(m, shown_at), 0, f"{len(before)} banners {gap} s before the win")
            self.assertGreaterEqual(shown_at - won_at, screens.WIN_DELAY)
            self.assertGreaterEqual(since, screens.WIN_DELAY)

    def test_no_banner_is_showing_when_it_comes_in_with_the_giants_fall_just_before(self):
        fall = [Event("boss", 5.0, 5.0, float(BOSS_FALLS), 0), Event("kill", 5.0, 5.0, float(GIANT), 4000)]
        for gap in (0.0, FRAME, 0.3, 0.9, 1.2, 2.0, 2.5, 4.0):
            for also in ([], [Event("extra_life", 0.0, 0.0, 4.0, 0)]):       # the clear's points earn a ship
                m0 = screens.Messages()
                m0.feed(fall, self.world, 100.0)
                self.assertEqual(m0.banners[-1].text, "THE GIANT BREAKS UP")
                giant_ends = m0.banners_end()
                won_at, shown_at, m, since = self.play(fall, gap, also)
                where = f"the Giant falls {gap:.2f} s before the win"
                self.assertEqual(self.banner_rows(m, shown_at), 0, where)
                self.assertGreaterEqual(shown_at, giant_ends - 1e-6, f"{where}: its banner is read to its end")
                self.assertGreaterEqual(shown_at - won_at, screens.WIN_DELAY - 1e-6, where)
                wait = max(screens.WIN_DELAY, giant_ends - won_at)
                self.assertAlmostEqual(shown_at - won_at, wait, delta=2 * FRAME, msg=f"{where}: and no later than that")

    def test_a_banner_queued_behind_the_giants_holds_it_too(self):
        fall = [Event("boss", 5.0, 5.0, float(BOSS_FALLS), 0), Event("kill", 5.0, 5.0, float(GIANT), 4000),
                Event("extra_life", 0.0, 0.0, 4.0, 0)]             # the Giant's points earn a ship: two banners
        won_at, shown_at, m, _ = self.play(fall, 0.5)
        self.assertEqual(self.banner_rows(m, shown_at), 0)
        self.assertGreaterEqual(shown_at - 100.0, screens.BANNER_MIN + screens.BANNER_TIME - 1e-6)

    def test_through_the_real_events_of_the_run(self):
        """The whole won run's events, fed at the simulation's rate, then the screen's first frame."""
        m = screens.Messages()
        now = 0.0
        for events in self.steps:
            now += DT
            m.feed(events, self.world, now)
        won_at = now
        self.assertNotIn("CAMPAIGN CLEAR", [b.text for b in m.banners])
        while True:
            since = screens.win_since(now - won_at, now, m)
            if len(screens.game_over_hud(self.world, 0, False, since, 1920, 1080, now)):
                break
            now += FRAME
            m.feed([], self.world, now)
            self.assertLess(now - won_at, 20.0)
        self.assertEqual(self.banner_rows(m, now), 0)
        self.assertGreaterEqual(now - won_at, screens.WIN_DELAY)


if __name__ == "__main__":
    unittest.main()
