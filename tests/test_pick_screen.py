"""Checks the upgrade pick screen's layout, without opening a window.

Run from the project folder:
    .venv\\Scripts\\python.exe -m unittest tests.test_pick_screen -v
"""
import pathlib
import sys
import unittest

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from infall import screens  # noqa: E402
from infall.render import font  # noqa: E402
from infall.sim import sectors, upgrades  # noqa: E402
from infall.sim.world import World  # noqa: E402

SIZES = ((1920, 1080), (1680, 1050), (1280, 720), (2560, 1440))


def inside(rows: np.ndarray, width: int, height: int) -> bool:
    """Every stroke, with its width, lies inside the image."""
    if not len(rows):
        return True
    x = rows[:, [0, 2]]
    y = rows[:, [1, 3]]
    r = rows[:, 4:5]
    return bool((x - r >= 0).all() and (x + r <= width).all() and (y - r >= 0).all() and (y + r <= height).all())


def band(height: int) -> tuple[float, float]:
    """The middle band the pick screen has to stay inside: under the clear-banner, above the tips."""
    s = height / 1080.0
    return 0.2 * height + 110.0 * s, height - 120.0 * s


def in_band(rows: np.ndarray, width: int, height: int) -> bool:
    if not inside(rows, width, height):
        return False
    if not len(rows):
        return True
    top, bot = band(height)
    y = rows[:, [1, 3]]
    r = rows[:, 4:5]
    return bool((y - r >= top).all() and (y + r <= bot).all())


def in_rect(rows: np.ndarray, rect: tuple[float, float, float, float]) -> bool:
    """Every stroke, with its width, lies inside the card."""
    if not len(rows):
        return False
    left, top, right, bottom = rect
    x = rows[:, [0, 2]]
    y = rows[:, [1, 3]]
    rad = rows[:, 4:5]
    return bool((x - rad >= left).all() and (x + rad <= right).all()
                and (y - rad >= top).all() and (y + rad <= bottom).all())


def offer(keys, taken=(), wave=6) -> World:
    """A world standing between sectors, with these offers. Wave 6 is sector 2's first."""
    world = World(seed=1)
    world.director.wave, world.director.state = wave, "intermission"
    world.offers = tuple(keys)
    world.taken = list(taken)
    return world


def reddest(rows: np.ndarray) -> float:
    return float(rows[:, 8].max())


class PickScreen(unittest.TestCase):
    def test_cards_sit_in_a_centred_row_inside_the_band(self):
        for width, height in SIZES:
            top, bot = band(height)
            for n in (1, 2, 3):
                cards = screens.pick_cards(n, width, height)
                self.assertEqual(len(cards), n)
                widths = [c[2] - c[0] for c in cards]
                heights = [c[3] - c[1] for c in cards]
                for w, h in zip(widths, heights):
                    self.assertAlmostEqual(w, widths[0], places=4)
                    self.assertAlmostEqual(h, heights[0], places=4)
                for i, (left, card_top, right, bottom) in enumerate(cards):
                    self.assertGreater(right, left)
                    self.assertGreater(bottom, card_top)
                    self.assertGreaterEqual(left, 0.0)
                    self.assertLessEqual(right, width)
                    self.assertGreaterEqual(card_top, top)
                    self.assertLessEqual(bottom, bot)
                    if i:
                        self.assertGreater(left, cards[i - 1][2])          # a gap, and left to right
                        self.assertAlmostEqual(card_top, cards[0][1], places=4)
                row_left, row_right = cards[0][0], cards[-1][2]
                self.assertAlmostEqual((row_left + row_right) / 2.0, width / 2.0, places=3)

    def test_hit_matches_the_cards(self):
        for width, height in SIZES:
            for n in (1, 2, 3):
                cards = screens.pick_cards(n, width, height)
                for i, (left, top, right, bottom) in enumerate(cards):
                    self.assertEqual(screens.pick_hit(n, (left + right) / 2.0, (top + bottom) / 2.0,
                                                      width, height), i)
                    self.assertEqual(screens.pick_hit(n, left, top, width, height), i)
                    self.assertEqual(screens.pick_hit(n, right, bottom, width, height), i)
                    self.assertIsNone(screens.pick_hit(n, (left + right) / 2.0, top - 3.0, width, height))
                    self.assertIsNone(screens.pick_hit(n, left - 3.0, (top + bottom) / 2.0, width, height))
                    self.assertIsNone(screens.pick_hit(n, right + 3.0, (top + bottom) / 2.0, width, height))
                    self.assertIsNone(screens.pick_hit(n, (left + right) / 2.0, bottom + 3.0, width, height))
                    if i:
                        gap = (cards[i - 1][2] + left) / 2.0
                        self.assertIsNone(screens.pick_hit(n, gap, (top + bottom) / 2.0, width, height))
                self.assertIsNone(screens.pick_hit(n, -20.0, height / 2.0, width, height))
                self.assertIsNone(screens.pick_hit(n, width / 2.0, -20.0, width, height))
                self.assertIsNone(screens.pick_hit(n, width + 20.0, height / 2.0, width, height))
                xs = np.linspace(0.0, width, 97)
                ys = np.linspace(0.0, height, 55)
                for x in xs:
                    for y in ys:
                        expect = None
                        for i, (left, top, right, bottom) in enumerate(cards):
                            if left <= x <= right and top <= y <= bottom:
                                expect = i
                                break
                        self.assertEqual(screens.pick_hit(n, float(x), float(y), width, height), expect)

    def test_hud_rows_stay_in_the_band_and_each_card_holds_its_own(self):
        since = 40.0
        now = since + 1.0                                   # the entrance is over
        keys = [u.key for u in upgrades.UPGRADES]
        for width, height in SIZES:
            for n in (1, 2, 3):
                offers = tuple(keys[i] for i in range(n))
                world = offer(offers)
                cards = screens.pick_cards(n, width, height)
                for chosen in list(range(n)) + [-1]:
                    rows = screens.pick_hud(world, chosen, width, height, now, since)
                    self.assertEqual(rows.dtype, np.float32)
                    self.assertEqual(rows.ndim, 2)
                    self.assertEqual(rows.shape[1], 12)
                    self.assertGreater(len(rows), 0)
                    self.assertTrue(np.isfinite(rows).all())
                    self.assertTrue(in_band(rows, width, height), f"{width}x{height} n={n} chosen={chosen}")
                    for i, key in enumerate(offers):
                        card = screens.pick_card_rows(key, i, chosen, cards[i], height, now, since)
                        self.assertTrue(in_rect(card, cards[i]), f"{key} at {width}x{height}")
                        self.assertGreaterEqual(_count(rows[:, 0:4], card[:, 0:4]), len(card))

    def test_every_upgrade_fits_its_card_at_720p(self):
        width, height = 1280, 720
        s = height / 1080.0
        card = screens.pick_cards(3, width, height)[0]
        inner = (card[2] - card[0]) - 2.0 * screens.PICK_PAD * s
        self.assertGreater(inner, 0.0)
        for upgrade in upgrades.UPGRADES:
            self.assertIn(upgrade.key, screens.PICK_ICONS)
            self.assertLessEqual(font.measure(upgrade.name, screens.PICK_NAME * s), inner, upgrade.key)
            self.assertLessEqual(font.measure(upgrade.blurb, screens.PICK_BLURB * s), inner, upgrade.key)
            for text in (upgrade.name, upgrade.blurb):
                missing = [ch for ch in text if ch not in font.GLYPHS]
                self.assertEqual(missing, [], text)

    def test_only_the_chosen_card_is_highlighted(self):
        since, now = 10.0, 12.0
        offers = ("twin", "heavy", "afterburner")
        for width, height in SIZES:
            cards = screens.pick_cards(len(offers), width, height)
            for chosen in (0, 1, 2, -1):
                tones = [reddest(screens.pick_card_rows(offers[i], i, chosen, cards[i], height, now, since))
                         for i in range(3)]
                if chosen < 0:
                    self.assertAlmostEqual(max(tones), min(tones), places=5)
                else:
                    for i, tone in enumerate(tones):
                        if i == chosen:
                            self.assertGreater(tone, max(tones[j] for j in range(3) if j != i) + 0.08)
                        else:
                            self.assertAlmostEqual(tone, tones[(chosen + 1) % 3], places=5)

    def test_taken_line_is_absent_until_something_is_taken(self):
        since, now = 5.0, 7.0
        bare = offer(("afterburner",))
        self.assertEqual(screens.pick_taken_line(bare), "")
        held = ("twin", "rapid", "heavy", "long", "armour")
        full = offer(("afterburner",), taken=held)
        line = screens.pick_taken_line(full)
        self.assertTrue(line.startswith("TAKEN"))
        for key in held:
            self.assertIn(upgrades.BY_KEY[key].name, line)
        for width, height in SIZES:
            without = screens.pick_hud(bare, 0, width, height, now, since)
            with_ = screens.pick_hud(full, 0, width, height, now, since)
            self.assertGreater(len(with_), len(without))
            self.assertTrue(in_band(without, width, height))
            self.assertTrue(in_band(with_, width, height))

    def test_the_heading_names_the_next_sector_and_then_endless(self):
        between = offer(("twin", "heavy", "afterburner"), wave=6)
        head, nxt = screens.pick_lines(between)
        self.assertEqual(head, "CHOOSE AN UPGRADE")
        self.assertIn("THE DEBRIS BELT", nxt)
        after = offer(("long",), wave=sectors.first_wave(5))       # sector 4 has closed; sector 5 is endless
        head, nxt = screens.pick_lines(after)
        self.assertIn("ENDLESS", nxt)
        self.assertNotIn("THE DEBRIS BELT", nxt)

    def test_the_entrance_settles_by_035_and_only_the_pulse_moves_after(self):
        offers = ("twin", "rapid", "heavy")
        world = offer(offers)
        for width, height in SIZES:
            since = 80.0
            early = screens.pick_hud(world, 0, width, height, since, since)
            settled = screens.pick_hud(world, 0, width, height, since + 0.35, since)
            self.assertGreater(len(settled), 0)
            same = early.shape == settled.shape and np.array_equal(early[:, 0:4], settled[:, 0:4])
            self.assertFalse(same)                                 # at the open, the screen isn't fully in
            for extra in (0.35, 0.5, 1.2, 3.0):
                rows = screens.pick_hud(world, 0, width, height, since + extra, since)
                np.testing.assert_array_equal(rows[:, 0:4], settled[:, 0:4])
            later = screens.pick_hud(world, 0, width, height, since + 1.7, since)
            np.testing.assert_array_equal(later[:, 0:4], settled[:, 0:4])
            self.assertFalse(np.array_equal(later[:, 8:11], settled[:, 8:11]))   # the chosen card throbs

    def test_no_offers_draws_nothing(self):
        world = offer(())
        world.offers = ()
        for width, height in SIZES:
            rows = screens.pick_hud(world, 0, width, height, 3.0, 1.0)
            self.assertEqual(rows.shape, (0, 12))
            self.assertEqual(rows.dtype, np.float32)
            self.assertIsNone(screens.pick_hit(0, width / 2.0, height / 2.0, width, height))


def _count(haystack: np.ndarray, needles: np.ndarray) -> int:
    """How many needle segments sit in the haystack, to the thousandth of a pixel."""
    have = set(tuple(row) for row in np.round(haystack, 3))
    return sum(1 for row in np.round(needles, 3) if tuple(row) in have)


if __name__ == "__main__":
    unittest.main()
