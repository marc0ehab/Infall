"""Checks the campaign's win and the endless mode's switch (09-12-2026): clearing the fourth sector
wins the run, unless Tuning.endless sends the sectors round again; a run started past the fourth is
endless either way; and nothing before the win changes.

Run from the project folder:
    .venv\\Scripts\\python.exe -m unittest tests.test_win -v
"""
import pathlib
import sys
import unittest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from infall import screens  # noqa: E402
from infall.sim import sectors  # noqa: E402
from infall.sim.actions import Actions  # noqa: E402
from infall.sim.tuning import Tuning  # noqa: E402
from infall.sim.world import EVENT_KINDS, World  # noqa: E402


def quick(world: World, until, most: int = 80_000) -> list:
    """Step with every enemy removed as it arrives, so the waves clear in seconds, taking the first
    card of every pick, until until(world) holds after a step. Returns every step's events."""
    seen = []
    for _ in range(most):
        world.enemies.kill(world.enemies.live())
        world.step(Actions(pick=0))
        seen.append([(e.kind, int(e.value)) for e in world.events])
        if until(world):
            return seen
    raise AssertionError("it never happened")


class TheRule(unittest.TestCase):
    def test_only_the_campaigns_last_sector_wins_and_only_when_it_isnt_endless(self):
        last = len(sectors.SECTORS)
        self.assertTrue(sectors.wins(Tuning(), last))
        self.assertEqual([sectors.wins(Tuning(), n) for n in (1, 2, 3, 5, 8)], [False] * 5)
        self.assertFalse(sectors.wins(Tuning(endless=True), last))
        self.assertFalse(sectors.wins(Tuning(campaign=False), last))
        self.assertFalse(Tuning().endless)                  # the title's first mode, the campaign

    def test_the_new_event_kinds_go_after_the_older_ones(self):
        self.assertEqual(EVENT_KINDS[-4:], ("shield", "won", "weapon", "torn"))   # phase 4's went after them, in turn
        self.assertEqual(EVENT_KINDS.index("beam_hit"), len(EVENT_KINDS) - 5)
        self.assertEqual(EVENT_KINDS.index("beam_hit"), 20)                 # every older kind keeps its place
        self.assertEqual(EVENT_KINDS[-1], "torn")


class TheWin(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.w = World(seed=3, tuning=Tuning(start_sector=4))
        cls.seen = quick(cls.w, lambda w: w.game_over)
        cls.last = cls.seen[-1]

    def test_clearing_sector_4_wins_the_run(self):
        w = self.w
        self.assertTrue(w.won)
        self.assertTrue(w.game_over)
        self.assertEqual(self.last[-3:], [("wave_clear", 20), ("sector_clear", 4), ("won", 0)])
        self.assertNotIn("game_over", [k for step in self.seen for k, _ in step])   # a win, not a loss

    def test_no_pick_follows_the_win(self):
        self.assertEqual(self.w.offers, ())
        self.assertEqual(self.w.taken, [])

    def test_the_ship_jumps_clear_and_nothing_can_take_a_ship_after(self):
        w = self.w
        self.assertFalse(w.player_alive)
        lives = w.lives
        for _ in range(600):                                # 5 s on: no respawn, no ship lost, no waves
            w.step(Actions(move=(1.0, 0.0), fire=True))
            kinds = [e.kind for e in w.events]
            self.assertFalse({"respawn", "player_died", "player_swallowed", "wave_start", "shot"} & set(kinds))
        self.assertEqual(w.lives, lives)
        self.assertFalse(w.player_alive)

    def test_the_hazards_are_put_away(self):
        self.assertFalse(self.w.companion.on)
        self.assertEqual(int(self.w.rocks.alive.sum()), 0)

    def test_the_game_over_screen_says_so(self):
        rows = screens.game_over_hud(self.w, 0, False, 5.0, 1920, 1080, 0.0)
        self.assertGreater(len(rows), 0)


class Endless(unittest.TestCase):
    def test_endless_goes_on_with_a_pick_and_the_next_sector(self):
        w = World(seed=3, tuning=Tuning(start_sector=4, endless=True))
        quick(w, lambda w: bool(w.offers))
        self.assertFalse(w.won or w.game_over)
        self.assertEqual(w.director.wave, 21)
        seen = quick(w, lambda w: w.director.state == "fighting")
        self.assertIn(("sector_start", 5), [x for step in seen for x in step])

    def test_a_run_started_past_the_fourth_sector_is_endless_either_way(self):
        w = World(seed=3, tuning=Tuning(start_sector=5))
        quick(w, lambda w: bool(w.offers))
        self.assertFalse(w.won or w.game_over)
        self.assertEqual(sectors.number_of(w.director.wave - 1), 5)

    def test_before_the_win_the_two_modes_play_step_for_step_alike(self):
        a = World(seed=5, tuning=Tuning(start_sector=4))
        b = World(seed=5, tuning=Tuning(start_sector=4, endless=True))
        for _ in range(80_000):
            for w in (a, b):
                w.enemies.kill(w.enemies.live())
                w.step(Actions(pick=0))
            if a.game_over:
                break
            self.assertEqual(a.digest(), b.digest())
        self.assertTrue(a.won)
        self.assertNotEqual(a.digest(), b.digest())         # from the win on they part


class TheBanner(unittest.TestCase):
    def feed(self, tuning: Tuning) -> list:
        w = World(seed=1, tuning=tuning)
        m = screens.Messages()
        m.feed([screens_event("wave_clear", 20, 5000), screens_event("sector_clear", 4)], w, 20.0)
        return [b.text for b in m.banners]

    def test_no_banner_for_the_clear_that_wins(self):
        """The win screen stands in for it (tests/test_win_screen.py); endless keeps the sector's."""
        self.assertEqual(self.feed(Tuning(start_sector=4)), [])
        self.assertNotIn("CAMPAIGN CLEAR", self.feed(Tuning(start_sector=4, endless=True)))
        self.assertIn("SECTOR 4 CLEAR", self.feed(Tuning(start_sector=4, endless=True)))


def screens_event(kind: str, value: float, points: int = 0):
    from infall.sim.world import Event
    return Event(kind, 0.0, 0.0, float(value), points)


if __name__ == "__main__":
    unittest.main()
