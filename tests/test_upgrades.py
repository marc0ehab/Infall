"""Checks the upgrades (phase 3, step 3): the table and its offers, the pick between sectors (the
next sector waits for it), what each upgrade does, and that runs with picks still repeat.

Run from the project folder:
    .venv\\Scripts\\python.exe -m unittest tests.test_upgrades -v
"""
import math
import pathlib
import sys
import unittest

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from infall import screens  # noqa: E402
from infall.sim import enemies, sectors, upgrades  # noqa: E402
from infall.sim.actions import Actions  # noqa: E402
from infall.sim.autopilot import autopilot  # noqa: E402
from infall.sim.kinds import DRONE  # noqa: E402
from infall.sim.tuning import DT, Tuning  # noqa: E402
from infall.sim.world import EVENT_KINDS, World  # noqa: E402


def quick(world: World, until, pick=None, most: int = 60_000) -> list:
    """Step with every enemy removed as it arrives, so the waves clear in seconds, until until(world)
    holds after a step. Returns every step's events."""
    seen = []
    for _ in range(most):
        world.enemies.kill(world.enemies.live())
        world.step(Actions(pick=pick))
        seen.append([(e.kind, e.value) for e in world.events])
        if until(world):
            return seen
    raise AssertionError("it never happened")


def give(world: World, key: str) -> None:
    """Hand the world one upgrade through the pick, as between sectors."""
    world.offers = (key,)
    world.step(Actions(pick=0))


class Table(unittest.TestCase):
    def test_six_upgrades_and_the_event_goes_after_the_older_ones(self):
        self.assertEqual(len(upgrades.UPGRADES), 6)
        self.assertEqual(len(upgrades.BY_KEY), 6)                       # keys don't repeat
        self.assertEqual(EVENT_KINDS.index("upgrade"), 16)              # appended in step 3; step 4's come after it
        self.assertEqual(EVENT_KINDS.index("sector_clear"), 15)         # the older kinds keep their places
        for u in upgrades.UPGRADES:
            self.assertEqual(upgrades.index_of(u.key), upgrades.UPGRADES.index(u))

    def test_each_upgrade_changes_its_factor(self):
        self.assertEqual(upgrades.boons_of(()), upgrades.NONE)
        want = {"twin": ("guns", 2), "rapid": ("fire_interval", 0.8), "heavy": ("knockback", 2.0),
                "long": ("shot_life", 1.4), "armour": ("hull", 1), "afterburner": ("boost", 1.3)}
        self.assertEqual(set(want), set(upgrades.BY_KEY))
        for key, (field, value) in want.items():
            b = upgrades.boons_of((key,))
            self.assertAlmostEqual(getattr(b, field), value, msg=key)
            others = [f for f in ("guns", "fire_interval", "knockback", "shot_life", "hull", "boost") if f != field]
            self.assertEqual([getattr(b, f) for f in others], [getattr(upgrades.NONE, f) for f in others])

    def test_offers_are_different_untaken_and_repeat_for_a_seed(self):
        # Phase 4, step 1: a run without a weapon is offered the two weapons first (tests/test_weapons.py),
        # so these are the offers of a run that has taken one. They are drawn from the six upgrades and
        # that weapon's three improvements.
        for weapon in upgrades.WEAPONS:
            mine = {c.key for c in upgrades.IMPROVEMENTS[weapon]}
            pool = set(upgrades.BY_KEY) | mine
            a = upgrades.offers(np.random.default_rng(4), (weapon,))
            self.assertEqual(len(a), upgrades.OFFERS)
            self.assertEqual(len(set(a)), len(a))
            self.assertEqual(a, upgrades.offers(np.random.default_rng(4), (weapon,)))
            draws = {upgrades.offers(np.random.default_rng(s), (weapon,)) for s in range(40)}
            self.assertEqual({k for d in draws for k in d}, pool)        # every upgrade turns up, and its improvements
            taken = (weapon, "twin", "rapid", "heavy", "long", *sorted(mine))
            self.assertEqual(set(upgrades.offers(np.random.default_rng(1), taken)), {"armour", "afterburner"})
            self.assertEqual(upgrades.offers(np.random.default_rng(1), (weapon, *sorted(pool))), ())


class ThePick(unittest.TestCase):
    def test_a_cleared_sector_offers_its_cards_and_the_next_waits_for_the_pick(self):
        # It was "offers three": since phase 4's step 1, sector 1's pick is the two weapons, and the
        # picks after it offer three (the last lines here).
        w = World(seed=3)
        quick(w, lambda w: w.offers)
        self.assertEqual(sectors.number_of(w.director.wave - 1), 1)    # sector 1's last wave was just cleared
        offered = w.offers
        self.assertEqual(offered, upgrades.WEAPONS)
        self.assertEqual(autopilot(w).pick, 0)                          # the autopilot takes the first
        waited = quick(w, lambda w: w.time > 60.0 + sectors.SECTOR_BREAK * 2, most=20_000)
        self.assertFalse(any(k == "wave_start" for step in waited for k, _ in step))
        self.assertEqual((w.director.state, w.director.wave), ("intermission", 6))
        w.step(Actions(pick=1))
        kinds = [(e.kind, e.value) for e in w.events]
        self.assertEqual(kinds[0], ("upgrade", upgrades.index_of(offered[1])))
        self.assertIn(("sector_start", 2), kinds)                       # the break was over: sector 2 opens at once
        self.assertEqual((w.taken, w.offers), ([offered[1]], ()))
        quick(w, lambda w: w.offers)                                    # sector 2's clear: three cards again
        self.assertEqual(sectors.number_of(w.director.wave - 1), 2)
        self.assertEqual(len(w.offers), 3)
        self.assertEqual(len(set(w.offers)), 3)

    def test_a_pick_before_the_break_ends_leaves_the_break_as_it_was(self):
        w = World(seed=3)
        quick(w, lambda w: w.offers)
        left = w.director.timer
        w.step(Actions(pick=0))
        self.assertEqual(len(w.taken), 1)
        self.assertAlmostEqual(w.director.timer, left - DT)
        seen = quick(w, lambda w: w.director.state == "fighting")
        self.assertAlmostEqual(len(seen) * DT, left - DT, delta=2 * DT)

    def test_no_offers_in_the_classic_game(self):
        w = World(seed=3, tuning=Tuning(campaign=False))
        quick(w, lambda w: w.director.wave > 6)
        self.assertEqual((w.offers, w.taken), ((), []))

    def test_a_pick_out_of_range_or_with_nothing_offered_does_nothing(self):
        w = World(seed=3)
        w.step(Actions(pick=0))
        self.assertEqual(w.taken, [])
        w.offers = ("twin", "rapid")
        w.step(Actions(pick=2))
        self.assertEqual((w.taken, w.offers), ([], ("twin", "rapid")))

    def test_runs_with_picks_repeat_and_another_pick_changes_them(self):
        def run(pick):
            w = World(seed=8)
            quick(w, lambda w: w.taken, pick=pick)
            quick(w, lambda w: w.director.wave >= 7)
            return w.digest(), w.taken

        a, b, c = run(0), run(0), run(1)         # it was the third card: the first pick now has two, the weapons
        self.assertEqual(a, b)
        self.assertNotEqual(a[0], c[0])
        self.assertNotEqual(a[1], c[1])


class Effects(unittest.TestCase):
    def setUp(self):
        self.t = Tuning(waves=False)

    def fire_once(self, key=None):
        w = World(seed=2, tuning=self.t)
        if key:
            give(w, key)
        before = set(w.shots.live().tolist())
        w.step(Actions(aim=(1.0, 0.0), fire=True))
        new = [i for i in w.shots.live().tolist() if i not in before]
        return w, new

    def test_twin_guns_fire_two_shots_side_by_side(self):
        _, one = self.fire_once()
        w, two = self.fire_once("twin")
        self.assertEqual((len(one), len(two)), (1, 2))
        a, b = w.shots.pos[two[0]], w.shots.pos[two[1]]          # after one step's move round the hole
        self.assertAlmostEqual(abs(a[1] - b[1]), 2 * upgrades.TWIN_GAP, delta=1e-4)  # across the aim (x)
        self.assertAlmostEqual(a[0], b[0], delta=1e-4)
        np.testing.assert_allclose(w.shots.vel[two[0]], w.shots.vel[two[1]], atol=5e-3)   # the hole pulls each its way

    def test_rapid_fire_and_long_shots(self):
        w, new = self.fire_once("rapid")
        self.assertAlmostEqual(w.fire_cooldown, self.t.fire_interval * 0.8)
        w, new = self.fire_once("long")
        self.assertAlmostEqual(float(w.shots.life[new[0]]), self.t.shot_life * 1.4)

    def test_afterburner(self):
        w = World(seed=2, tuning=self.t)
        give(w, "afterburner")
        w.step(Actions(move=(0.0, 1.0), boost=True))
        self.assertAlmostEqual(float(np.hypot(*w.thrust)), self.t.boost_thrust * 1.3)
        w.step(Actions(move=(0.0, 1.0)))
        self.assertAlmostEqual(float(np.hypot(*w.thrust)), self.t.thrust)           # plain thrust is as it was

    def test_armour_adds_a_hull_point_now_and_to_every_ship(self):
        w = World(seed=2, tuning=self.t)
        self.assertEqual(w.hull, self.t.hull)
        give(w, "armour")
        self.assertEqual((w.max_hull, w.hull), (self.t.hull + 1, self.t.hull + 1))
        w.ship.kill(0)
        w._player_dies("player_died")
        for _ in range(int(math.ceil(self.t.respawn_time / DT)) + 2):
            w.step(Actions())
        self.assertTrue(w.player_alive)
        self.assertEqual(w.hull, self.t.hull + 1)
        rows = screens.play_hud(w, 0, self.t.flight, 1920, 1080, 1.0)      # the HUD draws the extra pip
        self.assertGreater(len(rows), 0)

    def test_heavy_shots_knock_twice_as_far(self):
        def kick(key):
            w = World(seed=2, tuning=self.t)
            w.offers = (key,) if key else ()
            w.step(Actions(pick=0))                  # both worlds take the same steps
            k = w.spawn_enemy(DRONE, 20.0, 0.0)
            w.shots.spawn(1, pos=(20.0, 0.0), vel=(80.0, 0.0), radius=self.t.shot_radius, life=1.0)
            v = w.enemies.vel[k].copy()
            w.step(Actions())
            self.assertEqual([e.kind for e in w.events], ["hit"])
            return w.enemies.vel[k] - v

        extra = kick("heavy") - kick(None)           # the second knock, along the shot (bent a hair by the hole)
        self.assertAlmostEqual(float(np.hypot(*extra)), enemies.STATS[DRONE].knockback, places=6)
        self.assertGreater(extra[0], 0.999 * enemies.STATS[DRONE].knockback)


if __name__ == "__main__":
    unittest.main()
