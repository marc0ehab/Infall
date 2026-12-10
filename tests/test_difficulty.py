"""The difficulty levels: Pilot is the game as first tuned, and the others are harder in order.

tools/check_pilot.py plays six long runs side by side; this is the quick version of the same
promise, plus the shape of the levels' table.
"""
from __future__ import annotations

import dataclasses
import unittest

from infall.sim import difficulty
from infall.sim.autopilot import autopilot
from infall.sim.tuning import STEP_RATE, Tuning
from infall.sim.world import World

FACTORS = ("wave_size", "group_gap", "enemy_speed", "gunner_fire", "slug_speed", "hole_growth", "score")
HARDER_WHEN_BIGGER = ("wave_size", "enemy_speed", "gunner_fire", "slug_speed", "hole_growth", "score")
SIDE_BY_SIDE_SECONDS = 20.0


class ThePilotLevel(unittest.TestCase):
    def test_its_factors_are_all_ones_and_its_ships_are_the_default(self):
        for name in FACTORS:
            with self.subTest(factor=name):
                self.assertEqual(getattr(difficulty.PILOT, name), 1.0)
        self.assertEqual((difficulty.PILOT.lives, difficulty.PILOT.hull), (Tuning().lives, Tuning().hull))

    def test_its_tuning_is_a_plain_tuning(self):
        self.assertEqual(difficulty.tuning_for(difficulty.PILOT), Tuning())
        base = dataclasses.replace(Tuning(), invincible=True)
        self.assertEqual(difficulty.tuning_for(difficulty.PILOT, base), base)

    def test_a_pilot_run_is_a_plain_run(self):
        # Deaths on: the ships, the hull and the score are what a level changes.
        plain = World(seed=2, tuning=Tuning())
        pilot = World(seed=2, tuning=difficulty.tuning_for(difficulty.PILOT))
        while pilot.time < SIDE_BY_SIDE_SECONDS:
            plain.step(autopilot(plain))
            pilot.step(autopilot(pilot))
            if pilot.steps % STEP_RATE == 0:
                self.assertEqual(plain.digest(), pilot.digest(), f"apart at {pilot.time:.2f} s")
        self.assertGreater(pilot.score, 0, "the run should have scored something")


class TheLevels(unittest.TestCase):
    def test_each_level_is_at_least_as_hard_as_the_one_before(self):
        for easier, harder in zip(difficulty.LEVELS, difficulty.LEVELS[1:]):
            with self.subTest(easier=easier.key, harder=harder.key):
                for name in HARDER_WHEN_BIGGER:
                    self.assertGreaterEqual(getattr(harder, name), getattr(easier, name), name)
                self.assertLessEqual(harder.group_gap, easier.group_gap)
                self.assertLessEqual(harder.lives, easier.lives)
                self.assertLessEqual(harder.hull, easier.hull)

    def test_extra_ships_follow_the_score_factor_from_the_default(self):
        # From Tuning's own default, so a level made on top of another never compounds.
        on_cadet = difficulty.tuning_for(difficulty.VETERAN, difficulty.tuning_for(difficulty.CADET))
        self.assertEqual(on_cadet.extra_life_every, round(Tuning.extra_life_every * difficulty.VETERAN.score))
        self.assertEqual(on_cadet.difficulty, difficulty.VETERAN.key)

    def test_an_unknown_key_gives_pilot(self):
        self.assertIs(difficulty.by_key("nonsense"), difficulty.PILOT)
        for level in difficulty.LEVELS:
            self.assertIs(difficulty.by_key(level.key), level)


if __name__ == "__main__":
    unittest.main()
