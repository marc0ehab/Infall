"""Checks --boss (Tuning.start_at_boss): a run that starts at a boss's wave, the last of its
sector, around the hole the waves before would have grown, with the sector's hazard laid out as
its wave starts and the boss coming in; such runs set no best score, and the banners name the wave
the sector opens with, then the boss. Runs without it are as before.

Run from the project folder:
    .venv\\Scripts\\python.exe -m unittest tests.test_boss_start -v
"""
import pathlib
import sys
import unittest

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from infall import screens  # noqa: E402
from infall.sim import beam, sectors, waves  # noqa: E402
from infall.sim.autopilot import autopilot  # noqa: E402
from infall.sim.kinds import BOSS_ARRIVES, GIANT, ORBITER, SHADE  # noqa: E402
from infall.sim.tuning import DT, Tuning  # noqa: E402
from infall.sim.world import Event, World  # noqa: E402

BOSSES = {"orbiter": (ORBITER, 2, 10), "shade": (SHADE, 3, 15), "giant": (GIANT, 4, 20)}   # kind, sector, wave
FIGHT_LIMIT = 120.0     # s of play: each boss comes in well within it


def at_boss(name: str, **kw) -> Tuning:
    return Tuning(start_sector=sectors.sector_of_boss(name), start_at_boss=True, **kw)


def hazard_out(w: World, name: str) -> bool:
    """The hazard of the boss's sector is out: the belt's rocks, the pulsar's beam, the second hole."""
    if name == "orbiter":
        return w.rocks.count() > 0
    if name == "shade":
        return w.beam.phase != beam.OFF
    return w.companion.on


class Names(unittest.TestCase):
    def test_each_boss_names_the_sector_it_closes(self):
        self.assertEqual(sectors.BOSS_NAMES, tuple(BOSSES))
        for name, (kind, number, _) in BOSSES.items():
            self.assertEqual(sectors.sector_of_boss(name), number)
            self.assertEqual(sectors.at(number).boss, kind)

    def test_a_name_that_is_no_boss_is_refused(self):
        with self.assertRaises(ValueError):
            sectors.sector_of_boss("brute")


class Start(unittest.TestCase):
    def test_the_run_starts_at_the_boss_wave_around_a_grown_hole(self):
        for name, (kind, _, wave) in BOSSES.items():
            with self.subTest(boss=name):
                t = at_boss(name)
                w = World(seed=1, tuning=t)
                self.assertEqual(w.director.wave, wave)
                self.assertEqual(sectors.boss_of(wave), kind)
                self.assertAlmostEqual(w.rs, t.rs * waves.hole_growth(wave, t.hole_growth_scale))

    def test_a_run_from_a_sector_still_starts_at_its_first_wave(self):
        self.assertEqual(World(seed=1, tuning=Tuning(start_sector=4)).director.wave, 16)

    def test_the_classic_game_has_no_bosses_to_start_at(self):
        t = Tuning(campaign=False, start_sector=4, start_at_boss=True)
        w = World(seed=1, tuning=t)
        self.assertEqual(w.director.wave, 1)
        self.assertEqual(w.rs, t.rs)

    def test_such_runs_set_no_best_score(self):
        for name in BOSSES:
            self.assertFalse(sectors.counts_for_best(at_boss(name)))
        self.assertFalse(sectors.counts_for_best(Tuning(start_at_boss=True)))    # even from the first sector
        self.assertTrue(sectors.counts_for_best(Tuning()))


class Director(unittest.TestCase):
    def run_from(self, first_wave: int, open_sector: bool) -> list[tuple[str, int]]:
        d = waves.Director(np.random.default_rng(1), 60.0, first_wave=first_wave, campaign=True,
                           open_sector=open_sector)
        events = []
        for _ in range(int(30.0 / DT)):         # every enemy dies as it arrives: the waves go quickly
            d.update(DT, 0)
            events += d.events
        return events

    def test_open_sector_opens_the_first_wave_only(self):
        events = self.run_from(19, open_sector=True)
        self.assertEqual(events[:2], [("sector_start", 4), ("wave_start", 19)])
        self.assertEqual(events.count(("sector_start", 4)), 1)          # not again for wave 20
        self.assertIn(("wave_start", 20), events)
        self.assertIn(("sector_start", 5), events)                       # the next sector opens as ever

    def test_without_it_a_mid_sector_start_opens_nothing_as_before(self):
        events = self.run_from(19, open_sector=False)
        self.assertEqual(events[0], ("wave_start", 19))
        self.assertNotIn(("sector_start", 4), events)


class Fight(unittest.TestCase):
    """The real steps, the autopilot flying, invincible: the sector opens as the boss's wave
    starts, its hazard is laid out, and the boss comes in."""

    def test_the_sector_opens_its_hazard_and_its_boss_comes_in(self):
        for name, (kind, number, wave) in BOSSES.items():
            with self.subTest(boss=name):
                w = World(seed=1, tuning=at_boss(name, invincible=True))
                self.assertFalse(hazard_out(w, name))                    # not before its wave starts
                opened, arrived = None, False
                while w.time < FIGHT_LIMIT and not arrived:
                    w.step(autopilot(w))
                    if opened is None and any(e.kind == "wave_start" for e in w.events):
                        opened = [(e.kind, int(e.value)) for e in w.events if e.kind in ("sector_start", "wave_start")]
                        self.assertTrue(hazard_out(w, name))
                    arrived = any(e.kind == "boss" and int(e.value) == BOSS_ARRIVES for e in w.events)
                self.assertEqual(opened, [("sector_start", number), ("wave_start", wave)])
                self.assertTrue(arrived, f"no {name} within {FIGHT_LIMIT:.0f} s")
                self.assertIn(kind, {int(k) for k in w.enemies.kind[w.enemies.live()]})


class Banners(unittest.TestCase):
    def shown(self, tuning: Tuning, sector: int, wave: int) -> list[tuple[str, str]]:
        m = screens.Messages()
        m.feed([Event("sector_start", 0.0, 0.0, float(sector)), Event("wave_start", 0.0, 0.0, float(wave))],
               World(seed=1, tuning=tuning), 1.0)
        return [(b.text, b.sub) for b in m.banners]

    def test_a_boss_start_names_the_wave_then_the_boss(self):
        self.assertEqual(self.shown(at_boss("giant"), 4, 20),
                         [("THE COMPANION", "SECTOR 4     WAVE 20"), ("WAVE 20", "BOSS: THE GIANT")])

    def test_a_sector_opened_at_its_first_wave_has_its_one_banner_as_before(self):
        self.assertEqual(self.shown(Tuning(start_sector=4), 4, 16), [("THE COMPANION", "SECTOR 4     WAVE 16")])


if __name__ == "__main__":
    unittest.main()
