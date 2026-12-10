"""Checks the campaign's sectors (phase 3, step 1): the table, the director's sector events and
breaks, starting at a later sector, the screens, and that the classic game is kept exactly.

Run from the project folder:
    .venv\\Scripts\\python.exe -m unittest tests.test_sectors -v
"""
import pathlib
import sys
import unittest

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from infall import screens  # noqa: E402
from infall.render import hud  # noqa: E402
from infall.sim import sectors, waves  # noqa: E402
from infall.sim.autopilot import autopilot  # noqa: E402
from infall.sim.tuning import DT, Tuning  # noqa: E402
from infall.sim.world import EVENT_KINDS, Event, World  # noqa: E402

ARENA = 60.0

# The classic game's digests, recorded from the code before phase 3 (08-12-2026, at 1fc8979):
# seed 1, a plain Tuning(), the autopilot flying. Tuning(campaign=False) must repeat them exactly.
CLASSIC_SEED_1 = {
    600: "c2e2093f3e8568b1731820d302498a88b7e4c274",     # wave 1
    2400: "303e1de1585511c930eaeb6d75be5c5579872947",    # wave 2
    6000: "7a60b7228db5c6ae452e935d8da5ad648710b427",    # wave 4
}


def drive(director: waves.Director, steps: int):
    """Run a director with an arena where every enemy dies the moment it arrives. Returns, per
    step, (orders as tuples, events, (wave, state, timer, pending))."""
    out = []
    for _ in range(steps):
        orders = director.update(DT, 0)
        out.append(([(o.kind, o.x, o.z) for o in orders], list(director.events),
                    (director.wave, director.state, director.timer, director.pending)))
    return out


def until_wave_starts(director: waves.Director, wave: int, most: int = 200_000):
    """Run a director (as drive) until the given wave starts; returns every step's record."""
    out = []
    for _ in range(most):
        orders = director.update(DT, 0)
        out.append(([(o.kind, o.x, o.z) for o in orders], list(director.events),
                    (director.wave, director.state, director.timer, director.pending)))
        if ("wave_start", wave) in director.events:
            return out
    raise AssertionError(f"wave {wave} never started")


class Table(unittest.TestCase):
    def test_four_sectors_in_the_campaign_order(self):
        self.assertEqual([s.key for s in sectors.SECTORS], ["quiet", "debris", "pulsar", "companion"])
        self.assertEqual(len({s.name for s in sectors.SECTORS}), 4)

    def test_waves_map_to_sectors_and_back(self):
        per = sectors.WAVES_PER_SECTOR
        for wave in range(1, 6 * per + 1):
            n = sectors.number_of(wave)
            self.assertEqual(n, (wave - 1) // per + 1)
            self.assertEqual(sectors.sector_of(wave), sectors.SECTORS[(n - 1) % 4])
            self.assertEqual(sectors.first_wave(n) + sectors.wave_in_sector(wave) - 1, wave)
            self.assertEqual(sectors.closes_sector(wave), wave % per == 0)
        self.assertEqual(sectors.first_wave(3), 2 * per + 1)
        self.assertEqual(sectors.at(5), sectors.QUIET)            # endless comes round again
        self.assertEqual(sectors.at(8), sectors.COMPANION)

    def test_labels_and_endless(self):
        self.assertEqual([sectors.label(n) for n in (1, 4, 5, 9)], ["SECTOR 1", "SECTOR 4", "ENDLESS", "ENDLESS"])
        self.assertEqual([sectors.endless(n) for n in (4, 5)], [False, True])

    def test_each_sector_closes_on_a_brute_wave(self):
        # Sector 1 is the classic game's waves 1-5 only while the two rules agree (sectors.py)
        for n in range(1, 6):
            last = sectors.first_wave(n) + sectors.WAVES_PER_SECTOR - 1
            self.assertGreater(waves.brute_count(last), 0, last)

    def test_the_new_events_are_appended(self):
        self.assertEqual(EVENT_KINDS[14:16], ("sector_start", "sector_clear"))   # later steps' go after them
        self.assertEqual(EVENT_KINDS[:14][-1], "game_over")      # the old ones keep their places

    def test_a_run_from_a_later_sector_is_never_a_best(self):
        self.assertTrue(sectors.counts_for_best(Tuning()))
        self.assertFalse(sectors.counts_for_best(Tuning(start_sector=2)))
        self.assertTrue(sectors.counts_for_best(Tuning(campaign=False, start_sector=3)))   # classic ignores it


class DirectorSectors(unittest.TestCase):
    def test_sector_1_runs_exactly_as_the_classic_waves_1_to_5(self):
        classic = waves.Director(np.random.default_rng(7), ARENA)
        campaign = waves.Director(np.random.default_rng(7), ARENA, campaign=True)
        a, b = until_wave_starts(classic, 6), until_wave_starts(campaign, 6)
        cleared = next(i for i, (_, ev, _) in enumerate(b) if ("sector_clear", 1) in ev)
        for i in range(cleared):
            self.assertEqual(a[i][0], b[i][0], f"orders at step {i}")
            self.assertEqual(a[i][2], b[i][2], f"state at step {i}")
            self.assertEqual(a[i][1], [e for e in b[i][1] if not e[0].startswith("sector")], f"events at step {i}")
        self.assertEqual(b[0][1], [])                         # the first intermission is the same...
        starts = next(ev for _, ev, _ in b if ("wave_start", 1) in ev)
        self.assertEqual(starts, [("sector_start", 1), ("wave_start", 1)])   # ...and the sector opens with wave 1
        self.assertEqual(b[cleared][1], [("wave_clear", 5), ("sector_clear", 1)])
        self.assertEqual(a[cleared][1], [("wave_clear", 5)])
        self.assertAlmostEqual(b[cleared][2][2], sectors.SECTOR_BREAK)     # then the break between sectors...
        self.assertAlmostEqual(a[cleared][2][2], waves.INTERMISSION)       # ...where the classic game waits less

    def test_every_sector_starts_and_ends_in_turn_into_endless(self):
        d = waves.Director(np.random.default_rng(3), ARENA, campaign=True)
        record = until_wave_starts(d, 4 * sectors.WAVES_PER_SECTOR + 1)
        events = [e for _, ev, _ in record for e in ev]
        self.assertEqual([v for k, v in events if k == "sector_start"], [1, 2, 3, 4, 5])
        self.assertEqual([v for k, v in events if k == "sector_clear"], [1, 2, 3, 4])
        for k, v in events:
            if k == "sector_start":
                self.assertEqual(events[events.index((k, v)) + 1], ("wave_start", sectors.first_wave(v)))
            if k == "sector_clear":
                self.assertEqual(events[events.index((k, v)) - 1], ("wave_clear", sectors.first_wave(v + 1) - 1))
        for i, (_, ev, (wave, state, timer, _)) in enumerate(record):
            for k, v in ev:
                if k == "wave_clear":
                    gap = sectors.SECTOR_BREAK if sectors.closes_sector(v) else waves.INTERMISSION
                    self.assertAlmostEqual(timer, gap, msg=f"after wave {v}")

    def test_a_director_is_classic_unless_asked(self):
        d = waves.Director(np.random.default_rng(1), ARENA)
        events = [e for _, ev, _ in until_wave_starts(d, 7) for e in ev]
        self.assertFalse([e for e in events if e[0].startswith("sector")])


class WorldSectors(unittest.TestCase):
    def test_a_run_can_start_at_a_later_sector(self):
        w = World(seed=2, tuning=Tuning(start_sector=3))
        first = sectors.first_wave(3)
        self.assertEqual(w.director.wave, first)
        self.assertAlmostEqual(w.rs, Tuning().rs * waves.hole_growth(first))   # the hole as grown by then
        seen = []
        for _ in range(int(waves.FIRST_INTERMISSION / DT) + 2):
            w.step(autopilot(w))
            seen += [(e.kind, int(e.value)) for e in w.events if e.kind.startswith(("sector", "wave"))]
        self.assertEqual(seen, [("sector_start", 3), ("wave_start", first)])

    def test_the_classic_game_ignores_the_starting_sector(self):
        w = World(seed=2, tuning=Tuning(campaign=False, start_sector=3))
        self.assertEqual((w.director.wave, w.rs), (1, Tuning().rs))

    def test_waves_turned_on_in_the_sandbox_come_in_sectors(self):
        # N turns the waves on mid-run (app.py): a run started in the sandbox is still the campaign,
        # at its starting sector, and its hole, set by hand till then, grows to that sector's
        for start in (1, 3):
            t = Tuning(waves=False, start_sector=start)
            w = World(seed=2, tuning=t)
            self.assertEqual((w.director.wave, w.rs), (sectors.first_wave(start), Tuning().rs))
            for _ in range(60):
                w.step(autopilot(w))
            t.waves = True
            seen = []
            for _ in range(int(waves.FIRST_INTERMISSION / DT) + 2):
                w.step(autopilot(w))
                seen += [(e.kind, int(e.value)) for e in w.events if e.kind.startswith(("sector", "wave"))]
            self.assertEqual(seen, [("sector_start", start), ("wave_start", sectors.first_wave(start))])
            target = Tuning().rs * waves.hole_growth(sectors.first_wave(start))
            for _ in range(int(8 / DT)):     # it grows 0.2 r_s a second: sector 3's takes 6 s
                w.step(autopilot(w))
            self.assertEqual(w.director.wave, sectors.first_wave(start))      # still the sector's first wave
            self.assertAlmostEqual(w.rs, target, msg=f"sector {start}")

    def test_the_classic_game_is_kept_exactly(self):
        w = World(seed=1, tuning=Tuning(campaign=False))
        last = max(CLASSIC_SEED_1)
        for step in range(1, last + 1):
            w.step(autopilot(w))
            if step in CLASSIC_SEED_1:
                self.assertEqual(w.digest(), CLASSIC_SEED_1[step], f"step {step}")

    def test_the_campaign_starts_as_the_classic_game(self):
        a, b = World(seed=5, tuning=Tuning()), World(seed=5, tuning=Tuning(campaign=False))
        for _ in range(1200):
            a.step(autopilot(a))
            b.step(autopilot(b))
        self.assertEqual(a.digest(), b.digest())


def event(kind, value=0.0, points=0):
    return Event(kind, 0.0, 0.0, value, points)


SIZES = ((1920, 1080), (1680, 1050), (1280, 720))     # the sizes tests/test_screens.py checks every screen at


def box(rows: np.ndarray) -> tuple[float, float, float, float]:
    """The box around some HUD strokes, their widths included: left, top, right, bottom."""
    r = rows[:, 4]
    x, y = rows[:, [0, 2]], rows[:, [1, 3]]
    return (float((x.min(axis=1) - r).min()), float((y.min(axis=1) - r).min()),
            float((x.max(axis=1) + r).max()), float((y.max(axis=1) + r).max()))


def overlap(a, b) -> bool:
    return a[0] < b[2] and b[0] < a[2] and a[1] < b[3] and b[1] < a[3]


class SectorScreens(unittest.TestCase):
    def setUp(self):
        self.world = World(seed=1, tuning=Tuning())
        self.m = screens.Messages()

    def test_a_sector_opens_with_one_banner_naming_it_and_its_wave(self):
        self.m.feed([event("sector_start", 2), event("wave_start", 6)], self.world, 10.0)
        self.assertEqual([(b.text, b.sub) for b in self.m.banners], [("THE DEBRIS BELT", "SECTOR 2     WAVE 6")])

    def test_a_sector_closes_with_one_banner_and_the_wave_s_points(self):
        self.m.feed([event("wave_clear", 5, 1250), event("sector_clear", 1)], self.world, 10.0)
        (b,) = self.m.banners
        self.assertEqual(b.text, "SECTOR 1 CLEAR")
        self.assertTrue(b.sub.startswith("+1,250"))
        self.m.feed([event("wave_clear", 20, 5000), event("sector_clear", 4)], self.world, 20.0)
        self.assertEqual(self.m.banners, [])        # the clear that wins: the win screen stands in for its banner

    def test_endless_says_so(self):
        self.m.feed([event("sector_start", 5), event("wave_start", 21)], self.world, 10.0)
        self.assertEqual([(b.text, b.sub) for b in self.m.banners], [("THE QUIET HOLE", "ENDLESS     WAVE 21")])
        self.m.feed([event("wave_clear", 25, 900), event("sector_clear", 5)], self.world, 20.0)
        self.assertEqual(self.m.banners[-1].text, "WAVE 25 CLEAR")       # endless has no sector clears

    def test_the_hud_names_the_sector_in_the_campaign_only(self):
        def block(world):
            return screens.cat(screens._wave_block(world, 1920, 1080))
        campaign, classic = World(seed=1, tuning=Tuning()), World(seed=1, tuning=Tuning(campaign=False))
        line = screens.sector_line(campaign)
        self.assertEqual(line, "SECTOR 1   THE QUIET HOLE")
        self.assertIsNone(screens.sector_line(classic))
        extra = len(hud.text(line, 0, 0, 10, (1, 1, 1)))
        self.assertEqual(len(block(campaign)) - len(block(classic)), extra)
        campaign.director.wave = 33                                       # sector 7: endless's third
        self.assertEqual(screens.sector_line(campaign), "ENDLESS   THE PULSAR")

    def test_game_over_names_the_sector_reached(self):
        campaign, classic = World(seed=1, tuning=Tuning()), World(seed=1, tuning=Tuning(campaign=False))
        for w in (campaign, classic):
            w.director.wave, w.director.state = 7, "fighting"
        a = screens.game_over_hud(campaign, 0, False, 5.0, 1920, 1080, 0.0)
        b = screens.game_over_hud(classic, 0, False, 5.0, 1920, 1080, 0.0)
        self.assertEqual(len(a) - len(b), len(hud.text("SECTOR 2     ", 0, 0, 10, (1, 1, 1))))

    def test_the_longest_lines_fit_every_size(self):
        """The HUD's sector line, for every sector's name in the campaign and in endless, fighting
        and between waves, stays inside the image's top half, clear of the score's block and of
        every sector's banner. Game over's line, with the sector and the biggest numbers, stays
        inside the image."""
        for w, h in SIZES:
            banners = []
            for n in range(1, 9):
                m = screens.Messages()
                m.feed([event("sector_start", n), event("wave_start", sectors.first_wave(n))], self.world, 0.0)
                banners.append(m.hud_rows(0.5, w, h))
            endless = World(seed=1, tuning=Tuning(endless=True))    # the campaign's fourth clear has no banner
            for n in range(1, 5):
                m = screens.Messages()
                m.feed([event("wave_clear", sectors.first_wave(n + 1) - 1, 99_999), event("sector_clear", n)],
                       endless if n == 4 else self.world, 0.0)
                banners.append(m.hud_rows(0.5, w, h))
            self.assertTrue(all(len(b) for b in banners))
            others = [box(b) for b in banners] + [box(screens.cat(screens._score_block(self.world, 99_999_999, w, h)))]
            for wave in range(1, 41):                    # every sector twice: the campaign's, then endless's
                for state in ("fighting", "intermission"):
                    world = World(seed=1, tuning=Tuning())
                    world.director.wave, world.director.state = wave, state
                    b = box(screens.cat(screens._wave_block(world, w, h)))
                    where = f"wave {wave} ({state}) at {w}x{h}"
                    self.assertTrue(b[0] >= 0 and b[1] >= 0 and b[2] <= w and b[3] <= h / 2, where)
                    for other in others:
                        self.assertFalse(overlap(b, other), where)
            for wave in (10, 40):                        # the longest prefixes: SECTOR 2, and ENDLESS
                world = World(seed=1, tuning=Tuning())
                world.director.wave, world.director.state = wave, "fighting"
                world.kills = world.swallowed = 9999
                world.score = 99_999_999
                b = box(screens.game_over_hud(world, 99_999_999, False, 5.0, w, h, 0.0))
                self.assertTrue(b[0] >= 0 and b[1] >= 0 and b[2] <= w and b[3] <= h, f"game over at {w}x{h}")


if __name__ == "__main__":
    unittest.main()
