"""Checks the wave director: the plan of every wave, and how the Director plays it out.

Run from the project folder:
    .venv\\Scripts\\python.exe -m unittest tests.test_waves -v
"""
import math
import pathlib
import sys
import unittest
from unittest import mock

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from infall.sim import difficulty, sectors, waves  # noqa: E402
from infall.sim.actions import Actions  # noqa: E402
from infall.sim.kinds import BRUTE, DART, DRONE, GUNNER  # noqa: E402
from infall.sim.waves import (FIRST_INTERMISSION, INTERMISSION, SPAWN_MARGIN, Director, SpawnOrder,  # noqa: E402
                              plan_groups, plan_wave)
from infall.sim.world import World  # noqa: E402

ARENA = 30.0
RING = ARENA + SPAWN_MARGIN
COST = {DRONE: 1, DART: 2, GUNNER: 3, BRUTE: 8}
WAVES = range(1, 31)
SEEDS = range(5)


def rng(seed: int) -> np.random.Generator:
    return np.random.default_rng(seed)


def every_plan():
    """(wave, seed, groups) for waves 1 to 30 and several seeds."""
    for w in WAVES:
        for s in SEEDS:
            yield w, s, plan_groups(w, rng(s * 1000 + w), ARENA)


def angle(o: SpawnOrder) -> float:
    return math.atan2(o.z, o.x)


def wrap(a: float) -> float:
    """An angle difference folded into (-pi, pi]."""
    return (a + math.pi) % (2.0 * math.pi) - math.pi


class PlanRules(unittest.TestCase):
    def test_threat_budget(self):
        for w, s, groups in every_plan():
            spent = sum(COST[o.kind] for g in groups for _, o in g.orders)
            b = 6 + 4 * (w - 1)
            self.assertTrue(b - 2 <= spent <= b, f"wave {w} seed {s}: spent {spent} of {b}")

    def test_the_budget_formula_values(self):
        self.assertEqual([waves.budget(w) for w in (1, 2, 3, 4, 5, 10)], [6, 10, 14, 18, 22, 42])

    def test_unlocks(self):
        for w, s, groups in every_plan():
            kinds = {o.kind for g in groups for _, o in g.orders}
            if w == 1:
                self.assertEqual(kinds, {DRONE}, f"wave 1 seed {s}")
            if w < 3:
                self.assertNotIn(GUNNER, kinds, f"wave {w}")
            if w < 5:
                self.assertNotIn(BRUTE, kinds, f"wave {w}")

    def test_every_kind_shows_up_once_unlocked(self):
        seen = {k: 0 for k in (DRONE, DART, GUNNER, BRUTE)}
        for w, s, groups in every_plan():
            if w >= 5:
                for g in groups:
                    seen[g.kind] += 1
        self.assertTrue(all(n > 0 for n in seen.values()), seen)

    def test_two_kinds_from_wave_three(self):
        for w, s, groups in every_plan():
            kinds = {o.kind for g in groups for _, o in g.orders}
            if w >= 3:
                self.assertGreaterEqual(len(kinds), 2, f"wave {w} seed {s}")

    def test_brutes_every_fifth_wave(self):
        for w, s, groups in every_plan():
            brutes = sum(1 for g in groups for _, o in g.orders if o.kind == BRUTE)
            self.assertEqual(brutes, w // 5 if w % 5 == 0 else 0, f"wave {w} seed {s}")

    def test_groups_are_one_kind_in_one_formation_of_one_to_ten(self):
        for w, s, groups in every_plan():
            self.assertGreaterEqual(len(groups), 1)
            for g in groups:
                self.assertTrue(1 <= len(g.orders) <= 10, f"wave {w} seed {s}: {len(g.orders)}")
                self.assertIn(g.formation, ("ring", "arc", "pincer", "stream"))
                self.assertTrue(all(o.kind == g.kind for _, o in g.orders))

    def test_group_times(self):
        for w, s, groups in every_plan():
            self.assertEqual(groups[0].time, 0.5, f"wave {w} seed {s}")
            for a, b in zip(groups, groups[1:]):
                self.assertTrue(4.0 <= b.time - a.time <= 7.0, f"wave {w} seed {s}: {b.time - a.time}")

    def test_brutes_come_last(self):
        for w, s, groups in every_plan():
            if w % 5 == 0:
                self.assertEqual(groups[-1].kind, BRUTE, f"wave {w} seed {s}")
                self.assertTrue(all(g.kind != BRUTE for g in groups[:-1]))

    def test_everything_arrives_on_the_circle(self):
        for w, s, groups in every_plan():
            for g in groups:
                for _, o in g.orders:
                    self.assertAlmostEqual(math.hypot(o.x, o.z), RING, delta=0.01)

    def test_at_most_sixty_enemies(self):
        for w, s, groups in every_plan():
            self.assertLessEqual(sum(len(g.orders) for g in groups), 60, f"wave {w} seed {s}")
        # Even far past wave 30 the cap holds.
        for w in (31, 40, 45, 60, 100):
            n = sum(len(g.orders) for g in plan_groups(w, rng(w), ARENA))
            self.assertLessEqual(n, 60, f"wave {w}")

    def test_waves_get_bigger(self):
        def total(w):
            return sum(len(g.orders) for g in plan_groups(w, rng(w), ARENA))
        self.assertLess(total(1), total(10))
        self.assertLess(total(10), total(25))
        self.assertLessEqual(total(1), 6)

    def test_the_formations_vary(self):
        seen = {(g.kind, g.formation) for _, _, groups in every_plan() for g in groups}
        self.assertEqual({f for _, f in seen}, {"ring", "arc", "pincer", "stream"})
        self.assertIn((DRONE, "stream"), seen)
        self.assertIn((DART, "pincer"), seen)
        self.assertIn((GUNNER, "arc"), seen)

    def test_same_seed_same_plan(self):
        for w in WAVES:
            self.assertEqual(plan_wave(w, rng(7), ARENA), plan_wave(w, rng(7), ARENA))
        self.assertNotEqual(plan_wave(8, rng(7), ARENA), plan_wave(8, rng(8), ARENA))


def closing_escorts() -> dict[str, list[int]]:
    """Per level, the threat each closing wave of waves 5 to 40 has left for the rest of the wave
    after the brutes' share (a boss takes the same share), slack not taken off."""
    return {level.key: [waves.budget(w, level.wave_size, campaign=True) - COST[BRUTE] * waves.brute_count(w)
                        for w in range(5, 41, 5)]
            for level in difficulty.LEVELS}


def escorts_hold() -> bool:
    """Every closing wave keeps an escort past the slack, and none has less than the one before."""
    return all(min(left) > waves.BUDGET_SLACK and all(b >= a for a, b in zip(left, left[1:]))
               for left in closing_escorts().values())


class CampaignCurve(unittest.TestCase):
    """The campaign's sawtooth (waves.budget_wave). The classic budget above stays as it was."""

    def test_sector_1_and_the_classic_game_keep_the_classic_budget(self):
        for k in (0, 2, 3):
            with mock.patch.object(waves, "SECTOR_STEP_BACK", k):
                self.assertEqual([waves.budget(w, campaign=True) for w in range(1, 6)], [6, 10, 14, 18, 22])
                self.assertEqual([waves.budget(w, 1.4) for w in range(1, 41)],
                                 [int(round((6 + 4 * (w - 1)) * 1.4)) for w in range(1, 41)])

    def test_each_sector_steps_back_and_endless_climbs_on(self):
        with mock.patch.object(waves, "SECTOR_STEP_BACK", 2):
            self.assertEqual([waves.budget(w, campaign=True) for w in range(1, 31)],
                             [6, 10, 14, 18, 22, 18, 22, 26, 30, 34, 30, 34, 38, 42, 46,
                              42, 46, 50, 54, 58, 62, 66, 70, 74, 78, 82, 86, 90, 94, 98])

    def test_the_director_spends_the_campaigns_budget(self):
        with mock.patch.object(waves, "SECTOR_STEP_BACK", 2):
            for campaign, b in ((True, 18), (False, 26)):
                d = Director(rng(3), ARENA, first_wave=6, campaign=campaign)
                due = d.update(FIRST_INTERMISSION + 0.01, 0)       # wave 6 starts
                spent = sum(COST[o.kind] for o in due) + sum(COST[o.kind] for _, o in d._queue)
                self.assertTrue(b - 2 <= spent <= b, f"campaign {campaign}: spent {spent} of {b}")

    def test_the_games_curve_starts_each_sector_lower_climbs_past_and_endless_climbs_on(self):
        """At the game's own step back: a sector's first wave spends less than the sector before's
        last, its own last spends more, and from endless's first wave on each wave adds BUDGET_STEP."""
        n = len(sectors.SECTORS)
        for s in range(2, n + 1):
            first, last = sectors.first_wave(s), sectors.first_wave(s) + sectors.WAVES_PER_SECTOR - 1
            self.assertLess(waves.budget(first, campaign=True), waves.budget(first - 1, campaign=True))
            self.assertGreater(waves.budget(last, campaign=True), waves.budget(first - 1, campaign=True))
        for w in range(sectors.first_wave(n + 1), sectors.first_wave(n + 1) + 20):
            self.assertEqual(waves.budget(w, campaign=True) - waves.budget(w - 1, campaign=True), waves.BUDGET_STEP)

    def test_every_level_keeps_an_escort_at_every_closing_wave(self):
        """With the brutes' share taken off at the real wave, too big a step back would leave a
        boss alone on Cadet (3 waves back leaves none at wave 20)."""
        self.assertTrue(escorts_hold(), closing_escorts())
        with mock.patch.object(waves, "SECTOR_STEP_BACK", 3):
            self.assertFalse(escorts_hold())


class Formations(unittest.TestCase):
    def groups(self, formation):
        return [g for _, _, groups in every_plan() for g in groups if g.formation == formation]

    def test_plan_wave_is_sorted_and_matches_the_groups(self):
        for w in WAVES:
            plan = plan_wave(w, rng(w), ARENA)
            times = [t for t, _ in plan]
            self.assertEqual(times, sorted(times))
            flat = sorted((o for g in plan_groups(w, rng(w), ARENA) for o in g.orders), key=lambda o: o[0])
            self.assertEqual(plan, flat)

    def test_ring_is_even_all_the_way_round(self):
        found = 0
        for g in self.groups("ring"):
            n = len(g.orders)
            self.assertTrue(all(t == g.time for t, _ in g.orders))
            if n < 2:
                continue
            found += 1
            for i in range(n):
                step = wrap(angle(g.orders[(i + 1) % n][1]) - angle(g.orders[i][1]))
                self.assertAlmostEqual(step % (2.0 * math.pi), 2.0 * math.pi / n, places=6)
        self.assertGreater(found, 5)

    def test_arc_is_even_and_60_to_100_degrees(self):
        found = 0
        for g in self.groups("arc"):
            n = len(g.orders)
            self.assertTrue(all(t == g.time for t, _ in g.orders))
            if n < 2:
                continue
            found += 1
            a = [angle(o) for _, o in g.orders]
            steps = [wrap(b - c) for c, b in zip(a, a[1:])]
            self.assertTrue(all(abs(s - steps[0]) < 1e-6 for s in steps))
            span = math.degrees(abs(sum(steps)))
            self.assertTrue(60.0 - 1e-6 <= span <= 100.0 + 1e-6, f"span {span}")
        self.assertGreater(found, 5)

    def test_pincer_is_two_arcs_on_opposite_sides(self):
        found = 0
        for g in self.groups("pincer"):
            n = len(g.orders)
            self.assertTrue(all(t == g.time for t, _ in g.orders))
            if n < 2:
                continue
            found += 1
            first = (n + 1) // 2
            a = [angle(o) for _, o in g.orders]
            one, two = a[:first], a[first:]
            self.assertEqual(len(one) + len(two), n)
            self.assertLessEqual(abs(len(one) - len(two)), 1)

            def centre(arm):
                # An arm's middle: its first angle plus half its signed sweep.
                return arm[0] + sum(wrap(y - x) for x, y in zip(arm, arm[1:])) / 2.0
            self.assertAlmostEqual(abs(wrap(centre(one) - centre(two))), math.pi, places=6)
            for arm in (one, two):
                span = math.degrees(abs(sum(wrap(y - x) for x, y in zip(arm, arm[1:]))))
                self.assertLessEqual(span, 100.0 + 1e-6)
        self.assertGreater(found, 5)

    def test_stream_is_one_angle_every_four_tenths(self):
        found = 0
        for g in self.groups("stream"):
            n = len(g.orders)
            if n < 2:
                continue
            found += 1
            for i, (t, o) in enumerate(g.orders):
                self.assertAlmostEqual(t, g.time + 0.4 * i, places=9)
                self.assertAlmostEqual(wrap(angle(o) - angle(g.orders[0][1])), 0.0, places=9)
        self.assertGreater(found, 5)


class FakeArena:
    """Stands in for the world: enemies arrive when ordered and all die `delay` seconds after the last arrival."""

    def __init__(self, delay: float = 3.0):
        self.delay, self.alive, self.last, self.t = delay, 0, 0.0, 0.0

    def step(self, director: Director, dt: float) -> list[SpawnOrder]:
        orders = director.update(dt, self.alive)
        self.t += dt
        if orders:
            self.alive += len(orders)
            self.last = self.t
        elif self.alive and self.t - self.last >= self.delay:
            self.alive = 0
        return orders


class DirectorFlow(unittest.TestCase):
    def test_twelve_waves_in_order(self):
        d, arena = Director(rng(3), ARENA), FakeArena()
        events, counts, wave_of = [], {}, None
        for _ in range(60000):
            before = d.wave
            orders = arena.step(d, 0.05)
            events.extend(d.events)
            for name, w in d.events:
                if name == "wave_start":
                    wave_of = w
            if orders:
                counts[wave_of] = counts.get(wave_of, 0) + len(orders)
            if ("wave_clear", 12) in events:
                break
            self.assertGreaterEqual(d.wave, before)
        expected = [e for w in range(1, 13) for e in (("wave_start", w), ("wave_clear", w))]
        self.assertEqual(events, expected)
        for w in range(1, 13):
            self.assertTrue(4 <= counts[w] <= 6 + 4 * (w - 1), f"wave {w}: {counts[w]}")

    def test_events_are_for_the_last_update_only(self):
        d = Director(rng(1), ARENA)
        seen_start = 0
        for _ in range(200):
            d.update(0.05, 1)
            if d.events:
                seen_start += 1
                d.update(0.05, 1)
                self.assertEqual(d.events, [])
        self.assertEqual(seen_start, 1)

    def test_intermission_then_fighting(self):
        d = Director(rng(1), ARENA)
        self.assertEqual((d.wave, d.state, d.timer, d.pending), (1, "intermission", FIRST_INTERMISSION, 0))
        for _ in range(39):
            d.update(0.05, 0)
        self.assertEqual(d.state, "intermission")
        self.assertAlmostEqual(d.timer, FIRST_INTERMISSION - 39 * 0.05, places=9)
        d.update(0.05, 0)
        self.assertEqual(d.state, "fighting")
        self.assertEqual(d.events, [("wave_start", 1)])
        self.assertEqual(d.wave, 1)
        self.assertGreater(d.pending, 0)

    def test_pending_counts_down_to_the_plan_and_the_wave_clears(self):
        plan = plan_wave(1, rng(5), ARENA)
        d = Director(rng(5), ARENA)
        got, last_pending = [], None
        for _ in range(4000):
            orders = d.update(0.05, 1)       # something is always alive, so the wave can't clear yet
            if d.state == "fighting":
                if last_pending is None:
                    self.assertEqual(d.pending + len(orders), len(plan))
                else:
                    self.assertEqual(last_pending - d.pending, len(orders))
                last_pending = d.pending
            got += orders
            if last_pending == 0:
                break
        self.assertEqual(sorted((o.kind, o.x, o.z) for o in got), sorted((o.kind, o.x, o.z) for _, o in plan))
        # Everything has arrived and enemies are still alive: not cleared yet.
        self.assertEqual((d.wave, d.state), (1, "fighting"))
        d.update(0.05, 0)
        self.assertEqual(d.events, [("wave_clear", 1)])
        self.assertEqual((d.wave, d.state, d.timer, d.pending), (2, "intermission", INTERMISSION, 0))

    def test_not_cleared_in_the_update_the_last_enemy_arrives(self):
        order = SpawnOrder(DRONE, RING, 0.0)
        with mock.patch.object(waves, "plan_wave", return_value=[(0.3, order)]):
            d = Director(rng(1), ARENA)
            while d.state == "intermission":
                d.update(0.1, 0)
            out = []
            for _ in range(10):
                out = d.update(0.1, 0)
                if out:
                    break
            self.assertEqual(out, [order])
            self.assertEqual((d.events, d.state), ([], "fighting"))
            d.update(0.1, 1)
            self.assertEqual((d.events, d.state), ([], "fighting"))
            d.update(0.1, 0)
            self.assertEqual(d.events, [("wave_clear", 1)])

    def test_the_wave_plays_out_at_the_planned_times(self):
        plan = plan_wave(4, rng(9), ARENA)
        d = Director(rng(9), ARENA, first_wave=4)
        arrivals = []
        while d.state == "intermission":
            d.update(0.05, 1)
        for _ in range(4000):
            n = len(d.update(0.05, 1))                       # alive stays 1, so nothing is skipped
            arrivals += [d.clock] * n
        # Each order shows up in the first update whose clock has reached its time.
        self.assertEqual(len(arrivals), len(plan))
        for (t, _), when in zip(plan, arrivals):
            self.assertTrue(t - 1e-6 <= when <= t + 0.05 + 1e-6, f"{t} vs {when}")

    def test_no_dead_air(self):
        a, b, c = (SpawnOrder(DRONE, RING, 0.0), SpawnOrder(DART, 0.0, RING), SpawnOrder(GUNNER, -RING, 0.0))
        with mock.patch.object(waves, "plan_wave", return_value=[(5.0, a), (5.4, b), (9.0, c)]):
            d = Director(rng(1), ARENA)
            out = []
            while d.state == "intermission":
                out = d.update(0.1, 0)
            # The wave starts with nothing alive and the first order 5 s away: it arrives in that update.
            self.assertEqual(d.events, [("wave_start", 1)])
            self.assertEqual(out, [a])
            self.assertEqual(d.pending, 2)
            # Others keep their spacing: b 0.4 s after a, c 3.6 s after b.
            clock, arrivals = 0.0, {}
            for _ in range(60):
                clock += 0.1
                for o in d.update(0.1, 1):
                    arrivals[o.kind] = clock
            self.assertAlmostEqual(arrivals[DART], 0.4, delta=0.11)
            self.assertAlmostEqual(arrivals[GUNNER] - arrivals[DART], 3.6, delta=0.11)

    def test_dead_air_never_lasts_over_a_second(self):
        d = Director(rng(2), ARENA, first_wave=6)
        arrivals, clock = [], 0.0
        while d.wave == 6:
            clock += 0.05
            arrivals += [clock] * len(d.update(0.05, 0))      # nothing ever stays alive
        gaps = [y - x for x, y in zip(arrivals, arrivals[1:])]
        self.assertTrue(gaps and max(gaps) <= 1.0 + 0.051, max(gaps))
        # The shifted wave still sends exactly what was planned.
        self.assertEqual(len(arrivals), len(plan_wave(6, rng(2), ARENA)))

    def test_no_skip_when_the_next_order_is_close(self):
        o = SpawnOrder(DRONE, RING, 0.0)
        with mock.patch.object(waves, "plan_wave", return_value=[(0.9, o)]):
            d = Director(rng(1), ARENA)
            while d.state == "intermission":
                d.update(0.1, 0)
            self.assertEqual(d.update(0.1, 0), [])          # 0.8 s away: waits
            self.assertEqual(d.pending, 1)

    def test_same_seed_same_orders(self):
        def run(seed):
            d, arena, got = Director(rng(seed), ARENA), FakeArena(), []
            for _ in range(6000):
                got.append(tuple(arena.step(d, 0.05)))
            return got
        self.assertEqual(run(11), run(11))
        self.assertNotEqual(run(11), run(12))

    def test_first_wave_can_be_chosen(self):
        d = Director(rng(1), ARENA, first_wave=7)
        self.assertEqual(d.wave, 7)

    def test_hole_growth_is_unchanged(self):
        self.assertEqual(waves.hole_growth(1), 1.0)
        self.assertAlmostEqual(waves.hole_growth(6), 1.6)
        self.assertEqual(waves.hole_growth(100), 2.5)
        self.assertEqual((FIRST_INTERMISSION, INTERMISSION, SPAWN_MARGIN), (2.0, 3.0, 4.0))


class WorldStillRuns(unittest.TestCase):
    def test_first_waves_in_a_world(self):
        w = World(seed=4)
        started = []
        for _ in range(60 * 14):
            w.step(Actions())
            started += [int(e.value) for e in w.events if e.kind == "wave_start"]
        self.assertEqual(started, [1])
        self.assertGreater(w.enemies.count() + w.kills + w.swallowed, 0)


if __name__ == "__main__":
    unittest.main()
