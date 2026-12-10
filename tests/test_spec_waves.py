"""Tests for the wave director, written from docs/briefs/waves.md alone.

A second, independent reading of the brief: these tests never looked at infall/sim/waves.py or
tests/test_waves.py. They use only the public names the brief lists (plan_wave, Director, SpawnOrder,
hole_growth, FIRST_INTERMISSION, INTERMISSION, SPAWN_MARGIN), plus World for one smoke test.

Run from the project folder:
    .venv\\Scripts\\python.exe -m unittest tests.test_spec_waves -v
"""
from __future__ import annotations

import math
import pathlib
import random
import sys
import unittest

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from infall.sim import waves  # noqa: E402
from infall.sim.actions import Actions  # noqa: E402
from infall.sim.kinds import BRUTE, DART, DRONE, ENEMY_KINDS, GUNNER  # noqa: E402
from infall.sim.tuning import DT, STEP_RATE, Tuning  # noqa: E402
from infall.sim.world import World  # noqa: E402

# ---- numbers the brief gives ----
ARENA = 60.0
COST = {DRONE: 1, DART: 2, GUNNER: 3, BRUTE: 8}
UNLOCK_WAVE = {DRONE: 1, DART: 2, GUNNER: 3, BRUTE: 5}
MAX_ENEMIES = 60
MAX_GROUP = 10
FIRST_GROUP_TIME = 0.5
GROUP_GAP = (4.0, 7.0)               # seconds from one group to the next
STREAM_GAP = 0.4
ARC_SPAN_DEG = (60.0, 100.0)
CIRCLE_TOL = 0.01                    # u
NO_DEAD_AIR_LIMIT = 1.0              # s

# ---- margins I picked where the brief gives none ----
ANG_TOL = 3e-3                       # rad. 0.01 u on a 64 u circle is 1.6e-4 rad; this leaves room for rounding
SLACK = 2.5 * DT                     # an update-sized wobble when times come from a Director run
LINGER = 3.0                         # fake enemies stay alive this long after the last one arrives

SEEDS = range(6)
WAVES = range(1, 31)
LATE_WAVES = (35, 40, 45, 50)


def budget(wave: int) -> int:
    return 6 + 4 * (wave - 1)


def plan_for(wave: int, seed: int, arena: float = ARENA):
    return waves.plan_wave(wave, np.random.default_rng([seed, wave]), arena)


def angle_of(o) -> float:
    return math.atan2(o.z, o.x) % (2.0 * math.pi)


def angle_gap(a: float, b: float) -> float:
    return abs((a - b + math.pi) % (2.0 * math.pi) - math.pi)


# ----------------------------------------------------------------------------- formations
TWO_PI = 2.0 * math.pi


def _even(rel: list[float]) -> bool:
    if len(rel) < 3:
        return True
    d = np.diff(rel)
    return float(d.max() - d.min()) <= ANG_TOL


def _arc_span_ok(rel: list[float]) -> bool:
    """Evenly spaced over an arc whose end-to-end span is 60-100 degrees. A reading where the n members
    are spread over the arc with one more gap (span (n-1)/n of it) is allowed too."""
    n = len(rel)
    lo = math.radians(ARC_SPAN_DEG[0]) * (n - 1) / n - ANG_TOL
    hi = math.radians(ARC_SPAN_DEG[1]) + ANG_TOL
    return _even(rel) and lo <= rel[-1] <= hi


def formations_matching(angles: list[float]) -> set[str]:
    """Which of ring / arc / pincer a set of simultaneous arrivals could be (empty: none)."""
    n = len(angles)
    a = sorted(x % TWO_PI for x in angles)
    gaps = [(a[(i + 1) % n] - a[i]) % TWO_PI for i in range(n)]
    out: set[str] = set()
    if all(abs(g - TWO_PI / n) <= ANG_TOL for g in gaps):
        out.add("ring")
    k = max(range(n), key=lambda i: gaps[i])
    s = (k + 1) % n
    rel = [(a[(s + i) % n] - a[s]) % TWO_PI for i in range(n)]
    if _arc_span_ok(rel):
        out.add("arc")
    for size in {n // 2, n - n // 2}:
        for s in range(n):
            part_a = [a[(s + i) % n] for i in range(size)]
            part_b = [a[(s + size + i) % n] for i in range(n - size)]
            rel_a = [(x - part_a[0]) % TWO_PI for x in part_a]
            rel_b = [(x - part_b[0]) % TWO_PI for x in part_b]
            if not (_even(rel_a) and _even(rel_b)):
                continue
            if rel_a[-1] > math.radians(ARC_SPAN_DEG[1]) + ANG_TOL or rel_b[-1] > math.radians(ARC_SPAN_DEG[1]) + ANG_TOL:
                continue
            centre_a, centre_b = part_a[0] + rel_a[-1] / 2.0, part_b[0] + rel_b[-1] / 2.0
            if abs(angle_gap(centre_a, centre_b) - math.pi) <= 2.0 * ANG_TOL:
                out.add("pincer")
    return out


# ----------------------------------------------------------------------------- the rule checks
class WaveChecks(unittest.TestCase):
    """The brief's rules as checks on one wave's list of (seconds, order). Subclasses call them on
    plan_wave's output and on what a Director really delivered."""

    def check_sorted(self, plan):
        times = [float(t) for t, _ in plan]
        self.assertEqual(times, sorted(times), "not sorted by time")

    def check_circle(self, plan, arena):
        r = arena + waves.SPAWN_MARGIN
        for _, o in plan:
            self.assertAlmostEqual(math.hypot(o.x, o.z), r, delta=CIRCLE_TOL, msg=f"order {o}")

    def check_budget_and_cap(self, plan, wave):
        total = sum(COST[o.kind] for _, o in plan)
        self.assertLessEqual(total, budget(wave), "over budget")
        self.assertGreaterEqual(total, budget(wave) - 2, "under budget - 2")
        self.assertLessEqual(len(plan), MAX_ENEMIES)
        self.assertGreater(len(plan), 0)

    def check_unlocks(self, plan, wave):
        kinds = {o.kind for _, o in plan}
        for kind in kinds:
            self.assertIn(kind, ENEMY_KINDS)
            self.assertGreaterEqual(wave, UNLOCK_WAVE[kind], f"kind {kind} before its unlock wave")
        if wave == 1:
            self.assertEqual(kinds, {DRONE})
        if wave >= 3:
            self.assertGreaterEqual(len(kinds), 2, f"kinds {kinds}")

    def check_brute_count(self, plan, wave):
        brutes = sum(1 for _, o in plan if o.kind == BRUTE)
        self.assertEqual(brutes, wave // 5 if wave % 5 == 0 else 0)

    def split_groups(self, plan, time_tol=1e-9, chain_tol=1e-6):
        """Cut the schedule into groups. Simultaneous orders are one cluster; clusters of one enemy that
        follow each other 0.4 s apart are a stream. (Groups start at least 4 s apart, so a stream of up to
        10 never runs into the next group.)"""
        clusters: list[list] = []
        for t, o in plan:
            if clusters and abs(float(t) - clusters[-1][0][0]) <= time_tol:
                clusters[-1].append((float(t), o))
            else:
                clusters.append([(float(t), o)])
        groups: list[list[list]] = []
        for c in clusters:
            prev = groups[-1] if groups else None
            if (prev is not None and len(c) == 1 and all(len(x) == 1 for x in prev)
                    and abs(c[0][0] - prev[-1][0][0] - STREAM_GAP) <= chain_tol):
                prev.append(c)
            else:
                groups.append([c])
        return groups

    def check_groups(self, plan, check_timing=True, time_tol=1e-9, chain_tol=1e-6, slack=1e-6):
        """Group sizes, one kind per group, formations, and (optionally) when groups arrive.
        Returns the formations seen, by name, when they could only be that one."""
        groups = self.split_groups(plan, time_tol, chain_tol)
        seen: list[str] = []
        for g in groups:
            orders = [o for c in g for _, o in c]
            self.assertEqual(len({o.kind for o in orders}), 1, "a group mixes kinds")
            self.assertLessEqual(len(orders), MAX_GROUP, "a group is bigger than 10")
            if len(g) > 1:
                x0, z0 = orders[0].x, orders[0].z
                for o in orders:
                    self.assertAlmostEqual(o.x, x0, delta=CIRCLE_TOL)         # a stream comes from one angle
                    self.assertAlmostEqual(o.z, z0, delta=CIRCLE_TOL)
                seen.append("stream")
            elif len(orders) >= 2:
                found = formations_matching([angle_of(o) for o in orders])
                self.assertTrue(found, f"{len(orders)} simultaneous orders match no ring, arc or pincer")
                if len(found) == 1:
                    seen.append(next(iter(found)))
        if check_timing:
            self.assertAlmostEqual(groups[0][0][0][0], FIRST_GROUP_TIME, delta=slack + 1e-9)
            for g, h in zip(groups, groups[1:]):
                start_to_start = h[0][0][0] - g[0][0][0]
                end_to_start = h[0][0][0] - g[-1][0][0]
                self.assertGreaterEqual(start_to_start, GROUP_GAP[0] - slack)
                self.assertLessEqual(end_to_start, GROUP_GAP[1] + slack)
        return seen

    def check_brutes_come_last(self, plan, wave, chain_tol=1e-6):
        groups = self.split_groups(plan, chain_tol=chain_tol)
        brute_groups = [g for g in groups if any(o.kind == BRUTE for c in g for _, o in c)]
        if wave % 5:
            self.assertEqual(brute_groups, [])
            return
        self.assertEqual(len(brute_groups), 1, "the brutes are not all in one group")
        self.assertIs(brute_groups[0], groups[-1], "the brutes are not the last group")

    def check_all(self, plan, wave, arena, check_timing=True, time_tol=1e-9, chain_tol=1e-6, slack=1e-6):
        self.check_sorted(plan)
        self.check_circle(plan, arena)
        self.check_budget_and_cap(plan, wave)
        self.check_unlocks(plan, wave)
        self.check_brute_count(plan, wave)
        seen = self.check_groups(plan, check_timing, time_tol, chain_tol, slack)
        self.check_brutes_come_last(plan, wave, chain_tol)
        return seen


# ----------------------------------------------------------------------------- plan_wave
class PlanRules(WaveChecks):
    def each(self, check, waves_=WAVES, seeds=SEEDS, arena=ARENA):
        """Run check(wave, seed, plan) on every case; fail once, naming the first few bad cases."""
        bad, n = [], 0
        for w in waves_:
            for s in seeds:
                n += 1
                try:
                    check(w, s, plan_for(w, s, arena))
                except AssertionError as e:
                    bad.append(f"wave {w} seed {s}: {str(e).splitlines()[0] if str(e) else e!r}")
        if bad:
            self.fail(f"{len(bad)} of {n} cases failed; first: " + " | ".join(bad[:4]))

    def test_sorted_by_time_and_every_order_is_on_the_spawn_circle(self):
        for arena in (60.0, 45.0):
            def check(w, s, plan):
                self.check_sorted(plan)
                self.check_circle(plan, arena)
            self.each(check, arena=arena)

    def test_threat_budget(self):
        self.each(lambda w, s, plan: self.check_budget_and_cap(plan, w))

    def test_wave_1_is_a_few_drones(self):
        def check(w, s, plan):
            self.assertEqual({o.kind for _, o in plan}, {DRONE})
            self.assertTrue(4 <= len(plan) <= 6, f"{len(plan)} drones")
        self.each(check, waves_=[1])

    def test_unlocks_and_two_kinds_from_wave_3(self):
        self.each(lambda w, s, plan: self.check_unlocks(plan, w))

    def test_every_fifth_wave_has_w_div_5_brutes_and_others_have_none(self):
        self.each(lambda w, s, plan: self.check_brute_count(plan, w))

    def test_brutes_all_come_in_the_last_group(self):
        self.each(lambda w, s, plan: self.check_brutes_come_last(plan, w))

    def test_the_first_group_arrives_half_a_second_in(self):
        self.each(lambda w, s, plan: self.assertAlmostEqual(float(plan[0][0]), FIRST_GROUP_TIME, delta=1e-6))

    def test_groups_have_one_kind_one_to_ten_enemies_and_a_formation(self):
        self.each(lambda w, s, plan: self.check_groups(plan, check_timing=False))

    def test_groups_arrive_4_to_7_s_apart(self):
        self.each(lambda w, s, plan: self.check_groups(plan, check_timing=True))

    def test_no_two_orders_arrive_less_than_a_stream_step_apart_unless_together(self):
        def check(w, s, plan):
            times = sorted({round(float(t), 9) for t, _ in plan})
            for a, b in zip(times, times[1:]):
                self.assertGreaterEqual(b - a, STREAM_GAP - 1e-6)
                self.assertLessEqual(b - a, GROUP_GAP[1] + 1e-6)
        self.each(check)

    def test_all_four_formations_and_all_four_kinds_get_used(self):
        formations: set[str] = set()
        kinds: set[int] = set()

        def check(w, s, plan):
            formations.update(self.check_groups(plan, check_timing=False))
            kinds.update(o.kind for _, o in plan)
        self.each(check, waves_=range(3, 31))
        self.assertTrue({"ring", "arc", "pincer", "stream"} <= formations, f"seen {sorted(formations)}")
        self.assertEqual(kinds, set(ENEMY_KINDS))

    def test_waves_differ_from_one_seed_to_the_next(self):
        for w in (3, 6, 9, 12):
            plans = {tuple((round(float(t), 6), o.kind, round(o.x, 6), round(o.z, 6)) for t, o in plan_for(w, s))
                     for s in range(10)}
            self.assertGreaterEqual(len(plans), 8, f"wave {w}: only {len(plans)} different plans from 10 seeds")

    def test_endless_waves_keep_the_rules(self):
        self.each(lambda w, s, plan: self.check_all(plan, w, ARENA), waves_=LATE_WAVES, seeds=range(3))

    def test_the_same_seed_gives_the_same_plan(self):
        for w in (1, 2, 5, 10, 17, 30):
            for s in range(3):
                random.seed(1)
                np.random.seed(1)
                a = plan_for(w, s)
                random.seed(777)
                np.random.seed(777)               # the global generators must not matter
                b = plan_for(w, s)
                self.assertEqual(len(a), len(b))
                for (ta, oa), (tb, ob) in zip(a, b):
                    self.assertEqual((float(ta), oa.kind, oa.x, oa.z), (float(tb), ob.kind, ob.x, ob.z))


class HoleGrowth(unittest.TestCase):
    def test_constants(self):
        self.assertEqual(waves.FIRST_INTERMISSION, 2.0)
        self.assertEqual(waves.INTERMISSION, 3.0)
        self.assertEqual(waves.SPAWN_MARGIN, 4.0)

    def test_hole_growth_starts_at_1_and_never_shrinks(self):
        self.assertAlmostEqual(waves.hole_growth(1), 1.0, places=12)
        last = 1.0
        for w in range(1, 41):
            g = waves.hole_growth(w)
            self.assertGreaterEqual(g, last - 1e-12)
            last = g
        self.assertGreater(waves.hole_growth(10), 1.0)

    def test_the_hole_stays_at_or_below_2_5_r_s(self):
        # From docs/briefs/enemies.md ("up to r_s = 2.5"), not from the waves brief.
        for w in range(1, 41):
            self.assertLessEqual(waves.hole_growth(w), 2.5 + 1e-9)


# ----------------------------------------------------------------------------- the Director
class Fake:
    """Drives a Director the way World would, with an invented count of live enemies.

    mode "linger": enemies stay alive until LINGER s after the last one arrives, then all die at once.
    mode "hold":   one enemy is always alive while the wave is still sending (never "dead air").
    mode "dead":   nobody is ever alive (every gap is dead air).
    mode "forever": somebody is always alive (the wave can never be cleared).
    """

    def __init__(self, seed, mode, arena=ARENA, first_wave=1):
        self.d = waves.Director(np.random.default_rng(seed), arena, first_wave=first_wave)
        self.mode = mode
        self.step = 0
        self.trace: list[tuple] = []        # (step, wave, state, timer, pending) after each update
        self.events: list[tuple] = []       # (step, name, wave)
        self.orders: list[tuple] = []       # (step, wave, order)
        self.empty_events_after_event: list[bool] = []
        self.start_step: dict[int, int] = {}
        self.clear_step: dict[int, int] = {}
        self._arrived = 0
        self._last_arrival = None
        self._wave = None

    def _alive(self) -> int:
        d = self.d
        if self.mode == "dead":
            return 0
        if self.mode == "forever":
            return 1
        if d.state != "fighting":
            return 0
        since = math.inf if self._last_arrival is None else (self.step - self._last_arrival) * DT
        hold = LINGER if self.mode == "linger" else 1.0
        if d.pending > 0 or since < hold:
            return self._arrived if self.mode == "linger" else 1
        return 0

    def run(self, until_clear=None, seconds=1500.0):
        for _ in range(int(seconds * STEP_RATE)):
            alive = self._alive()
            self.step += 1
            orders = self.d.update(DT, alive)
            d = self.d
            ev = [tuple(e) for e in d.events]
            self.trace.append((self.step, d.wave, d.state, float(d.timer), int(d.pending)))
            for name, w in ev:
                self.events.append((self.step, name, w))
                if name == "wave_start":
                    self.start_step[w], self._wave, self._arrived, self._last_arrival = self.step, w, 0, None
                elif name == "wave_clear":
                    self.clear_step[w] = self.step
            for o in orders:
                self.orders.append((self.step, self._wave, o))
            if orders:
                self._arrived += len(orders)
                self._last_arrival = self.step
            if until_clear is not None and any(name == "wave_clear" and w == until_clear for name, w in ev):
                return self
        if until_clear is not None:
            raise AssertionError(f"wave {until_clear} never cleared in {seconds:g} s; events {self.events[-4:]}")
        return self

    def plan_of(self, wave):
        start = self.start_step[wave]
        return [((step - start) * DT, o) for step, w, o in self.orders if w == wave]


class DirectorRuns(WaveChecks):
    @classmethod
    def setUpClass(cls):
        cls.linger = Fake(5, "linger").run(until_clear=12)
        cls.dead = Fake(5, "dead").run(until_clear=6)
        cls.hold = Fake(5, "hold").run(until_clear=6)

    # ---- the start
    def test_it_starts_in_the_first_intermission(self):
        d = waves.Director(np.random.default_rng(0), ARENA)
        self.assertEqual(d.wave, 1)
        self.assertEqual(d.state, "intermission")
        self.assertAlmostEqual(d.timer, waves.FIRST_INTERMISSION, places=9)
        self.assertEqual(list(d.events), [])

    def test_the_first_wave_starts_after_the_first_intermission(self):
        f = Fake(1, "dead").run(seconds=2.4)
        starts = [(s, n, w) for s, n, w in f.events if n == "wave_start"]
        self.assertEqual([(n, w) for _, n, w in starts], [("wave_start", 1)])
        self.assertAlmostEqual(starts[0][0] * DT, waves.FIRST_INTERMISSION, delta=SLACK)
        self.assertEqual([o for s, w, o in f.orders if s < starts[0][0]], [])
        for step, wave, state, timer, pending in f.trace:
            if step < starts[0][0]:
                self.assertEqual((wave, state), (1, "intermission"))
        timers = [t for (s, _, st, t, _) in f.trace if st == "intermission"]
        for a, b in zip(timers, timers[1:]):
            self.assertAlmostEqual(a - b, DT, places=6)                        # it counts down in real steps

    # ---- events, waves and states over 12 waves
    def test_events_come_in_order_through_12_waves(self):
        expect = []
        for n in range(1, 13):
            expect += [("wave_start", n), ("wave_clear", n)]
        self.assertEqual([(name, w) for _, name, w in self.linger.events], expect)

    def test_events_hold_the_last_update_only(self):
        f = self.linger
        steps = [s for s, _, _ in f.events]
        self.assertEqual(len(steps), len(set(steps)), "two events in one update")
        # the update right after any event has no events of its own
        ev_steps = set(steps)
        for s in steps:
            self.assertNotIn(s + 1, ev_steps)

    def test_wave_and_state_change_as_described(self):
        f = self.linger
        for n in range(1, 13):
            s0, s1 = f.start_step[n], f.clear_step[n]
            self.assertLess(s0, s1)
            for step, wave, state, timer, pending in f.trace[s0 - 1:s1 - 1]:    # trace[i] is step i+1
                self.assertEqual((wave, state), (n, "fighting"), f"step {step}")
            step, wave, state, timer, pending = f.trace[s1 - 1]                 # the update that cleared it
            self.assertEqual((wave, state), (n + 1, "intermission"))
            self.assertAlmostEqual(timer, waves.INTERMISSION, delta=SLACK)
            if n < 12:
                gap = f.start_step[n + 1] - s1
                self.assertAlmostEqual(gap * DT, waves.INTERMISSION, delta=SLACK)
                for step, wave, state, timer, pending in f.trace[s1:f.start_step[n + 1] - 1]:
                    self.assertEqual((wave, state), (n + 1, "intermission"), f"step {step}")
        starts = [s for s, name, _ in f.events if name == "wave_start"]
        self.assertAlmostEqual(starts[0] * DT, waves.FIRST_INTERMISSION, delta=SLACK)

    def test_the_intermission_timer_counts_down(self):
        f = self.linger
        for n in range(1, 12):
            seg = f.trace[f.clear_step[n] - 1:f.start_step[n + 1] - 1]
            timers = [t for (_, _, st, t, _) in seg if st == "intermission"]
            self.assertGreater(len(timers), 100)
            for a, b in zip(timers, timers[1:]):
                self.assertAlmostEqual(a - b, DT, places=6)
            self.assertGreaterEqual(min(timers), -1e-9)

    def test_nothing_is_sent_during_an_intermission(self):
        f = self.linger
        for step, wave, o in f.orders:
            self.assertEqual(f.trace[step - 1][2], "fighting")

    def test_pending_counts_down_to_zero(self):
        f = self.linger
        per_step: dict[int, int] = {}
        for step, w, o in f.orders:
            per_step[step] = per_step.get(step, 0) + 1
        for n in range(1, 13):
            total = sum(1 for _, w, _ in f.orders if w == n)
            self.assertGreater(total, 0)
            arrived = 0
            last = None
            for step, wave, state, timer, pending in f.trace[f.start_step[n] - 1:f.clear_step[n] - 1]:
                arrived += per_step.get(step, 0)
                self.assertEqual(pending, total - arrived, f"wave {n} step {step}")
                if last is not None:
                    self.assertLessEqual(pending, last)
                last = pending
            self.assertEqual(last, 0)

    def test_a_wave_is_not_cleared_while_an_enemy_is_alive(self):
        f = self.linger
        for n in range(1, 13):
            last_arrival = max(s for s, w, _ in f.orders if w == n)
            held = (f.clear_step[n] - last_arrival) * DT
            self.assertGreaterEqual(held, LINGER - SLACK, f"wave {n} cleared while enemies were alive")
            self.assertLessEqual(held, LINGER + SLACK, f"wave {n} cleared late")
        # and when somebody is always alive it is never cleared
        stuck = Fake(2, "forever").run(seconds=90.0)
        self.assertEqual([n for _, n, _ in stuck.events], ["wave_start"])
        self.assertEqual(stuck.d.pending, 0)
        self.assertEqual((stuck.d.wave, stuck.d.state), (1, "fighting"))

    def test_the_clear_comes_after_the_update_that_sent_the_last_enemy(self):
        f = self.dead
        arrival_steps = {s for s, _, _ in f.orders}
        for s, name, w in f.events:
            if name == "wave_clear":
                self.assertNotIn(s, arrival_steps, "cleared in an update that sent enemies")
                last = max(a for a, wv, _ in f.orders if wv == w)
                self.assertLessEqual(s - last, 3)

    # ---- the orders
    def test_the_orders_follow_every_rule(self):
        f = self.linger
        for n in range(1, 13):
            with self.subTest(wave=n):
                self.check_all(f.plan_of(n), n, ARENA, check_timing=True, chain_tol=0.02, slack=SLACK)

    def test_orders_use_the_arena_it_was_given(self):
        f = Fake(3, "linger", arena=45.0).run(until_clear=2)
        for n in (1, 2):
            self.check_circle(f.plan_of(n), 45.0)
        for step, w, o in f.orders:
            self.assertAlmostEqual(math.hypot(o.x, o.z), 45.0 + waves.SPAWN_MARGIN, delta=CIRCLE_TOL)

    def test_it_can_start_at_a_later_wave(self):
        f = Fake(4, "dead", first_wave=5).run(until_clear=5)
        self.assertEqual([(n, w) for _, n, w in f.events][:2], [("wave_start", 5), ("wave_clear", 5)])
        plan = f.plan_of(5)
        self.check_all(plan, 5, ARENA, check_timing=False, chain_tol=0.02)
        self.assertEqual(sum(1 for _, o in plan if o.kind == BRUTE), 1)

    def test_the_same_seed_gives_the_same_orders_and_events(self):
        def log(seed):
            random.seed(seed + 100)
            np.random.seed(seed + 100)
            f = Fake(seed, "linger").run(until_clear=4)
            return f.events, [(s, w, o.kind, o.x, o.z) for s, w, o in f.orders]
        self.assertEqual(log(9), log(9))
        self.assertNotEqual(log(9), log(10))

    # ---- no dead air
    def test_no_dead_air(self):
        a, b = self.hold, self.dead
        closed, pulled = 0, []
        for n in range(1, 7):
            with self.subTest(wave=n):
                oa = [(s, o) for s, w, o in a.orders if w == n]
                ob = [(s, o) for s, w, o in b.orders if w == n]
                self.assertEqual([(o.kind, o.x, o.z) for _, o in oa], [(o.kind, o.x, o.z) for _, o in ob],
                                 "the same orders in the same order")
                ta = [(s - a.start_step[n]) * DT for s, _ in oa]
                tb = [(s - b.start_step[n]) * DT for s, _ in ob]
                self.assertAlmostEqual(tb[0], FIRST_GROUP_TIME, delta=SLACK)        # 0.5 s away is not "dead air"
                self.assertAlmostEqual(ta[0], FIRST_GROUP_TIME, delta=SLACK)
                for i in range(len(ta) - 1):
                    gap_a, gap_b = ta[i + 1] - ta[i], tb[i + 1] - tb[i]
                    if gap_a <= NO_DEAD_AIR_LIMIT - 0.05:
                        self.assertAlmostEqual(gap_b, gap_a, delta=SLACK, msg=f"order {i}: spacing was kept")
                    elif gap_a >= NO_DEAD_AIR_LIMIT + 0.05:
                        self.assertLessEqual(gap_b, SLACK, f"order {i}: a gap of {gap_a:.2f} s was not closed")
                        closed += 1
                    self.assertLessEqual(gap_b, NO_DEAD_AIR_LIMIT + 0.05)
                if n >= 3:
                    pulled.append(ta[-1] - tb[-1])
        self.assertGreater(closed, 0, "no gap longer than 1 s was closed")
        self.assertGreater(max(pulled), 2.0, "no wave was pulled forward by dead air")

    def test_dead_air_closes_up_but_a_stream_keeps_its_pacing(self):
        f = self.dead
        saw_stream = False
        for n in range(1, 7):
            plan = f.plan_of(n)
            for g in self.split_groups(plan, chain_tol=0.02):
                if len(g) > 1:
                    saw_stream = True
                    for c, d in zip(g, g[1:]):
                        self.assertAlmostEqual(d[0][0] - c[0][0], STREAM_GAP, delta=0.02)
        self.assertTrue(saw_stream, "no stream appeared in 6 waves; the test learned nothing")

    def test_dead_air_needs_the_wave_to_be_fighting(self):
        # During an intermission nothing is sent, even when no enemy is alive.
        f = Fake(6, "dead").run(until_clear=3)
        for step, wave, o in f.orders:
            self.assertEqual(f.trace[step - 1][2], "fighting")
        for n in (2, 3):
            self.assertAlmostEqual((f.start_step[n] - f.clear_step[n - 1]) * DT, waves.INTERMISSION, delta=SLACK)


class WorldSmoke(unittest.TestCase):
    def test_the_world_sends_wave_1_drones_on_the_spawn_circle_at_the_right_time(self):
        w = World(seed=2, tuning=Tuning(invincible=True))
        started, spawns = None, []
        for _ in range(int(5.0 * STEP_RATE)):
            w.step(Actions())
            for e in w.events:
                if e.kind == "wave_start":
                    started = w.time
                if e.kind == "spawn":
                    spawns.append((w.time, e))
        self.assertIsNotNone(started)
        self.assertAlmostEqual(started, waves.FIRST_INTERMISSION, delta=SLACK + DT)
        self.assertGreaterEqual(len(spawns), 1)
        self.assertAlmostEqual(spawns[0][0], waves.FIRST_INTERMISSION + FIRST_GROUP_TIME, delta=SLACK + DT)
        for _, e in spawns:
            self.assertEqual(int(e.value), DRONE)
            self.assertAlmostEqual(math.hypot(e.x, e.z), ARENA + waves.SPAWN_MARGIN, delta=CIRCLE_TOL)


if __name__ == "__main__":
    unittest.main()

