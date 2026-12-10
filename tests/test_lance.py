"""Checks the light-path lance (phase 4, step 1b, Part B of docs/briefs/weapons.md): its path against
the pulsar beam's tracer and the lens's companion step, the edge, its ends, the companion, its hits,
how each boss takes it, when the autopilot presses it, and that runs with it repeat.

Run from the project folder:
    .venv\\Scripts\\python.exe -m unittest tests.test_lance -v
"""
import math
import pathlib
import sys
import unittest
from unittest import mock

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from infall.render import lens  # noqa: E402
from infall.sim import beam, bosses, companion, lance, weapons  # noqa: E402
from infall.sim.actions import Actions  # noqa: E402
from infall.sim.autopilot import autopilot  # noqa: E402
from infall.sim.kinds import BRUTE, DRONE, GIANT, ORBITER, SHADE  # noqa: E402
from infall.sim.tuning import DT, Tuning  # noqa: E402
from infall.sim.world import World  # noqa: E402

LANCE = weapons.LANCE
B_CRIT = beam.B_CRIT


def edge_rule(r0: float) -> float:
    """The edge for an inward ray from r0 r_s out: how near the centre its straight aim line may
    pass before the light falls in. From 1/b^2 = 1/d^2 - 1/r0^3 at b = B_CRIT."""
    return B_CRIT / math.sqrt(1.0 + B_CRIT * B_CRIT / r0 ** 3)


def start_at(r0: float, d: float) -> tuple[float, float, float, float]:
    """A start r0 from the hole on the -x side, heading in, whose aim line passes d from the centre."""
    s = d / r0
    return -r0, 0.0, math.sqrt(1.0 - s * s), s


def armed(**tuning) -> World:
    """The sandbox (no waves), the ship invincible, with the lance."""
    return World(seed=1, tuning=Tuning(waves=False, invincible=True, weapon=LANCE, **tuning))


def put(world: World, kind: int, x: float, z: float) -> int:
    """An enemy at rest at (x, z)."""
    k = world.spawn_enemy(kind, x, z)
    assert k is not None
    world.enemies.pos[k] = (x, z)
    world.enemies.vel[k] = 0.0
    return k


def burn_through(world: World, held: dict, aim=(1.0, 0.0)) -> list:
    """A whole lance along aim, with each enemy of `held` (slot: place) put back at rest in its
    place before every step. Returns every event as (kind, value)."""
    seen = []
    for n in range(round(lance.TIME / DT) + 2):
        for k, at in held.items():
            if world.enemies.alive[k]:
                world.enemies.pos[k] = at
                world.enemies.vel[k] = 0.0
        world.step(Actions(weapon=n == 0, aim=aim))
        seen += [(e.kind, int(e.value)) for e in world.events]
    assert world.lance_left == 0.0
    return seen


class ThePath(unittest.TestCase):
    def test_it_takes_the_beams_steps(self):
        for b in (0.0, 0.5, 1.5, 2.5, 2.59, 2.6, 2.61, 2.7, 3.0, 4.0, 5.0, 8.0, 20.0, 40.0):
            x0 = -math.sqrt(beam.BOUND_RADIUS ** 2 - b * b)
            status, pos, vel, steps = beam.trace_ray((x0, 0.0, b), (1.0, 0.0, 0.0))
            pts, mine, count, v = lance.trace_one(x0, b, 1.0, 0.0, beam.BOUND_RADIUS, max_steps=beam.MAX_STEPS,
                                                  clip=False)
            self.assertEqual((mine, count), (status, steps), b)
            self.assertEqual(len(pts), steps + 1)                                    # every point kept
            self.assertLess(math.hypot(pos[0] - pts[-1][0], pos[2] - pts[-1][1]), 1e-6, b)
            self.assertLess(math.hypot(vel[0] - v[0], vel[2] - v[1]), 1e-6, b)

    def test_every_point_is_the_beams(self):
        """Stopped after n steps, beam.trace_ray is where the path's point n is."""
        for b in (2.7, 4.0):
            x0 = -math.sqrt(40.0 ** 2 - b * b)
            pts, _, steps, _ = lance.trace_one(x0, b, 1.0, 0.0, 40.0, clip=False)
            self.assertGreater(steps, 30)
            for n in range(1, steps + 1, 7):
                _, pos, _, _ = beam.trace_ray((x0, 0.0, b), (1.0, 0.0, 0.0), max_steps=n)
                self.assertLess(math.hypot(pos[0] - pts[n][0], pos[2] - pts[n][1]), 1e-6, (b, n))

    def test_the_world_path_is_that_trace_scaled_and_turned(self):
        for start, aim, end, want in (((-12.0, 5.0), (1.0, -0.05), "escaped", lance.ENDS),      # past the hole
                                      ((-12.0, 3.0), (1.0, -0.1), "captured", lance.FALLS)):    # into it
            for rs, turn in ((1.0, 0.0), (2.5, 0.7), (1.7, -2.4)):
                c, s = math.cos(turn), math.sin(turn)
                spin = np.array([[c, s], [-s, c]])                      # row vectors: p @ spin turns p by `turn`
                one, status, steps, _ = lance.trace_one(*start, *aim, 24.0, lance.LENGTH / rs)
                self.assertEqual(status, end)
                self.assertGreater(steps, 20)
                points, got = lance.path(np.array(start) @ spin * rs, np.array(aim) @ spin, rs, 24.0 * rs)
                self.assertEqual(got, want)
                np.testing.assert_allclose(points, np.array(one) @ spin * rs, atol=1e-9)

    def test_it_falls_inside_the_edge_and_goes_on_outside_it(self):
        for r0 in (4.0, 6.0, 10.0, 24.0, 40.0):
            rule = edge_rule(r0)
            for d, want in ((0.5 * rule, "captured"), (0.99 * rule, "captured"), (1.01 * rule, "escaped"),
                            (1.5 * rule, "escaped")):
                pts, status, _, _ = lance.trace_one(*start_at(r0, d), 60.0, lance.LENGTH)
                self.assertEqual(status, want, (r0, d))
                r_end = math.hypot(*pts[-1])
                if want == "captured":
                    self.assertLess(r_end, 1.0)
                else:
                    self.assertAlmostEqual(r_end, 60.0)                 # cut on the reach's circle

    def test_the_edge_close_in_is_not_the_flat_one(self):
        self.assertAlmostEqual(edge_rule(4.0), 2.47, delta=0.005)
        _, status, _, _ = lance.trace_one(*start_at(4.0, 2.53), 60.0)   # inside 2.598, outside the true edge
        self.assertEqual(status, "escaped")
        _, status, _, _ = lance.trace_one(*start_at(40.0, 2.53), 60.0)  # from far out the same line falls in
        self.assertEqual(status, "captured")

    def test_an_aim_away_from_the_hole_never_falls(self):
        for r0 in (3.0, 4.0, 10.0, 24.0):
            for deg in range(0, 91, 5):                                 # from straight out to sideways
                a = math.radians(deg)
                _, status, _, _ = lance.trace_one(-r0, 0.0, -math.cos(a), math.sin(a), 60.0)
                self.assertEqual(status, "escaped", (r0, deg))

    def test_just_past_the_edge_it_curves_round_behind_the_hole(self):
        rs = 2.5
        nose = np.array([-25.0, 0.0])
        s = 1.08 * edge_rule(10.0) / 10.0
        aim = np.array([math.sqrt(1.0 - s * s), s])
        points, status = lance.path(nose, aim, rs, 60.0)
        self.assertEqual(status, lance.ENDS)
        heading = np.diff(points, axis=0)
        turn = math.atan2(aim[0] * heading[-1][1] - aim[1] * heading[-1][0], float(heading[-1] @ aim))
        self.assertLess(turn, -math.radians(60.0))                      # turned far round, toward the hole's side
        straight = nose + aim * 80.0
        self.assertGreater(float(np.hypot(*(points[-1] - straight))), 40.0)

    def test_the_ends(self):
        p, status = lance.path((0.0, 40.0), (0.0, 0.0), 1.5, 60.0)      # no aim: no length
        self.assertEqual((p.tolist(), status), ([[0.0, 40.0], [0.0, 40.0]], lance.ENDS))
        p, status = lance.path((0.0, 70.0), (0.0, 1.0), 1.5, 60.0)      # beyond the reach, heading out: none either
        self.assertEqual((p.tolist(), status), ([[0.0, 70.0], [0.0, 70.0]], lance.ENDS))
        p, status = lance.path((0.0, 70.0), (1.0, -0.5), 1.5, 60.0)     # heading in from out there: it ends where
        self.assertEqual(status, lance.ENDS)                            # it passes back out through its own distance
        self.assertAlmostEqual(float(np.hypot(*p[-1])), 70.0)
        self.assertGreater(float(np.hypot(*(p[-1] - p[0]))), 20.0)
        p, status = lance.path((0.0, 0.5), (1.0, 0.0), 1.5, 60.0)       # inside the hole (the ship never is)
        self.assertEqual((len(p), status), (2, lance.FALLS))

    def test_one_that_winds_round_the_hole_ends_within_its_steps_and_its_length(self):
        rs = 2.5
        lo, hi = 0.9 * edge_rule(10.0), 1.1 * edge_rule(10.0)           # the step's own edge, by bisection
        for _ in range(60):
            mid = 0.5 * (lo + hi)
            if lance.trace_one(*start_at(10.0, mid), 200.0, max_steps=100_000, clip=False)[1] == "captured":
                lo = mid
            else:
                hi = mid
        self.assertAlmostEqual(hi, edge_rule(10.0), delta=1e-3)
        for d in (lo, hi, hi + 1e-6, hi + 1e-4):
            x, z, vx, vz = start_at(10.0, d)
            points, status = lance.path((x * rs, z * rs), (vx, vz), rs, 60.0)
            self.assertLessEqual(len(points), lance.STEPS + 1)
            self.assertLessEqual(float(np.hypot(*np.diff(points, axis=0).T).sum()), lance.LENGTH + 1e-6)
            self.assertIn(status, (lance.ENDS, lance.FALLS))
        self.assertEqual(lance.path((-25.0, 0.0), start_at(10.0, hi)[2:], rs, 60.0)[1], lance.ENDS)


class TheCompanion(unittest.TestCase):
    def test_a_tiny_or_far_companion_changes_nothing(self):
        for st in (start_at(10.0, 8.0), start_at(10.0, 1.08 * edge_rule(10.0)), start_at(10.0, 1.2)):
            one, status, steps, _ = lance.trace_one(*st, 24.0, 60.0)
            for cx, cz, cm in ((18.0, 0.0, 1e-12), (1e6, 0.0, 0.4)):
                two, s2, n2, _, _ = lance.trace_two(*st, 24.0, cx, cz, cm, 60.0)
                self.assertEqual((s2, n2), (status, steps))
                np.testing.assert_allclose(np.array(two), np.array(one), atol=1e-6)

    def test_it_is_the_lens_step_for_rays_in_the_plane(self):
        rng = np.random.default_rng(4)
        cm, orbit = companion.MASS, companion.ORBIT
        ends = set()
        for trial in range(120):
            ang = rng.uniform(0.0, 2.0 * math.pi)
            cx, cz = orbit * math.cos(ang), orbit * math.sin(ang)
            r0, a0 = rng.uniform(4.0, 24.0), rng.uniform(0.0, 2.0 * math.pi)
            px, pz = r0 * math.cos(a0), r0 * math.sin(a0)
            if math.hypot(px - cx, pz - cz) < 3.0 * cm:
                continue
            if trial % 2:                                               # half the aims near one of the holes' edges
                tx, tz, size = (cx, cz, cm) if trial % 4 == 1 else (0.0, 0.0, 1.0)
                side = rng.uniform(-1.6, 1.6) * B_CRIT * size
                dx, dz = tx - px, tz - pz
                dist = math.hypot(dx, dz)
                vx, vz = dx / dist - side * dz / dist ** 2, dz / dist + side * dx / dist ** 2
            else:
                a1 = rng.uniform(0.0, 2.0 * math.pi)
                vx, vz = math.cos(a1), math.sin(a1)
            want = lens.follow_companion((px, 0.0, pz), (vx, 0.0, vz), (cx, 0.0, cz, cm))
            _, status, _, vel, by = lance.trace_two(px, pz, vx, vz, lens.BOUND_RADIUS, cx, cz, cm,
                                                    max_steps=lens.MAX_STEPS, clip=False)
            self.assertEqual((status, by), (want.status, want.by), trial)
            self.assertLess(math.hypot(want.vel[0] - vel[0], want.vel[2] - vel[1]), 1e-9, trial)
            ends.add((status, by))
        self.assertLessEqual({("captured", "main"), ("captured", "companion"), ("escaped", None)}, ends)

    def test_it_bends_toward_the_companion_and_can_fall_into_it(self):
        rs = 2.5
        comp = (30.0, 20.0, 1.0)
        nose = np.array([-25.0, 20.0])
        straight = math.atan2(comp[1] - nose[1], comp[0] - nose[0])
        # The main hole bends the light on its way there, so the aims the companion takes aren't
        # round the straight line to it: sweep the aim to find them.
        angles = straight + np.radians(np.arange(-20.0, 20.0, 0.05))
        falls = []
        for a in angles:
            points, status = lance.path(nose, (math.cos(a), math.sin(a)), rs, 60.0, comp)
            falls.append(status == lance.FALLS and float(np.hypot(*(points[-1] - comp[:2]))) < comp[2])
        falls = np.array(falls)
        band = angles[falls]
        self.assertGreater(len(band), 10)                               # half a degree of aim at least
        self.assertLess(len(band), 200)
        self.assertTrue(falls[np.argmax(falls):len(falls) - np.argmax(falls[::-1])].all())    # one unbroken run
        self.assertGreater(float(band.mean() - straight), math.radians(2.0))    # led away from the main hole's side
        for a in band[:: len(band) // 4]:                               # with the main hole alone, each goes on
            self.assertEqual(lance.path(nose, (math.cos(a), math.sin(a)), rs, 60.0)[1], lance.ENDS)
        for a, toward in ((band[0] - math.radians(4.0), 1.0), (band[-1] + math.radians(4.0), -1.0)):
            aim = (math.cos(a), math.sin(a))                            # 4 degrees to either side of those aims:
            points, status = lance.path(nose, aim, rs, 60.0, comp)      # it leaves turned toward the companion
            alone, _ = lance.path(nose, aim, rs, 60.0)
            self.assertEqual(status, lance.ENDS)
            last, last_alone = points[-1] - points[-2], alone[-1] - alone[-2]
            turned = math.atan2(last_alone[0] * last[1] - last_alone[1] * last[0], float(last @ last_alone))
            self.assertGreater(turned * toward, math.radians(3.0), a)

    def test_the_world_traces_round_the_companion_while_it_is_in(self):
        w = World(seed=1, tuning=Tuning(start_sector=4, invincible=True, weapon=LANCE))
        while w.second is None:
            w.step(Actions())
        for _ in range(round(companion.FADE_IN / DT)):
            w.step(Actions())
        second = w.second
        self.assertEqual(second.rs, companion.MASS * w.rs)              # eased in whole
        at = np.array([second.x, second.z])
        c, s = math.cos(0.35), math.sin(0.35)                           # the ship 0.35 rad round its circle from it:
        w.ship.pos[0] = (at[0] * c - at[1] * s, at[0] * s + at[1] * c)  # near enough that a straight aim falls in
        w.ship.vel[0] = 0.0
        nose_aim = at - w.ship.pos[0]
        self.assertLess(float(np.hypot(*nose_aim)), 20.0)
        points, status = lance.trace(w, nose_aim)
        self.assertEqual(status, lance.FALLS)
        self.assertLess(float(np.hypot(*(points[-1] - (second.x, second.z)))), second.rs)
        w.step(Actions(weapon=True, aim=(float(nose_aim[0]), float(nose_aim[1]))))
        self.assertEqual(w.lance_status, lance.FALLS)
        self.assertLess(float(np.hypot(*(w.lance_points[-1] - (w.second.x, w.second.z)))), w.second.rs)


def slow_crossed(points, centres, radii):
    """lance.crossed with no bounding test: every circle against every segment."""
    out = []
    for c, rad in zip(centres, radii):
        best = math.inf
        for a, b in zip(points[:-1], points[1:]):
            d = b - a
            t = min(max(float((c - a) @ d) / max(float(d @ d), 1e-300), 0.0), 1.0)
            best = min(best, float(np.hypot(*(c - a - t * d))))
        out.append(best < rad)
    return out


class TheHits(unittest.TestCase):
    def test_crossed_is_every_circle_against_every_piece(self):
        rng = np.random.default_rng(3)
        struck = 0
        for aim in ((1.0, 0.02), (1.0, 0.28), (0.3, 1.0), (-1.0, 0.1)):      # into the hole, round it, wide, away
            points, _ = lance.path((-25.0, 0.0), aim, 2.5, 60.0)
            centres = rng.uniform(-60.0, 60.0, (200, 2))
            radii = rng.uniform(0.5, 4.0, 200)
            got = lance.crossed(points, centres, radii)
            self.assertEqual(got.tolist(), slow_crossed(points, centres, radii))
            self.assertLess(int(got.sum()), 100)
            struck += int(got.sum())
        self.assertGreater(struck, 10)

    def test_it_strikes_what_is_behind_the_hole(self):
        w = armed()
        rs = w.rs
        w.ship.pos[0] = (-10.0 * rs, 0.0)
        s = 1.1 * edge_rule(10.0 - lance.NOSE / rs) / (10.0 - lance.NOSE / rs)
        aim = (math.sqrt(1.0 - s * s), s)
        points, status = lance.trace(w, aim)
        self.assertEqual(status, lance.ENDS)
        far = points[-1] * 0.8                                          # 12 u in from where the path leaves
        k = int(np.argmin(np.hypot(*(points - far).T)))
        behind = points[k].copy()
        nose = points[0]
        unit = np.array(aim)
        off_line = abs(float((behind - nose) @ np.array([-unit[1], unit[0]])))
        self.assertGreater(off_line, 8.0)                               # nowhere near the straight line of the aim
        drone = put(w, DRONE, *behind)
        for n in range(round(lance.TIME / DT) + 2):
            w.ship.pos[0] = (-10.0 * rs, 0.0)                           # the ship held too, so the path stays
            w.ship.vel[0] = 0.0
            if w.enemies.alive[drone]:
                w.enemies.pos[drone] = behind
                w.enemies.vel[drone] = 0.0
            w.step(Actions(weapon=n == 0, aim=aim))
        self.assertFalse(w.enemies.alive[drone])
        self.assertEqual(w.kills, 1)

    def test_a_drone_dies_and_a_brute_loses_about_half(self):
        w = armed()
        at = w.ship.pos[0].copy()
        drone, brute = put(w, DRONE, at[0] + 12.0, at[1]), put(w, BRUTE, at[0] + 24.0, at[1])
        aside = put(w, DRONE, at[0], at[1] - 12.0)
        whole = float(w.enemies.hp[brute])
        seen = burn_through(w, {drone: w.enemies.pos[drone].copy(), brute: w.enemies.pos[brute].copy(),
                                aside: w.enemies.pos[aside].copy()})
        self.assertFalse(w.enemies.alive[drone])                        # it pierces: both on the line are burned
        self.assertTrue(w.enemies.alive[brute])
        self.assertTrue(w.enemies.alive[aside])
        self.assertAlmostEqual(float(w.enemies.hp[brute]), whole - lance.DAMAGE * lance.TIME, delta=0.5)
        self.assertAlmostEqual(lance.DAMAGE * lance.TIME / whole, 0.5, delta=0.1)
        self.assertEqual([e for e in seen if e[0] == "kill"], [("kill", DRONE)])
        self.assertNotIn("hit", [e[0] for e in seen])                   # no hit event each step
        self.assertEqual(w.kills, 1)


class TheBosses(unittest.TestCase):
    def test_the_shade_takes_its_share_only_while_bared(self):
        w = armed()
        at = w.ship.pos[0] + (15.0, 0.0)
        k = put(w, SHADE, *at)
        whole = float(w.enemies.hp[k])
        state, aux = int(w.enemies.state[k]), w.enemies.aux[k].copy()
        one = np.array([lance.step_damage(w.boons)])
        self.assertEqual(bosses.lanced(w.enemies, np.array([k]), one, []).tolist(), [0.0])
        self.assertEqual((int(w.enemies.state[k]), w.enemies.aux[k].tolist()), (state, aux.tolist()))   # shield untouched
        seen = burn_through(w, {k: at})
        self.assertEqual(float(w.enemies.hp[k]), whole)
        self.assertNotIn("shield", [e[0] for e in seen])
        bosses.burn(w.enemies, np.array([k]), [])
        vel = w.enemies.vel[k].copy()
        self.assertEqual(bosses.lanced(w.enemies, np.array([k]), one, []).tolist(), [bosses.LANCE_SHADE * one[0]])
        np.testing.assert_array_equal(w.enemies.vel[k], vel)            # and it isn't moved
        w.give_weapon(LANCE)
        burn_through(w, {k: at})
        self.assertAlmostEqual(whole - float(w.enemies.hp[k]), bosses.LANCE_SHADE * lance.DAMAGE * lance.TIME, delta=0.25)
        self.assertLess(bosses.LANCE_SHADE * lance.DAMAGE * lance.TIME, 0.1 * whole)     # a lance alone: under a tenth

    def test_the_giants_core_takes_what_its_plates_let_through(self):
        w = armed()
        at = w.ship.pos[0] + (15.0, 0.0)
        k = put(w, GIANT, *at)
        idx, one = np.array([k]), np.array([1.0])
        self.assertEqual(float(bosses.giant_share(w.enemies, idx)[0]), bosses.GIANT_SHARE)
        told = []
        timer = float(w.enemies.timer[k])
        self.assertAlmostEqual(float(bosses.lanced(w.enemies, idx, one, told)[0]), bosses.GIANT_SHARE)
        self.assertEqual((told, float(w.enemies.timer[k])), ([], timer))                 # its orbit isn't knocked
        whole = float(w.enemies.hp[k])
        burn_through(w, {k: at})
        self.assertAlmostEqual(whole - float(w.enemies.hp[k]), bosses.GIANT_SHARE * lance.DAMAGE * lance.TIME, delta=0.05)
        w.enemies.aux[k, 0] = 0.5 * bosses.GIANT_ARMOUR                 # half its plates gone
        self.assertAlmostEqual(float(bosses.lanced(w.enemies, idx, one, [])[0]),
                               float(bosses.giant_share(w.enemies, idx)[0]))
        self.assertLess(float(bosses.lanced(w.enemies, idx, one, [])[0]), 0.2)
        w.enemies.aux[k, 0] = 0.0                                       # bare: the whole of it
        self.assertEqual(float(bosses.lanced(w.enemies, idx, one, [])[0]), 1.0)

    def test_the_orbiter_is_knocked_a_little_and_only_while_it_holds(self):
        w = armed()
        k = put(w, ORBITER, 30.0, 0.0)
        idx = np.array([k])
        orbit = float(w.enemies.aux[k, 0])
        told = []
        self.assertEqual(bosses.lanced(w.enemies, idx, np.array([0.5]), told).tolist(), [0.5])     # it flashes
        self.assertEqual(told, [])
        self.assertAlmostEqual(orbit - float(w.enemies.aux[k, 0]), bosses.KNOCK * bosses.LANCE_KNOCK * 0.5)
        self.assertEqual(float(w.enemies.aux[k, 1]), bosses.REGAIN_DELAY)
        self.assertTrue(math.isinf(float(w.enemies.hp[k])))
        whole = bosses.KNOCK * bosses.LANCE_KNOCK * lance.DAMAGE * lance.TIME       # a whole lance held on it:
        self.assertLessEqual(whole, 3.0 * bosses.KNOCK)                             # no more than three hits' knock
        self.assertGreater(whole, 0.0)
        orbit = float(w.enemies.aux[k, 0])
        w.enemies.state[k] = bosses.ORBITER_FALL                        # its engines out: nothing more
        bosses.lanced(w.enemies, idx, np.array([0.5]), told)
        self.assertEqual((float(w.enemies.aux[k, 0]), told), (orbit, []))

    def test_a_whole_lance_on_the_orbiter_in_the_world(self):
        w = armed()
        at = w.ship.pos[0] + (15.0, 0.0)
        k = put(w, ORBITER, *at)
        w.enemies.aux[k, 0] = bosses.R0
        seen = burn_through(w, {k: at})
        dropped = bosses.R0 - float(w.enemies.aux[k, 0])
        self.assertAlmostEqual(dropped, bosses.KNOCK * bosses.LANCE_KNOCK * lance.DAMAGE * lance.TIME, delta=0.02)
        self.assertNotIn("boss", [e[0] for e in seen])
        self.assertTrue(w.enemies.alive[k])


class ThePilot(unittest.TestCase):
    def act(self, aim=(1.0, 0.0)) -> Actions:
        return Actions(aim=aim)

    def test_it_traces_nothing_when_nothing_is_worth_a_charge(self):
        w = armed()
        at = w.ship.pos[0].copy()
        with mock.patch.object(lance, "trace", wraps=lance.trace) as traced:
            self.assertFalse(lance.wanted(w, self.act()))               # nobody
            put(w, DRONE, at[0] + 12.0, at[1])
            self.assertFalse(lance.wanted(w, self.act()))               # one enemy: under CROSS
            put(w, ORBITER, at[0] + 20.0, at[1])
            put(w, SHADE, at[0] + 30.0, at[1])
            put(w, GIANT, at[0], at[1] - 20.0)
            self.assertFalse(lance.wanted(w, self.act()))               # no boss it can hurt, either
            self.assertEqual(traced.call_count, 0)
            put(w, DRONE, at[0] + 16.0, at[1])
            self.assertTrue(lance.wanted(w, self.act()))
            self.assertEqual(traced.call_count, 1)
            w.step(Actions(weapon=True, aim=(1.0, 0.0)))
            self.assertFalse(lance.wanted(w, self.act()))               # one is live
            self.assertEqual(traced.call_count, 2)                      # (the world's own trace)

    def test_bosses_do_not_count_as_a_crowd(self):
        w = armed()
        at = w.ship.pos[0].copy()
        put(w, DRONE, at[0] + 12.0, at[1])
        put(w, ORBITER, at[0] + 20.0, at[1])
        put(w, SHADE, at[0] + 30.0, at[1])
        self.assertFalse(lance.wanted(w, self.act()))
        put(w, DRONE, at[0], at[1] - 12.0)                              # a second, off the line
        self.assertFalse(lance.wanted(w, self.act()))

    def test_it_presses_for_a_giant_only_once_its_core_is_open(self):
        w = armed()
        at = w.ship.pos[0].copy()
        k = put(w, GIANT, at[0] + 20.0, at[1])
        self.assertFalse(lance.wanted(w, self.act()))                   # all its armour on
        for plates, want in ((5, False), (3, False), (2, True), (0, True)):
            w.enemies.aux[k, 0] = plates
            share = float(bosses.giant_share(w.enemies, np.array([k]))[0])
            self.assertEqual(share >= lance.GIANT_OPEN, want, plates)
            self.assertEqual(lance.wanted(w, self.act()), want, plates)
            self.assertFalse(lance.wanted(w, self.act((0.0, 1.0))))     # and only on its path
        self.assertTrue(autopilot(w).weapon)                            # the pilot aims at it: it presses

    def test_it_presses_when_the_bent_path_crosses_two(self):
        w = armed()
        rs = w.rs
        w.ship.pos[0] = (-10.0 * rs, 0.0)
        r0 = 10.0 - lance.NOSE / rs
        s = 1.1 * edge_rule(r0) / r0
        aim = (math.sqrt(1.0 - s * s), s)
        points, _ = lance.trace(w, aim)
        k = int(np.argmin(np.hypot(*(points - points[-1] * 0.8).T)))
        put(w, DRONE, *points[3])                                       # one near the ship, one round the hole
        self.assertFalse(lance.wanted(w, self.act(aim)))
        put(w, DRONE, *points[k])
        self.assertTrue(lance.wanted(w, self.act(aim)))
        self.assertFalse(lance.wanted(w, self.act((aim[0], -aim[1]))))  # the same aim on the hole's other side


class RunsRepeat(unittest.TestCase):
    def run_once(self, sector: int, seconds: float):
        w = World(seed=5, tuning=Tuning(start_sector=sector, weapon=LANCE, invincible=True))
        fired = 0
        marks = []
        for n in range(int(seconds / DT)):
            w.step(autopilot(w, arm=LANCE))
            fired += sum(1 for e in w.events if e.kind == "weapon")
            if n % 600 == 0:
                marks.append(w.digest())
        return marks, w.digest(), fired, w.score

    def test_runs_with_the_lance_repeat(self):
        for sector, seconds in ((2, 40.0), (4, 40.0)):                  # one hole, and two
            a, b = self.run_once(sector, seconds), self.run_once(sector, seconds)
            self.assertEqual(a, b)
            self.assertGreater(a[2], 0, sector)                         # and it was used


if __name__ == "__main__":
    unittest.main()
