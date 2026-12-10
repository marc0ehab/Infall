"""Checks the game's gravity (Paczyński–Wiita) against results worked out by hand.

Every check runs with the hole at r_s = 1 and again at r_s = 2, because a mistake in how
things scale with the hole would pass unnoticed at r_s = 1.

Run from the project folder:
    .venv\\Scripts\\python.exe -m unittest discover -s tests -v
"""
import math
import pathlib
import sys
import unittest

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from infall.sim import gravity as g  # noqa: E402
from infall.sim.tuning import DT, Tuning  # noqa: E402

T = Tuning()
SIZES = (1.0, 2.0)


def fly(rs, pos, vel, seconds, push=None, until=None):
    """Move one body under the hole's gravity; returns (fate, positions, velocities, steps)."""
    gm = g.gm_of(rs, T.light_speed)
    p = np.array([pos], dtype=float)
    v = np.array([vel], dtype=float)
    path, speeds = [p[0].copy()], [v[0].copy()]
    zero = np.zeros((1, 2))
    for i in range(int(round(seconds / DT))):
        a = zero if push is None else np.array([push(i * DT, p[0], v[0])])
        p, v, swallowed = g.move(p, v, a, DT, rs, gm, T.near_factor * rs, T.substeps, T.swallow_factor * rs)
        path.append(p[0].copy())
        speeds.append(v[0].copy())
        if swallowed[0]:
            return "swallowed", np.array(path), np.array(speeds), i + 1
        if until is not None and until(p[0], v[0]):
            return "stopped", np.array(path), np.array(speeds), i + 1
    return "running", np.array(path), np.array(speeds), int(round(seconds / DT))


class CircularOrbits(unittest.TestCase):
    def test_circular_speed_keeps_a_circle_and_its_energy(self):
        # v = sqrt(GM r) / (r - r_s) holds a circle; Verlet keeps the energy steady.
        for rs in SIZES:
            gm = g.gm_of(rs, T.light_speed)
            for r_rs in (4.0, 6.0, 10.0, 30.0):
                r = r_rs * rs
                vc = float(g.circular_speed(r, rs, gm))
                orbits = 5
                fate, path, vel, _ = fly(rs, (r, 0.0), (0.0, vc), orbits * 2 * math.pi * r / vc)
                radii = g.radius(path)
                e = g.specific_energy(path, vel, rs, gm)
                spread = (radii.max() - radii.min()) / r
                drift = float(np.abs(e - e[0]).max() / abs(e[0]))
                print(f"\n  r_s {rs:g}, r = {r_rs:4.1f} r_s: radius varies {spread:.2e}, energy {drift:.2e}")
                self.assertEqual(fate, "running")
                self.assertLess(spread, 5e-3)
                self.assertLess(drift, 1e-3)

    def test_innermost_stable_orbit_is_3_rs(self):
        # Nudge circular orbits by 0.01%: below 3 r_s they plunge within a few turns,
        # above it they barely wobble.
        for rs in SIZES:
            gm = g.gm_of(rs, T.light_speed)
            for r_rs, should_plunge in ((2.7, True), (2.85, True), (3.15, False), (3.5, False)):
                r = r_rs * rs
                vc = float(g.circular_speed(r, rs, gm))
                period = 2 * math.pi * r / vc
                fate, path, _, steps = fly(rs, (r, 0.0), (0.0, vc * (1.0 - 1e-4)), 15 * period)
                orbits = steps * DT / period
                print(f"\n  r_s {rs:g}, r = {r_rs} r_s: {fate} after {orbits:.1f} orbits, "
                      f"closest {g.radius(path).min() / rs:.3f} r_s")
                self.assertEqual(fate == "swallowed", should_plunge)
                if not should_plunge:
                    self.assertGreater(g.radius(path).min(), 0.98 * r)


class Capture(unittest.TestCase):
    def test_falling_bodies_are_swallowed_below_L2_8_GM_rs(self):
        # A body falling from far away with zero energy is swallowed if L^2 < 8 GM r_s.
        for rs in SIZES:
            gm = g.gm_of(rs, T.light_speed)
            L_crit = math.sqrt(8.0 * gm * rs)
            r0 = 120.0 * rs
            for f, expect in ((0.99, "swallowed"), (1.01, "stopped")):
                v = float(g.escape_speed(r0, rs, gm))       # zero energy
                vt = f * L_crit / r0
                start = ((r0, 0.0), (-math.sqrt(v * v - vt * vt), vt))
                state = {"in": False}

                def back_out(p, vel, state=state):
                    r = math.hypot(*p)
                    state["in"] = state["in"] or r < 10.0 * rs
                    return state["in"] and r > 20.0 * rs

                fate, path, _, _ = fly(rs, *start, 200.0, until=back_out)
                print(f"\n  r_s {rs:g}, L = {f} x sqrt(8 GM r_s): {fate}, closest {g.radius(path).min() / rs:.3f} r_s")
                self.assertEqual(fate, expect)


class Slingshots(unittest.TestCase):
    def test_a_passive_flyby_leaves_as_fast_as_it_came(self):
        # Around a hole that doesn't move, a flyby can't gain speed: same radius, same speed.
        for rs in SIZES:
            gm = g.gm_of(rs, T.light_speed)
            r0 = 50.0 * rs
            v0 = 1.3 * float(g.escape_speed(r0, rs, gm))
            b = 15.0 * rs                                    # gravity bends it in to about 6 r_s
            start = ((r0, 0.0), (-math.sqrt(v0 * v0 - (b * v0 / r0) ** 2), b * v0 / r0))
            state = {"in": False}

            def back(p, vel, state=state):
                r = math.hypot(*p)
                state["in"] = state["in"] or r < 0.5 * r0
                return state["in"] and r >= r0

            fate, path, vel, _ = fly(rs, *start, 60.0, until=back)
            self.assertEqual(fate, "stopped")
            v_out = math.hypot(*vel[-1])
            # compare at the same radius: correct the last step's overshoot with the energy
            r_end = math.hypot(*path[-1])
            v_out_at_r0 = math.sqrt(v_out ** 2 + 2.0 * (float(g.potential(r_end, rs, gm)) - float(g.potential(r0, rs, gm))))
            turned = math.degrees(math.acos(np.dot(vel[-1], start[1]) / (v_out * v0)))
            change = v_out_at_r0 / v0 - 1.0
            print(f"\n  r_s {rs:g}: closest {g.radius(path).min() / rs:.2f} r_s, turned {turned:.0f} deg, "
                  f"speed out/in - 1 = {change:.1e}")
            self.assertLess(abs(change), 1e-3)

    def test_a_burn_near_the_hole_gains_more_energy(self):
        # The Oberth effect, the payoff of diving in: the same short burn adds energy
        # v * dv, so it is worth more where the ship is fast.
        for rs in SIZES:
            gm = g.gm_of(rs, T.light_speed)
            gains = {}
            for name, r_rs in (("near", 6.0), ("far", 40.0)):
                r = r_rs * rs
                vc = float(g.circular_speed(r, rs, gm))
                pos, vel = np.array([[r, 0.0]]), np.array([[0.0, vc]])
                before = float(g.specific_energy(pos, vel, rs, gm)[0])
                fate, path, v, _ = fly(rs, (r, 0.0), (0.0, vc), 0.1,
                                       push=lambda t, p, v_: T.thrust * v_ / math.hypot(*v_))
                after = float(g.specific_energy(path[-1:], v[-1:], rs, gm)[0])
                gains[name] = after - before
            ratio = gains["near"] / gains["far"]
            print(f"\n  r_s {rs:g}: 0.1 s burn gains {gains['near']:.1f} at 6 r_s and {gains['far']:.1f} at 40 r_s "
                  f"(x{ratio:.1f})")
            self.assertGreater(ratio, 2.0)


class Robustness(unittest.TestCase):
    def test_nothing_turns_into_nan_even_falling_straight_in(self):
        rng = np.random.default_rng(5)
        for rs in SIZES:
            gm = g.gm_of(rs, T.light_speed)
            n = 400
            pos = rng.uniform(-60, 60, (n, 2))
            vel = rng.normal(0, 30, (n, 2))
            vel[:100] = -pos[:100] / g.radius(pos[:100])[:, None] * 60.0   # straight at the hole
            alive = np.ones(n, dtype=bool)
            for _ in range(int(10.0 / DT)):
                idx = np.flatnonzero(alive)
                p, v, sw = g.move(pos[idx], vel[idx], np.zeros((idx.size, 2)), DT, rs, gm,
                                  T.near_factor * rs, T.substeps, T.swallow_factor * rs)
                pos[idx], vel[idx] = p, v
                alive[idx[sw]] = False
                self.assertTrue(np.isfinite(pos).all() and np.isfinite(vel).all())
            inside = g.radius(pos[alive]) < T.swallow_factor * rs
            print(f"\n  r_s {rs:g}: {n - alive.sum()} of {n} swallowed in 10 s, none left inside the swallow radius")
            self.assertFalse(inside.any())
            self.assertTrue((~alive[:100]).all())


if __name__ == "__main__":
    unittest.main()
