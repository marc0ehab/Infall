"""Checks the companion's lens (phase 3, step 6d): lens.py's maths for a ray that feels both holes,
which the shader repeats (tools/check_companion.py compares the two on the GPU, and checks that
with the companion away the pass is the one-hole shader's, pixel for pixel), picking through it,
and the effects that feel it (render/fx.py, render/moments.py).

Lengths in the lens tests are r_s of the main hole, as in lens.py. A hole's shadow edge, for rays
from far off, is at the impact parameter 3 sqrt(3) / 2 of its r_s.

Run from the project folder:
    .venv\\Scripts\\python.exe -m unittest tests.test_companion_lens -v
"""
import math
import pathlib
import sys
import unittest

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from infall.render import lens, moments, scene  # noqa: E402
from infall.render.camera import CameraRig, pick  # noqa: E402
from infall.render.fx import DUST_REBORN, EMBER_SWALLOW_R, Fx  # noqa: E402
from infall.sim import companion  # noqa: E402
from infall.sim.actions import Actions  # noqa: E402
from infall.sim.kinds import BRUTE, DRONE  # noqa: E402
from infall.sim.tuning import DT, Tuning  # noqa: E402
from infall.sim.world import Event, World  # noqa: E402

CRITICAL = 1.5 * math.sqrt(3.0)
M = companion.MASS
FRAME = 1.0 / 60.0


def shadow_edge(captured, lo: float, hi: float) -> float:
    """The impact parameter where rays stop being captured, by bisection between lo and hi."""
    assert captured(lo) and not captured(hi), (lo, hi)
    for _ in range(40):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if captured(mid) else (lo, mid)
    return 0.5 * (lo + hi)


def along_x(start_x: float, z: float, comp) -> lens.CompanionRay:
    """A ray along +x in the plane, which it never crosses, from (start_x, 0, z)."""
    return lens.follow_companion((start_x, 0.0, z), (1.0, 0.0, 0.0), comp)


def along_z(x: float, comp) -> lens.CompanionRay:
    """A ray along +z in the plane from (x, 0, -150)."""
    return lens.follow_companion((x, 0.0, -150.0), (0.0, 0.0, 1.0), comp)


_SECTOR_4 = None


def sector_4() -> World:
    """A run started at sector 4, stepped until the companion is in at full strength. Built once;
    the tests that change it take a copy of what they need."""
    global _SECTOR_4
    if _SECTOR_4 is None:
        w = World(seed=1, tuning=Tuning(invincible=True, start_sector=4))
        for _ in range(int(40.0 / DT)):
            w.step(Actions())
            if w.companion.strength >= 1.0:
                break
        assert w.companion.strength >= 1.0, "the companion never came in"
        _SECTOR_4 = w
    return _SECTOR_4


class Maths(unittest.TestCase):
    def test_its_step_far_out_keeps_the_main_holes_error(self):
        self.assertEqual(lens.companion_step_frac(1.0), lens.MAX_STEP_FRAC)
        self.assertAlmostEqual(lens.companion_step_frac(0.25), 2.0 * lens.MAX_STEP_FRAC)

    def test_the_rings_impact_parameter_is_the_critical_one_at_the_photon_sphere(self):
        for size in (1.0, M):
            self.assertAlmostEqual(lens.peri_impact(1.5 * size, size), CRITICAL * size, places=9)
            self.assertGreater(lens.peri_impact(1.6 * size, size), CRITICAL * size)
            self.assertGreater(lens.peri_impact(1.4 * size, size), CRITICAL * size)

    def test_far_and_faint_it_leaves_the_rays_as_they_were(self):
        faint = (0.0, 0.0, 150.0, 1e-4)
        camera = (3.0, 12.0, 26.0)
        n = 0
        for ax in np.linspace(-0.6, 0.6, 7):
            for ay in np.linspace(-0.25, 0.25, 5):
                d = (ax - camera[0] / 30.0, -0.45 + ay, -1.0)
                plain = lens.first_plane_hit(camera, d)
                both = lens.first_plane_hit_companion(camera, d, faint)
                self.assertEqual(plain[0], both[0])
                if plain[0] == "hit":
                    n += 1
                    self.assertLess(math.hypot(plain[1] - both[1], plain[2] - both[2]), 1e-3)
        self.assertGreater(n, 20)

    def test_at_the_holes_centre_the_two_are_one_hole_of_their_summed_size(self):
        centre = (0.0, 0.0, 0.0, M)
        edge = shadow_edge(lambda b: along_x(-190.0, b, centre).status == "captured", 1.0, 8.0)
        self.assertAlmostEqual(edge / (CRITICAL * (1.0 + M)), 1.0, delta=0.005)

    def test_far_out_its_own_shadow_is_its_size(self):
        away = (0.0, 0.0, 150.0, M)
        far = shadow_edge(lambda b: along_x(-120.0, 150.0 + b, away).status == "captured", 0.5 * M, 4 * M)
        near = shadow_edge(lambda b: along_x(-120.0, 150.0 - b, away).status == "captured", 0.5 * M, 4 * M)
        self.assertGreater(far, near, "the main hole bends the rays toward itself on their way")
        self.assertAlmostEqual(0.5 * (far + near) / (CRITICAL * M), 1.0, delta=0.005)
        self.assertEqual(along_x(-120.0, 150.0, away).by, "companion")

    def test_each_ring_sits_on_its_shadows_edge(self):
        """With the companion on its circle, rays along the plane past each hole, either side of
        the outer edge of the band of rays that hole swallows: the ring's impact parameter, as the
        shader works it out, is the critical one there. Run 5 of the spike drew it 3% off."""
        on_circle = (companion.ORBIT, 0.0, 0.0, M)
        for by, size, lo, hi in (("main", 1.0, 0.0, 5.0), ("companion", M, companion.ORBIT, companion.ORBIT + 5.0)):
            swallowed = lambda x, by=by: along_z(x, on_circle).by == by         # noqa: E731
            xs = np.linspace(lo, hi, 101)
            caught = [swallowed(x) for x in xs]
            k = next(i for i in range(len(xs) - 1) if caught[i] and not caught[i + 1])
            inside, outside = float(xs[k]), float(xs[k + 1])
            for _ in range(40):
                mid = 0.5 * (inside + outside)
                inside, outside = (mid, outside) if swallowed(mid) else (inside, mid)
            fell = along_z(inside, on_circle)
            ring = fell.ring if by == "main" else fell.ring_c
            self.assertAlmostEqual(ring / (CRITICAL * size), 1.0, delta=0.005, msg=f"{by}: the last ray falling in")
            gap = 1e-9                  # right at the edge rays circle until the step budget runs out
            while gap < 0.5:
                got = along_z(outside + gap, on_circle)
                if got.status == "escaped":
                    break
                gap *= 2.0
            ring = got.ring if by == "main" else got.ring_c
            self.assertAlmostEqual(ring / (CRITICAL * size), 1.0, delta=0.005, msg=f"{by}: the nearest getting away")

    def test_a_ray_that_falls_in_keeps_its_impact_parameter_for_its_ring(self):
        faint = (0.0, 0.0, 150.0, 1e-4)
        for b in (1.0, 2.0, 2.5):
            ray = along_x(-190.0, b, faint)
            self.assertEqual(ray.by, "main")
            self.assertAlmostEqual(ray.ring / b, 1.0, delta=0.005)
        ray = along_x(-190.0, 4.0, faint)
        self.assertEqual(ray.status, "escaped")
        self.assertAlmostEqual(ray.ring / 4.0, 1.0, delta=0.005)


class Picking(unittest.TestCase):
    def test_the_mouse_aims_along_the_ray_bent_round_it(self):
        w = sector_4()
        shown = scene.companion_at(w, 1.0)
        cx, cz, size = shown
        rs = w.rs
        out = np.array([cx, cz]) / math.hypot(cx, cz)
        rig = CameraRig()
        rig.update(out * 0.62 * math.hypot(cx, cz), np.array([-out[1], out[0]]) * 14.0, rs, 1.0)
        view = rig.view()
        aspect = 16.0 / 9.0
        px, py = view.project(cx, cz, aspect)
        bent = 0
        for dx in np.linspace(-0.12, 0.12, 9):
            for dy in np.linspace(-0.12, 0.12, 9):
                nx, ny = px + dx, py + dy
                got = pick(view, nx, ny, aspect, rs, shown)
                status, x, z = lens.first_plane_hit_companion(view.pos / rs, view.ray(nx, ny, aspect),
                                                              (cx / rs, 0.0, cz / rs, size / rs))
                if status == "hit":
                    self.assertEqual(got[0], "lens")
                    self.assertAlmostEqual(got[1], x * rs, places=6)
                    self.assertAlmostEqual(got[2], z * rs, places=6)
                    plain = pick(view, nx, ny, aspect, rs)
                    if plain is not None and plain[0] == "lens" and \
                            math.hypot(got[1] - plain[1], got[2] - plain[2]) > 1.0:
                        bent += 1
                else:
                    self.assertNotEqual(got[0] if got else None, "lens")
        self.assertGreater(bent, 10, "near it, where the mouse lands moves by more than 1 u")


class Effects(unittest.TestCase):
    def setUp(self):
        self.w = sector_4()
        self.second = self.w.second
        self.c = np.array([self.second.x, self.second.z])

    def test_debris_near_it_is_pulled_to_it_and_falls_in(self):
        fx = Fx(3)
        fx.feed([Event("kill", float(self.c[0]) * 1.1, float(self.c[1]) * 1.1, float(DRONE), 50)], self.w)
        alive = np.flatnonzero(fx.ember_alive)
        fx.ember_pos[alive] = self.c * 1.1                     # all 4.5 u out from it, at rest
        fx.ember_vel[alive] = 0.0
        fx.update(self.w, FRAME, 1.0)
        toward = self.c - fx.ember_pos[alive]
        self.assertTrue(bool((np.einsum("ij,ij->i", fx.ember_vel[alive], toward) > 0.0).all()))
        fx.ember_pos[alive] = self.c + 0.5 * self.second.swallow    # inside its swallow radius
        fx.ember_vel[alive] = 0.0
        fx.update(self.w, 1e-5, 1.0)          # a sliver of a frame, so they don't overshoot it first
        self.assertFalse(bool(fx.ember_alive[alive].any()))

    def test_a_swallow_by_it_throws_its_debris_round_it_not_round_the_main_hole(self):
        fx = Fx(4)
        fx.feed([Event("swallow", float(self.c[0]) + 0.5, float(self.c[1]), float(BRUTE), 50)], self.w)
        pos = fx.ember_pos[np.flatnonzero(fx.ember_alive)]
        self.assertGreater(len(pos), 0)
        d = np.hypot(pos[:, 0] - self.c[0], pos[:, 1] - self.c[1]) / self.second.swallow
        self.assertTrue(bool(((d >= EMBER_SWALLOW_R[0] - 1e-9) & (d <= EMBER_SWALLOW_R[1] + 1e-9)).all()))
        fx = Fx(4)
        fx.feed([Event("swallow", 3.0, 0.5, float(BRUTE), 50)], self.w)   # the main hole's, as before
        pos = fx.ember_pos[np.flatnonzero(fx.ember_alive)]
        d = np.hypot(pos[:, 0], pos[:, 1]) / self.w.swallow_radius
        self.assertTrue(bool(((d >= EMBER_SWALLOW_R[0] - 1e-9) & (d <= EMBER_SWALLOW_R[1] + 1e-9)).all()))

    def test_the_dust_keeps_its_circles_and_what_meets_it_is_put_back(self):
        fx = Fx(5)
        k = 7                                            # one speck, set down on it
        fx.dust_r[k] = math.hypot(*self.c)
        fx.dust_theta[k] = math.atan2(self.c[1], self.c[0]) % (2.0 * math.pi)
        r0, rdot = fx.dust_r.copy(), fx.dust_rdot.copy()
        fx.update(self.w, FRAME, 1.0)
        put_back = np.flatnonzero(np.abs(fx.dust_r - (r0 + rdot * FRAME)) > 1e-9)
        self.assertEqual(put_back.tolist(), [k], "the rest keep their circles, as with it away")
        self.assertTrue(DUST_REBORN[0] <= fx.dust_r[k] <= DUST_REBORN[1])
        place = fx.dust_r[k] * np.array([math.cos(fx.dust_theta[k]), math.sin(fx.dust_theta[k])])
        self.assertGreater(float(np.hypot(*(place - self.c))), self.second.swallow)

    def test_what_falls_into_it_lights_no_flare_on_the_main_disk(self):
        m = moments.Moments()
        m.feed([Event("swallow", float(self.c[0]), float(self.c[1]), float(DRONE), 100),
                Event("player_swallowed", float(self.c[0]) + 0.5, float(self.c[1]))], 1.0, self.w)
        self.assertEqual(m.flares, [])
        m.feed([Event("swallow", 2.0, 3.0, float(DRONE), 100)], 1.0, self.w)
        self.assertEqual(len(m.flares), 1)


if __name__ == "__main__":
    unittest.main()
