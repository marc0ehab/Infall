"""Checks the pulsar's beam (phase 3, step 5's seams: sim/beam.py, its hooks in World, its
look in render/beam.py, the beam-aware pilot and its tip): when it runs, its cycle of warnings
and sweeps, how strong it is where, what it does to the ship and the enemies, and how it is drawn.

The numbers are proposals; these tests check the rules, so the beam's own work can tune them.

Run from the project folder:
    .venv\\Scripts\\python.exe -m unittest tests.test_beam -v
"""
import math
import pathlib
import sys
import unittest
from unittest import mock

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from infall import screens  # noqa: E402
from infall.render import beam as beam_look  # noqa: E402
from infall.render import font, lens, scene  # noqa: E402
from infall.sim import beam, waves  # noqa: E402
from infall.sim.actions import Actions  # noqa: E402
from infall.sim.autopilot import autopilot  # noqa: E402
from infall.sim.kinds import BEAM_SWEEPS, BEAM_WARNS, BRUTE, DART, DRONE  # noqa: E402
from infall.sim.tuning import DT, Tuning  # noqa: E402
from infall.sim.world import Event, World  # noqa: E402

ARENA = Tuning().arena_radius


def sweeping(angle: float = 0.0, offset: float = 0.0) -> beam.Beam:
    """A beam mid-sweep with its band held still at this offset."""
    b = beam.Beam(4)
    b.phase, b.timer, b.angle = beam.SWEEP, beam.SWEEP_TIME, angle
    b.offset = b.start = b.end = offset
    return b


def until(b: beam.Beam, rng: np.random.Generator, phase: int, limit: float = 30.0) -> tuple[float, list]:
    """Run the cycle until it reaches phase; returns the seconds it took and the events on the way."""
    t, events = 0.0, []
    while b.phase != phase:
        events += beam.update(b, DT, rng, ARENA)
        t += DT
        if t > limit:
            raise AssertionError(f"the beam never reached phase {phase}")
    return t, events


def pulsar_world(seed: int = 3) -> World:
    """A campaign run from sector 3, stepped until the pulsar's sector opens (at 2 s)."""
    w = World(seed=seed, tuning=Tuning(start_sector=3))
    for _ in range(int(3.0 / DT)):
        w.step(Actions())
        if w.beam.phase != beam.OFF:
            return w
    raise AssertionError("the pulsar's sector never opened")


def hold_sweep(w: World, offset: float, angle: float = 0.0) -> None:
    """The world's beam sweeps now, its band held still at this offset; no enemy or slug is left."""
    w.enemies.kill(w.enemies.live())
    w.bullets.kill(w.bullets.live())
    b = w.beam
    b.phase, b.timer, b.angle = beam.SWEEP, beam.SWEEP_TIME, angle
    b.offset = b.start = b.end = offset
    b.burned[:] = False


class Plan(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        """Sector 3 from its start until it is cleared, every enemy removed as it arrives and the
        ship kept out of harm, so the waves pass quickly and the beam runs undisturbed.
        The waves take the classic budget (no step back). With every enemy removed at once, a
        sector lasts only as long as its schedule, and the campaign's smaller sector 3 would end
        after one sweep. The beam doesn't depend on the budget."""
        w = World(seed=4, tuning=Tuning(start_sector=3))
        cls.opened = cls.cleared = None
        cls.beams = []
        with mock.patch.object(waves, "SECTOR_STEP_BACK", 0):
            for _ in range(int(400.0 / DT)):
                w.enemies.kill(w.enemies.live())
                w.invulnerable = 1.0
                w.step(Actions())
                for e in w.events:
                    if e.kind == "sector_start":
                        cls.opened = (w.time, w.beam.phase)
                    elif e.kind == "beam":
                        cls.beams.append((w.time, int(e.value)))
                if any(e.kind == "sector_clear" for e in w.events):
                    cls.cleared = (w.time, w.beam.phase)
                    break
        cls.world = w

    def test_it_starts_when_the_pulsars_sector_opens(self):
        self.assertIsNotNone(self.opened)
        self.assertEqual(self.opened[1], beam.WAIT)

    def test_each_sweep_is_warned_of_and_they_come_every_few_seconds(self):
        times, kinds = [t for t, _ in self.beams], [v for _, v in self.beams]
        self.assertGreaterEqual(len(kinds), 6)
        self.assertEqual(kinds, ([BEAM_WARNS, BEAM_SWEEPS] * len(kinds))[:len(kinds)])
        self.assertAlmostEqual(times[0] - self.opened[0], beam.FIRST_WAIT, delta=2 * DT)
        for warn, sweep in zip(times[0::2], times[1::2]):
            self.assertAlmostEqual(sweep - warn, beam.WARN_TIME, delta=2 * DT)
        for sweep, warn in zip(times[1::2], times[2::2]):
            gap = warn - sweep - beam.SWEEP_TIME
            self.assertTrue(beam.GAP[0] - 2 * DT <= gap <= beam.GAP[1] + 2 * DT, f"{gap:.3f} s between sweeps")

    def test_it_goes_out_when_its_sector_is_cleared(self):
        self.assertIsNotNone(self.cleared, "sector 3 never ended")
        self.assertEqual(self.cleared[1], beam.OFF)
        w = self.world
        for _ in range(int(12.0 / DT)):
            w.step(Actions())
            self.assertNotIn("beam", [e.kind for e in w.events])

    def test_it_never_runs_in_the_classic_game_or_the_first_two_sectors(self):
        for tuning in (Tuning(campaign=False), Tuning(), Tuning(start_sector=2)):
            w = World(seed=2, tuning=tuning)
            for _ in range(int(12.0 / DT)):     # past where a first sweep would come
                w.step(Actions())
                self.assertNotIn("beam", [e.kind for e in w.events])
            self.assertEqual(w.beam.phase, beam.OFF)


class Cycle(unittest.TestCase):
    def test_after_a_wait_it_warns_then_sweeps_from_beyond_the_wall_to_past_the_hole(self):
        b, rng = beam.Beam(4), np.random.default_rng(5)
        beam.start(b, rng)
        self.assertEqual((b.phase, b.timer), (beam.WAIT, beam.FIRST_WAIT))
        t, events = until(b, rng, beam.WARN)
        self.assertAlmostEqual(t, beam.FIRST_WAIT, delta=2 * DT)
        self.assertEqual([(e[0], e[3]) for e in events], [("beam", BEAM_WARNS)])
        self.assertAlmostEqual(math.hypot(events[0][1], events[0][2]), ARENA)     # announced at the wall
        self.assertAlmostEqual(abs(b.start), ARENA + beam.WIDTH)       # the band starts wholly beyond the wall...
        self.assertTrue(beam.PAST_HOLE[0] <= abs(b.end) <= beam.PAST_HOLE[1])   # ...and stops past the hole,
        self.assertLess(b.start * b.end, 0.0)                          # on its other side
        b.burned[:] = True
        t, events = until(b, rng, beam.SWEEP)
        self.assertAlmostEqual(t, beam.WARN_TIME, delta=2 * DT)
        self.assertEqual([e[3] for e in events], [BEAM_SWEEPS])
        self.assertFalse(b.burned.any())                               # each sweep burns afresh
        offsets = []
        while b.phase == beam.SWEEP:
            beam.update(b, DT, rng, ARENA)
            offsets.append(b.offset)
        self.assertAlmostEqual(len(offsets) * DT, beam.SWEEP_TIME, delta=2 * DT)
        self.assertTrue((np.sign(np.diff(offsets)) == math.copysign(1.0, b.end - b.start)).all())   # one way...
        self.assertEqual(offsets[-1], b.end)                           # ...to where it stops
        self.assertTrue(beam.GAP[0] <= b.timer <= beam.GAP[1])

    def test_stopping_puts_it_out_even_mid_sweep(self):
        b, rng = beam.Beam(4), np.random.default_rng(6)
        beam.start(b, rng)
        until(b, rng, beam.SWEEP)
        beam.update(b, DT, rng, ARENA)
        beam.stop(b)
        self.assertEqual(b.phase, beam.OFF)
        self.assertEqual(beam.update(b, 10.0, rng, ARENA), [])
        self.assertEqual(b.phase, beam.OFF)
        self.assertFalse(beam.strength(b, [beam.across(b) * b.offset], 1.0).any())


class Strength(unittest.TestCase):
    RS = 2.0

    def test_it_is_zero_outside_the_band_and_while_not_sweeping(self):
        # Upstream the band is still straight. The edge is soft by about one traced ray (0.05 r_s,
        # a tenth of a unit here), so the checks sit well inside and well outside it.
        b, half = sweeping(offset=10.0), 0.5 * beam.WIDTH
        s = beam.strength(b, [(-40.0, 10.0), (-40.0, 10.0 + half - 0.4), (-40.0, 10.0 + half + 0.4),
                              (-40.0, 10.0 - half - 0.4)], self.RS)
        np.testing.assert_allclose(s, [1.0, 1.0, 0.0, 0.0], atol=0.05)
        self.assertGreater(beam.strength(b, [(-40.0, 10.0 + half + 0.5)], self.RS, 1.0)[0], beam.THRESHOLD)
        for phase in (beam.OFF, beam.WAIT, beam.WARN):
            b.phase = phase
            self.assertFalse(beam.strength(b, [(-40.0, 10.0)], self.RS).any())

    def test_the_band_turns_with_the_beam(self):
        b = sweeping(angle=0.5 * math.pi, offset=10.0)     # its light travels +z; offsets run along -x
        s = beam.strength(b, [(-10.0, -30.0), (10.0, -30.0)], self.RS)
        self.assertGreater(s[0], 0.9)
        self.assertEqual(s[1], 0.0)
        np.testing.assert_allclose(beam.direction(b), [0.0, 1.0], atol=1e-12)

    def test_behind_the_hole_the_light_it_takes_in_leaves_a_shadow(self):
        """A narrow band lights one side at a time. On the axis behind the hole that light stays
        under the burn line out to the wall; in front of the hole, and far to the side where a ray
        still runs straight, it is full. The old hard tube of radius B_CRIT was wider than this."""
        rs = self.RS
        dark = beam.strength(sweeping(offset=0.0), [(u * rs, 0.0) for u in (3.0, 5.0, 10.0, 20.0)], rs)
        self.assertTrue((dark < beam.THRESHOLD).all(), dark)
        front = beam.strength(sweeping(offset=0.0), [(-8.0 * rs, 0.0)], rs)[0]
        self.assertGreater(front, 0.9)
        beside = beam.strength(sweeping(offset=20.0), [(-30.0, 20.0)], rs)[0]
        self.assertGreater(beside, 0.9)

    def test_rays_that_pass_too_close_end_where_they_fall_in(self):
        rs, b = self.RS, sweeping(offset=6.0)          # rays 3 to 9 u across: the inner ones pass within B_CRIT r_s
        rays = beam.rays(b, rs, ARENA, 7)
        self.assertEqual(len(rays), 7)
        reach = ARENA + 2.0 * beam.WIDTH
        fell = 0
        for ray in rays:
            self.assertEqual(ray.shape, (beam.RAY_POINTS, 2))
            self.assertAlmostEqual(math.hypot(*ray[0]), reach, delta=0.05)     # from beyond the wall
            impact = abs(float(ray[0] @ beam.across(b)))
            if impact < beam.B_CRIT * rs:
                fell += 1
                self.assertLess(math.hypot(*ray[-1]), 3.0 * rs)                 # into the hole,
                self.assertLess(float(ray[-1] @ beam.direction(b)), 1.0 * rs)   # not out the far side
            else:
                self.assertAlmostEqual(math.hypot(*ray[-1]), reach, delta=0.05)
                bend = np.ptp(ray @ beam.across(b))
                self.assertGreater(bend, 0.2)                                   # it does not stay straight
        self.assertEqual(fell, 3)
        b.phase = beam.WARN
        self.assertEqual(beam.rays(b, rs, ARENA), [])


class InTheWorld(unittest.TestCase):
    def test_the_beam_burns_the_ship_and_pushes_it_the_way_the_light_goes(self):
        w = pulsar_world()
        hold_sweep(w, offset=20.0)
        w.ship.pos[0], w.ship.vel[0] = (10.0, 20.0), (0.0, 0.0)
        w.invulnerable, hull = 0.0, w.hull
        w.step(Actions())
        self.assertEqual(w.hull, hull - beam.SHIP_DAMAGE)
        self.assertIn("player_hit", [e.kind for e in w.events])
        self.assertGreater(w.ship.vel[0, 0], 20.0)
        for _ in range(int(0.5 / DT)):              # still in the band, but not burned again while it recovers
            w.step(Actions())
        self.assertEqual(w.hull, hull - beam.SHIP_DAMAGE)

    def test_tucked_in_behind_the_hole_the_ship_rides_a_sweep_out(self):
        """Close behind the hole on its axis the ship is safe, through a sweep aimed straight at
        it. In front of the hole, and beside it out in the band, it is burned. The old point just
        beside the hard shadow tube is not a burn line any more: bent light from one side does not
        fill that spot when the band is centred there."""
        w = pulsar_world()
        rs = w.rs
        for x, z, offset, burned in ((3.0 * rs, 0.0, 0.0, False), (10.0 * rs, 0.0, 0.0, False),
                                     (20.0 * rs, 0.0, 0.0, False), (-3.0 * rs, 0.0, 0.0, True),
                                     (10.0, 20.0, 20.0, True)):
            hold_sweep(w, offset=offset)
            w.ship.pos[0], w.ship.vel[0] = (x, z), (0.0, 0.0)
            w.invulnerable, hull = 0.0, w.hull
            w.step(Actions())
            self.assertEqual(w.hull < hull, burned, f"at ({x / rs:.1f}, {z / rs:.1f}) r_s")

    def test_the_beam_burns_each_enemy_once_a_sweep_and_shoves_it_along(self):
        w = pulsar_world()
        hold_sweep(w, offset=20.0)
        w.ship.pos[0] = (0.0, -40.0)                # out of the band
        k = w.spawn_enemy(BRUTE, 10.0, 20.0)
        w.enemies.vel[k] = (0.0, 0.0)
        hp = float(w.enemies.hp[k])
        w.step(Actions())
        self.assertEqual(w.enemies.hp[k], hp - beam.ENEMY_DAMAGE)
        self.assertIn(("beam_hit", BRUTE), [(e.kind, int(e.value)) for e in w.events])
        self.assertGreater(w.enemies.vel[k, 0], 0.5 * beam.SHOVE)
        for _ in range(int(0.2 / DT)):
            w.enemies.pos[k] = (10.0, 20.0)
            w.step(Actions())
        self.assertEqual(w.enemies.hp[k], hp - beam.ENEMY_DAMAGE)     # once a sweep...
        w.beam.phase, w.beam.timer = beam.WARN, 0.5 * DT
        w.enemies.pos[k] = (10.0, 20.0)
        w.step(Actions())
        self.assertEqual(w.enemies.hp[k], hp - 2.0 * beam.ENEMY_DAMAGE)  # ...and again the next

    def test_a_dart_the_beam_burns_dies_and_scores_nothing(self):
        w = pulsar_world()
        hold_sweep(w, offset=20.0)
        w.ship.pos[0] = (0.0, -40.0)
        k = w.spawn_enemy(DART, 10.0, 20.0)
        kills = w.kills
        w.step(Actions())
        self.assertFalse(w.enemies.alive[k])
        self.assertEqual([(int(e.value), e.points) for e in w.events if e.kind == "kill"], [(DART, 0)])
        self.assertEqual(w.kills, kills)

    def test_a_new_enemy_is_never_marked_burned(self):
        w = pulsar_world()
        w.beam.burned[:] = True
        k = w.spawn_enemy(DRONE, 30.0, 0.0)
        self.assertFalse(w.beam.burned[k])

    def test_the_digest_counts_the_beam_only_while_it_is_on(self):
        w = pulsar_world()
        before = w.digest()
        w.beam.timer += 0.5
        self.assertNotEqual(w.digest(), before)
        beam.stop(w.beam)
        off = w.digest()
        w.beam.angle += 1.0
        w.beam.burned[:] = True
        self.assertEqual(w.digest(), off)

    def test_runs_through_a_sweep_repeat_exactly(self):
        digests = []
        for _ in range(2):
            w = World(seed=5, tuning=Tuning(start_sector=3, invincible=True))
            swept = False
            for _ in range(int(14.0 / DT)):         # the first sweep is over by 2 + 4 + 2 + 3 = 11 s
                w.step(Actions())
                swept |= any(e.kind == "beam" and int(e.value) == BEAM_SWEEPS for e in w.events)
            self.assertTrue(swept)
            digests.append(w.digest())
        self.assertEqual(digests[0], digests[1])


class Look(unittest.TestCase):
    def setUp(self):
        self.w = World(seed=1, tuning=Tuning(campaign=False))
        self.w.set_rs(2.0)
        self.b = self.w.beam

    def look(self) -> np.ndarray:
        return beam_look.rows(self.w, 1.0, 0.0)

    def test_nothing_is_drawn_while_the_beam_is_off_or_waiting(self):
        for phase in (beam.OFF, beam.WAIT):
            self.b.phase = phase
            self.assertEqual(len(self.look()), 0)

    def test_a_warning_shows_the_strip_the_direction_the_stop_and_the_shadow(self):
        b = self.b
        b.phase, b.angle, b.start, b.end = beam.WARN, 0.0, ARENA + beam.WIDTH, -20.0   # light travels +x
        rows = self.look()
        self.assertGreater(len(rows), 40)
        self.assertTrue((rows[:, 5] == scene.STROKE).all())
        self.assertLess(np.hypot(rows[:, 0], rows[:, 1]).max(), ARENA + 6.0)
        self.assertTrue((rows[:, 1] < -15.0).any())                         # the stop side of the strip
        self.assertTrue((rows[:, 1] > 25.0).any())                          # and the side the light comes from
        edge = rows[(rows[:, 6] > 1.7) & (rows[:, 6] > rows[:, 7])]         # the stop line, not the cyan shadow
        self.assertGreater(len(edge), 8)
        self.assertLess(np.corrcoef(edge[:, 0], edge[:, 6])[0, 1], -0.3)   # brighter where the light comes in
        self.assertEqual(rows[:, 6].max(), edge[:, 6].max())                # and that line is the brightest
        shadow = rows[(rows[:, 7] > rows[:, 6] + 0.3) & (rows[:, 0] > 2.0 * self.w.rs)]
        self.assertGreater(len(shadow), 4)                                  # the safe core, behind the hole
        self.assertLess(np.median(np.abs(shadow[:, 1])), 8.0)

    def test_the_stop_bar_marks_where_the_light_stops_not_the_bands_middle(self):
        """The band's middle stops at end and its light reaches WIDTH/2 further, so the bar is
        drawn there. Where the sweep stops, a ship over the bar is burned and one just off it is not."""
        b, rs = self.b, self.w.rs
        b.phase, b.angle, b.start, b.end = beam.WARN, 0.0, ARENA + beam.WIDTH, -20.0   # light travels +x
        rows = self.look()
        bar = rows[(rows[:, 6] > 1.7) & (rows[:, 6] > rows[:, 7]) & (rows[:, 0] < -30.0)]   # upstream: straight
        self.assertGreater(len(bar), 2)
        line = float(np.median(bar[:, 1]))
        self.assertAlmostEqual(line, b.end - 0.5 * beam.WIDTH, delta=0.2)
        b.phase, b.offset = beam.SWEEP, b.end                               # the band where it stops
        over, off = beam.strength(b, [(-40.0, line - 0.5), (-40.0, line - 1.4)], rs, self.w.tuning.ship_radius)
        self.assertGreater(over, beam.THRESHOLD)
        self.assertLess(off, beam.THRESHOLD)

    def test_a_sweep_draws_bent_rays_and_leaves_the_shadow_dark(self):
        b = self.b
        b.phase, b.angle, b.timer = beam.SWEEP, 0.0, 1.0
        b.offset = b.start = b.end = 0.0            # the whole band falls in: nothing bright behind the hole
        rows = self.look()
        self.assertGreater(len(rows), 0)
        self.assertTrue((rows[:, 5] == scene.STROKE).all())
        behind = rows[(rows[:, 0] > 5.0) & (np.abs(rows[:, 1]) < 2.0)]
        if len(behind):
            self.assertLess(behind[:, 6].max(), 0.2)
        b.offset = b.start = b.end = 8.0            # beside the hole: the light bends off the straight strip
        rows = self.look()
        self.assertGreater(len(rows), 0)
        self.assertGreater(np.max(np.abs(rows[:, 1] - 8.0)), 1.5)

    def test_the_beam_burns_only_near_its_drawn_rays(self):
        """Wherever the beam would burn, a drawn ray passes within a ray's spacing.

        The strokes are ribbons: column 2 is already half the piece's length, so the ends sit
        that far from the centre along the heading."""
        b, rs = self.b, self.w.rs
        b.phase, b.angle, b.timer = beam.SWEEP, 0.7, 1.0
        d, n = beam.direction(b), beam.across(b)
        spacing = beam.WIDTH / (beam_look.RAYS - 1)
        for off in np.arange(-15.0, 15.01, 1.5):
            b.offset = b.start = b.end = off
            rows = self.look()
            heading = np.c_[np.cos(rows[:, 4]), np.sin(rows[:, 4])]
            half = rows[:, 2:3] * heading
            a, c = rows[:, 0:2] - half, rows[:, 0:2] + half
            u, v = np.meshgrid(np.arange(-56.0, 56.1, 2.0), off + np.linspace(-0.5, 0.5, 13) * beam.WIDTH)
            p = u.reshape(-1, 1) * d + v.reshape(-1, 1) * n
            p = p[np.hypot(p[:, 0], p[:, 1]) < ARENA]
            lit = p[beam.strength(b, p, rs) >= beam.THRESHOLD]
            if lit.size == 0:
                continue
            self.assertGreater(len(rows), 0, f"offset {off} burns with nothing drawn")
            ac = c - a
            denom = np.einsum("kj,kj->k", ac, ac)
            denom = np.where(denom < 1e-8, 1.0, denom)
            t = np.clip(np.einsum("pkj,kj->pk", lit[:, None, :] - a[None], ac) / denom, 0.0, 1.0)
            near = np.linalg.norm(lit[:, None, :] - (a[None] + t[..., None] * ac[None]), axis=2).min(axis=1)
            self.assertLessEqual(near.max(), spacing + 0.35, f"offset {off}")


class Kept(unittest.TestCase):
    """During a warning the strip is built once and kept; only the lines' throb is set each frame.
    Every frame must still be the rows a fresh build gives (render.beam._warning_anew)."""

    def setUp(self):
        self.w = World(seed=1, tuning=Tuning(campaign=False))
        self.w.set_rs(2.08)
        self.warn(0.3, 1.0, 20.0)

    def warn(self, angle: float, side: float, end: float) -> None:
        b = self.w.beam
        b.phase, b.timer, b.angle = beam.WARN, beam.WARN_TIME, angle
        b.start, b.end = side * (ARENA + beam.WIDTH), -side * end
        b.offset = b.start

    def same(self, time: float) -> np.ndarray:
        """This frame's rows, checked against the same frame built from nothing."""
        w = self.w
        got = beam_look.rows(w, 1.0, time)
        anew = beam_look._warning_anew(w.beam, w.rs, w.tuning.arena_radius, w.tuning.ship_radius, time)
        self.assertEqual(got.shape, anew.shape)
        np.testing.assert_allclose(got, anew, rtol=1e-6, atol=1e-7)
        return got

    def test_only_the_lines_throb_between_frames(self):
        first, later = self.same(0.0), self.same(0.13)
        colour = [6, 7, 8]
        np.testing.assert_array_equal(np.delete(first, colour, axis=1), np.delete(later, colour, axis=1))
        moved = (first[:, colour] != later[:, colour]).any(axis=1)
        self.assertGreater(moved.sum(), 40)
        self.assertFalse(moved[first[:, 9] > 0.0].any())                    # not the backing or the fill
        self.assertFalse(moved[first[:, 7] > first[:, 6] + 0.3].any())      # not the cyan outline or its dashes
        throb = [0.86 + 0.14 * math.sin(t * beam_look.BLINK * math.pi) for t in (0.0, 0.13)]
        np.testing.assert_allclose(later[moved][:, colour] * throb[0], first[moved][:, colour] * throb[1], rtol=1e-5)
        self.assertEqual(first[:, 6].max(), first[first[:, 3] == np.float32(beam_look.STOP_HALF), 6].max())

    def test_the_rows_handed_out_are_the_callers_to_change(self):
        first = self.same(0.4).copy()
        beam_look.rows(self.w, 1.0, 0.4)[:] = 0.0
        np.testing.assert_array_equal(self.same(0.4), first)

    def test_it_is_built_again_when_the_hole_grows(self):
        small = self.same(0.2).copy()
        for rs in (2.08 + 0.2 * DT, 2.3, 2.5):                              # one step of growth, and more
            self.w.set_rs(rs)
            grown = self.same(0.2)
            self.assertFalse(grown.shape == small.shape and np.array_equal(grown, small), rs)
        self.w.set_rs(2.08)
        np.testing.assert_array_equal(self.same(0.2), small)

    def test_it_is_built_again_for_a_new_warning(self):
        first = self.same(0.2).copy()
        for angle, side, end in ((0.3, 1.0, 12.0), (0.3, -1.0, 20.0), (2.1, 1.0, 20.0), (5.0, -1.0, 24.0)):
            self.warn(angle, side, end)
            other = self.same(0.2)
            self.assertFalse(other.shape == first.shape and np.array_equal(other, first), (angle, side, end))
            self.same(0.9)
        self.warn(0.3, 1.0, 20.0)
        self.w.beam.phase, self.w.beam.offset = beam.SWEEP, 4.0             # its sweep, between two warnings
        self.assertGreater(len(beam_look.rows(self.w, 1.0, 1.0)), 0)
        self.warn(0.3, 1.0, 20.0)
        np.testing.assert_array_equal(self.same(0.2), first)

    def test_another_worlds_warning_is_not_this_ones(self):
        other = World(seed=2, tuning=Tuning(campaign=False))
        other.set_rs(2.4)
        other.beam.phase, other.beam.angle = beam.WARN, 1.0
        other.beam.start, other.beam.end = -(ARENA + beam.WIDTH), 15.0
        mine = self.same(0.2).copy()
        theirs = beam_look.rows(other, 1.0, 0.2).copy()
        np.testing.assert_array_equal(self.same(0.2), mine)
        np.testing.assert_array_equal(beam_look.rows(other, 1.0, 0.2), theirs)
        self.assertFalse(mine.shape == theirs.shape and np.array_equal(mine, theirs))


class Lane(unittest.TestCase):
    """The lane behind the hole, as the warning draws it: the opaque fill and the cyan outline
    mark ground where a whole ship is safe, read off the drawn rows and tried against
    beam.strength with the ship's radius, as World tries the ship."""

    ANGLE = 0.6
    SHIP = Tuning().ship_radius

    def drawn(self, rs: float, ship: float | None = None):
        """The warning's rows at this r_s, and its outline pieces, fill strips and lines, each
        as (u, v) of both ends in the beam's frame: u along the light from the hole, v across."""
        w = World(seed=1, tuning=Tuning(campaign=False))
        w.set_rs(rs)
        if ship is not None:
            w.tuning.ship_radius = ship
        b = w.beam
        b.phase, b.angle, b.start, b.end = beam.WARN, self.ANGLE, ARENA + beam.WIDTH, -20.0
        rows = beam_look.rows(w, 1.0, 0.0)
        d, n = beam.direction(b), beam.across(b)
        reach = rows[:, 2:3] * np.c_[np.cos(rows[:, 4]), np.sin(rows[:, 4])]
        a, c = rows[:, 0:2] - reach, rows[:, 0:2] + reach
        ends = np.stack([a @ d, a @ n, c @ d, c @ n], axis=1)
        cyan = rows[:, 7] > rows[:, 6] + 0.3
        outline = cyan & (rows[:, 3] == np.float32(0.22))
        fill = rows[:, 9] == 1.0
        # The hatching and the stop bar, where they are lit: by their halo's radius, less the chevrons.
        lines = ((rows[:, 6:9].sum(axis=1) > 0.0) & (rows[:, 10] != np.float32(0.35))
                 & ((rows[:, 11] == np.float32(0.55)) | (rows[:, 11] == np.float32(0.9))))
        return rows, ends[outline], (ends[fill], rows[fill, 3]), ends[lines]

    def worst(self, uv: np.ndarray, rs: float, step: float = 0.5) -> np.ndarray:
        """The most each ship centred at (u, v) sees, the band tried everywhere a sweep can put
        it. A band covers one bundle of the table whole for nearly its own width, so half a unit
        between tries misses nothing."""
        b = sweeping(self.ANGLE)
        pos = uv[:, :1] * beam.direction(b) + uv[:, 1:] * beam.across(b)
        out = np.zeros(len(pos))
        limit = ARENA + beam.WIDTH
        for offset in np.arange(-limit, limit + 1e-9, step):
            b.offset = b.start = b.end = float(offset)
            out = np.maximum(out, beam.strength(b, pos, rs, self.SHIP))
        return out

    def edge(self, outline: np.ndarray):
        """The outline as (u, |v|) along one edge, in order."""
        side = outline[outline[:, 1] > 0.0]
        u = np.append(side[:, 0], side[-1, 2])
        v = np.append(side[:, 1], side[-1, 3])
        return u, v

    def test_no_sweep_burns_a_ship_inside_the_outline_or_the_fill(self):
        for rs in (2.08, 2.5):
            _, outline, (fill, fill_half), _ = self.drawn(rs)
            self.assertGreater(len(outline), 40)
            self.assertGreater(len(fill), 4)
            # Inside the outline: along both of its edges, off the table's stations, from just
            # inside the line to the axis.
            t = np.array([0.0, 0.31, 0.64, 1.0])[None, :, None]
            on = (outline[:, None, 0:2] * (1.0 - t) + outline[:, None, 2:4] * t).reshape(-1, 2)
            inside = np.concatenate([on * (1.0, 0.9999), on * (1.0, 0.7), on[:len(on) // 2] * (1.0, 0.0)])
            seen = self.worst(inside, rs)
            self.assertLess(seen.max(), beam.THRESHOLD, f"r_s {rs}: inside the outline")
            # The fill: every strip's long edges and its ends, as drawn.
            t = np.linspace(0.0, 1.0, 17)[None, :, None]
            mid = fill[:, None, 0:2] * (1.0 - t) + fill[:, None, 2:4] * t
            edges = np.concatenate([mid + np.array([0.0, s]) * fill_half[:, None, None] for s in (-1.0, 1.0)])
            seen = self.worst(edges.reshape(-1, 2), rs)
            self.assertLess(seen.max(), beam.THRESHOLD, f"r_s {rs}: in the fill")

    def test_the_outline_is_the_edge_of_where_a_ship_is_safe(self):
        """Not just safe: all the way along, a ship no more than a quarter of an r_s outside it is
        burned (the line keeps under the dips between its points, so it is not on the first burn
        everywhere). And it starts where the fill does and runs both sides of the axis alike."""
        for rs in (2.08, 2.5):
            _, outline, (fill, _), _ = self.drawn(rs)
            u, v = self.edge(outline)
            other = outline[outline[:, 1] < 0.0]
            np.testing.assert_allclose(np.append(other[:, 1], other[-1, 3]), -v, atol=1e-4)
            self.assertAlmostEqual(u[0], beam_look.CORE_U * rs, delta=1e-3)
            self.assertAlmostEqual(u[0], fill[:, 0].min(), delta=1e-3)
            self.assertAlmostEqual(u[-1], ARENA * beam_look.LANE_REACH, delta=1e-3)
            self.assertLessEqual(np.diff(u).max(), beam.LANE_STEP * rs + 1e-3)
            steps = np.arange(0.02, 0.2501, 0.02) * rs
            out = np.stack([np.repeat(u, len(steps)), (v[:, None] + steps).ravel()], axis=1)
            seen = self.worst(out, rs).reshape(len(u), len(steps))
            self.assertGreaterEqual(seen.max(axis=1).min(), beam.THRESHOLD, f"r_s {rs}")

    def test_the_fill_stays_inside_the_outline_and_the_hatching_outside(self):
        for rs in (2.0, 2.08, 2.2, 2.5):
            _, outline, (fill, fill_half), lines = self.drawn(rs)
            u, v = self.edge(outline)
            top = (fill[:, [1, 3]] + fill_half[:, None]).max()
            bottom = (fill[:, [1, 3]] - fill_half[:, None]).min()
            self.assertAlmostEqual(top, -bottom, delta=1e-4)                  # the same either side
            self.assertLessEqual(top, beam_look.LANE_V * rs + 1e-4)
            self.assertLess(fill[:, [0, 2]].max(), u[-1])
            self.assertLess(top, v[u <= fill[:, [0, 2]].max() + beam.LANE_STEP * rs].min())
            for k in (0, 2):                                                 # each line piece's two ends
                behind = lines[:, k] > u[0]
                room = np.interp(lines[behind, k], u, v)
                self.assertTrue((np.abs(lines[behind, k + 1]) >= room - 1e-3).all(), f"r_s {rs}")

    def test_a_bigger_ship_gets_a_narrower_lane_and_one_too_big_gets_none(self):
        rs = 2.2
        widths = []
        for ship in (0.5, 1.0, 2.0):
            _, outline, (fill, fill_half), _ = self.drawn(rs, ship)
            widths.append(self.edge(outline)[1])
            self.assertLess((fill[:, 1] + fill_half).max(), widths[-1].min())
        self.assertTrue((widths[0] > widths[1]).all() and (widths[1] > widths[2]).all())
        rows, outline, (fill, _), _ = self.drawn(rs, 5.0)                     # wider than the shadow itself
        self.assertEqual((len(outline), len(fill)), (0, 0))
        self.assertFalse((rows[:, 7] > rows[:, 6] + 0.3).any())               # and no dashes on the axis
        self.assertGreater(len(rows), 40)                                     # the strip is still hatched

    def test_a_hole_too_small_for_its_band_gets_no_lane(self):
        """Under about 1.16 r_s the band is wide enough to carry the light from both sides of
        the hole at once, which safe_lane does not add up: it promises nothing there, and no
        lane is drawn."""
        along, half = beam.safe_lane(1.0, self.SHIP, 3.2, 42.0)
        self.assertEqual((len(along), len(half)), (0, 0))
        self.assertGreaterEqual(beam.WIDTH / 1.15, 2.0 * beam.B_CRIT)
        for rs in (0.05, 0.5, 1.0, 1.15):
            rows, outline, (fill, _), _ = self.drawn(rs)
            self.assertEqual((len(outline), len(fill)), (0, 0), rs)
            self.assertFalse((rows[:, 7] > rows[:, 6] + 0.3).any(), rs)
        for rs in (1.2, 1.6, 4.0):                                           # and above it, one is
            _, outline, _, _ = self.drawn(rs)
            self.assertGreater(len(outline), 8, rs)
        self.assertEqual(len(beam.safe_lane(2.2, self.SHIP, 30.0, 30.0)[0]), 0)
        self.assertEqual(len(beam.safe_lane(0.0, self.SHIP, 3.0, 30.0)[0]), 0)


# ---------------------------------------------------------------- the line-by-line build, frozen
# render/beam.py's _strip as it was at 3d0a347 (09-12-2026), when it built the warning one line
# at a time, with its own copy of every helper it called there (_safe_lane, _shadow_lane, _fall,
# _core_keep, _chevron, _axis_marks and _Strokes), so that a change to a helper cannot change
# both sides of the comparison at once. It reads only render.beam's constants and sim.beam's
# functions. When the warning's look changes on purpose, this copy changes with _strip: the
# look is still a proposal.


def frozen_fall(points: np.ndarray, power: float) -> np.ndarray:
    step = np.hypot(np.diff(points[:, 0]), np.diff(points[:, 1]))
    dist = np.concatenate(([0.0], np.cumsum(step)))
    total = float(dist[-1])
    if total < 1e-4:
        return np.ones(len(points) - 1, dtype=np.float32)
    mid = (0.5 * (dist[:-1] + dist[1:]) / total).astype(np.float32)
    return np.power(1.0 - mid, power).astype(np.float32)


def frozen_safe_lane(rs: float, arena: float, ship: float):
    along, half = beam.safe_lane(rs, ship, beam_look.CORE_U * rs, arena * beam_look.LANE_REACH)
    if len(along) < 2 or float(half.min()) <= 0.0:
        return None
    return along, half


def frozen_core_keep(points: np.ndarray, direction: np.ndarray, across: np.ndarray, lane) -> np.ndarray:
    if lane is None:
        return np.ones(len(points) - 1, dtype=np.float32)
    along, half = lane
    u, v = points @ direction, points @ across
    wide = np.interp(u, along, half)
    wide = np.maximum(wide[:-1], wide[1:])
    hit = ((np.maximum(u[:-1], u[1:]) > along[0])
           & (np.minimum(v[:-1], v[1:]) < wide)
           & (np.maximum(v[:-1], v[1:]) > -wide))
    return (~hit).astype(np.float32)


class FrozenStrokes:
    def __init__(self):
        self.a: list[np.ndarray] = []
        self.b: list[np.ndarray] = []
        self.looks: list[tuple] = []
        self.counts: list[int] = []
        self.fall: list[np.ndarray] = []
        self.show: list[np.ndarray] = []

    def add(self, a, b, half, rgb, glow, glow_r, opacity=0.0, fall=None, show=None, throbs=False) -> None:
        n = len(a)
        if n == 0:
            return
        ones = np.ones(n, dtype=np.float32)
        self.a.append(a)
        self.b.append(b)
        self.looks.append((half, rgb[0], rgb[1], rgb[2], opacity, glow, glow_r, float(throbs)))
        self.counts.append(n)
        self.fall.append(ones if fall is None else fall)
        self.show.append(ones if show is None else show)

    def path(self, points: np.ndarray, *look, **more) -> None:
        self.add(points[:-1], points[1:], *look, **more)

    def rows(self) -> tuple[np.ndarray, np.ndarray]:
        if not self.a:
            return scene.rows(0), np.zeros((0, 1), dtype=bool)
        a = np.concatenate(self.a).astype(np.float32)
        b = np.concatenate(self.b).astype(np.float32)
        look = np.repeat(np.asarray(self.looks, dtype=np.float32), self.counts, axis=0)
        fall = np.concatenate(self.fall)
        d = b - a
        out = scene.rows(len(a))
        out[:, 0:2] = (a + b) * 0.5
        out[:, 2] = np.hypot(d[:, 0], d[:, 1]) * 0.5
        out[:, 3] = look[:, 0]
        out[:, 4] = np.arctan2(d[:, 1], d[:, 0])
        out[:, 5] = scene.STROKE
        out[:, 6:9] = look[:, 1:4] * fall[:, None]
        out[:, 9] = look[:, 4] * np.concatenate(self.show)
        out[:, 10] = look[:, 5] * fall
        out[:, 11] = look[:, 6]
        return out, look[:, 7:8] > 0.0


def frozen_chevron(strokes: FrozenStrokes, points: np.ndarray, frac: float, direction: np.ndarray,
                   across: np.ndarray, lane) -> None:
    step = np.hypot(np.diff(points[:, 0]), np.diff(points[:, 1]))
    dist = np.concatenate(([0.0], np.cumsum(step)))
    if dist[-1] < 6.0:
        return
    target = frac * float(dist[-1])
    k = int(np.clip(np.searchsorted(dist, target), 1, len(points) - 1))
    tangent = points[k] - points[k - 1]
    length = float(np.hypot(tangent[0], tangent[1]))
    if length < 1e-6:
        return
    tangent = tangent / length
    side = np.array([-tangent[1], tangent[0]])
    tip = points[k - 1] + tangent * (target - dist[k - 1])
    if lane is not None:
        along, half = lane
        u = float(tip @ direction)
        if u > along[0] and abs(float(tip @ across)) < float(np.interp(u, along, half)):
            return
    wing, wide = 3.1, 1.65
    left = tip - tangent * wing + side * wide
    right = tip - tangent * wing - side * wide
    colour = np.asarray(beam_look.WARN_COLOUR) * 1.15
    strokes.add(np.stack([left, right]), np.stack([tip, tip]), 0.20, colour, 0.35, 0.55)


def frozen_axis_marks(strokes: FrozenStrokes, state: beam.Beam, rs: float, arena: float) -> None:
    direction = beam.direction(state)
    start = 3.6 * rs
    end = min(arena * 0.82, 24.0 * rs)
    if end <= start + 1.5:
        return
    us = []
    u = start
    while u < end:
        us.append(u)
        u += 3.6
    us = np.asarray(us)
    strokes.add(direction * us[:, None], direction * np.minimum(us + 1.7, end)[:, None],
                0.16, beam_look.SHADOW_COLOUR, 0.35, 0.5)


def frozen_shadow_lane(strokes: FrozenStrokes, state: beam.Beam, rs: float, arena: float, lane) -> None:
    direction, across = beam.direction(state), beam.across(state)
    u0 = beam_look.CORE_U * rs
    u1 = min(arena * 0.62, 16.0 * rs)
    if lane is None or u1 <= u0 + 2.0:
        return
    along, half = lane
    room = float(half[:int(np.searchsorted(along, u1)) + 1].min()) - beam_look.LANE_GAP
    wide = min(beam_look.LANE_V * rs, room)
    if wide < beam_look.LANE_LEAST:
        return
    count = max(2, math.ceil(2.0 * wide / max(0.7, wide / 4.0)))
    strip = 0.62 * 2.0 * wide / count
    shift = across * np.linspace(strip - wide, wide - strip, count)[:, None]
    strokes.add(direction * u0 + shift, direction * u1 + shift, strip, beam_look.LANE_COLOUR, 0.0, 0.25, 1.0)


def frozen_strip(state: beam.Beam, rs: float, arena: float, ship: float) -> tuple[np.ndarray, np.ndarray]:
    look = beam_look
    direction, across = beam.direction(state), beam.across(state)
    lane = frozen_safe_lane(rs, arena, ship)
    side = math.copysign(1.0, state.start - state.end)
    edge = state.end - side * 0.5 * beam.WIDTH
    offsets = [edge]
    off = edge + side * look.HATCH
    while abs(off) < arena - 1.0:
        offsets.append(off)
        off += side * look.HATCH
    strokes = FrozenStrokes()
    frozen_shadow_lane(strokes, state, rs, arena, lane)
    for i, offset in enumerate(offsets):
        line = beam.path(state, float(offset), rs, arena)
        if line is None or len(line) < 2:
            continue
        stop = i == 0
        keep = frozen_core_keep(line, direction, across, lane)
        along = frozen_fall(line, 0.45 if stop else 2.2)
        fall = (0.58 + 0.42 * along if stop else 0.16 + 0.84 * along) * keep
        strokes.path(line, (look.STOP_HALF + 0.34) if stop else 0.46, look.BACK_COLOUR, 0.0, 0.3,
                     look.BACK_OPACITY, show=keep)
        strokes.path(line, look.STOP_HALF if stop else look.LINE_HALF,
                     look.EDGE_COLOUR if stop else look.WARN_COLOUR,
                     0.55 if stop else 0.22, 0.9 if stop else 0.55, fall=fall, throbs=True)
        if not stop:
            frozen_chevron(strokes, line, 0.28, direction, across, lane)
    if lane is not None:
        along, half = lane
        for sign in (1.0, -1.0):
            strokes.path(direction * along[:, None] + across * (sign * half)[:, None],
                         0.22, look.SHADOW_COLOUR, 0.4, 0.6)
        frozen_axis_marks(strokes, state, rs, arena)
    return strokes.rows()


class Together(unittest.TestCase):
    """The warning's strip is built with all its lines together (render.beam._strip), so that a
    hole growing through a warning, which builds it every frame, stays within the budget. For the
    same state, r_s, arena and ship radius it must give the line-by-line build's rows
    (frozen_strip) bit for bit, in the same order, with the same throb flags."""

    GROW = Tuning().hole_growth_rate * DT                       # r_s a growing hole gains in a step
    ANGLES = (0.0, 0.5 * math.pi, 0.4, 1.1, 2.35, math.pi, 3.9, 4.7, 5.6)
    ENDS = (10.0, 17.5, 25.0)                                   # u past the hole the sweep stops
    OTHER_ARENA, OTHER_SHIP = 48.0, 0.6

    def states(self):
        """(angle, side, end, r_s, arena, ship) for every state compared, and what each group
        is for."""
        g = self.GROW
        growing = (2.0, 2.0 + g, 2.0 + 2.0 * g, 2.08, 2.08 + g, 2.2, 2.2 + g, 2.2 + 2.0 * g,
                   2.35, 2.5, 2.5 + g, 2.6)
        ship = Tuning().ship_radius
        groups = [(growing, ARENA, ship), (growing, self.OTHER_ARENA, ship), (growing, ARENA, self.OTHER_SHIP),
                  ((0.5, 1.0, 1.15), ARENA, ship),               # a hole too small for a lane
                  ((2.08, 2.5), ARENA, 5.0),                     # a ship too big for one
                  ((2.08, 2.5), 24.0, ship)]                     # an arena the stop bar can miss
        for sizes, arena, radius in groups:
            for rs in sizes:
                for angle in self.ANGLES:
                    for side in (1.0, -1.0):
                        for end in self.ENDS:
                            yield angle, side, end, rs, arena, radius

    def test_the_strip_is_the_line_by_line_build_bit_for_bit(self):
        compared = no_lane = stop_missed = fell_in = 0
        for angle, side, end, rs, arena, ship in self.states():
            state = (angle, side, end, rs, arena, ship)
            b = beam.Beam(4)
            b.phase, b.timer, b.angle = beam.WARN, beam.WARN_TIME, angle
            b.start, b.end = side * (arena + beam.WIDTH), -side * end
            b.offset = b.start
            got, got_lit = beam_look._strip(b, rs, arena, ship)
            want, want_lit = frozen_strip(b, rs, arena, ship)
            self.assertEqual((got.dtype, got.shape), (want.dtype, want.shape), state)
            self.assertTrue(np.array_equal(got, want), state)
            self.assertEqual(got.tobytes(), want.tobytes(), state)              # -0.0 and all
            self.assertEqual((got_lit.dtype, got_lit.shape), (want_lit.dtype, want_lit.shape), state)
            self.assertTrue(np.array_equal(got_lit, want_lit), state)
            compared += 1
            no_lane += frozen_safe_lane(rs, arena, ship) is None
            stop_missed += beam.path(b, b.end - side * 0.5 * beam.WIDTH, rs, arena) is None
            fell_in += bool((np.hypot(want[:, 0], want[:, 1]) < 1.5 * rs).any())
        self.assertEqual(compared, 2322)
        self.assertEqual(no_lane, 5 * 54)                           # the small holes and the big ship
        self.assertEqual(stop_missed, 2 * 18)                       # the small arena, stopping 25 u past
        self.assertGreater(fell_in, 2000)                           # lines that end where they fall in

    def test_one_trace_gives_each_offset_what_path_gives(self):
        """sim.beam.paths, the strip's one trace for every line, is beam.path offset by offset, bit
        for bit, and fills the rest of each row with that line's last point."""
        offsets = np.concatenate((np.linspace(-66.0, 66.0, 45), (-60.0, 60.0, -24.0, 0.0, 4.4)))
        seen = {"none": 0, "first point twice": 0, "cut going out": 0, "ends inside": 0}
        for rs in (0.0, 0.5, 1.15, 2.08, 2.2 + self.GROW, 2.5):
            b = beam.Beam(4)
            for angle in self.ANGLES:
                b.angle = angle
                for reach in (ARENA, self.OTHER_ARENA, 24.0):
                    points, count = beam.paths(b, offsets, rs, reach)
                    self.assertEqual((points.shape, count.shape), ((len(offsets), beam.RAY_POINTS + 2, 2),
                                                                   (len(offsets),)))
                    for i, offset in enumerate(offsets):
                        line = beam.path(b, float(offset), rs, reach)
                        where = (rs, angle, reach, float(offset))
                        if line is None:
                            seen["none"] += 1
                            self.assertEqual(count[i], 0, where)
                            self.assertFalse(points[i].any(), where)
                            continue
                        self.assertEqual(count[i], len(line), where)
                        self.assertEqual(points[i, :count[i]].tobytes(), line.tobytes(), where)
                        self.assertTrue((points[i, count[i]:] == line[-1]).all(), where)
                        seen["first point twice"] += bool((line[0] == line[1]).all())
                        out = math.hypot(*line[-1]) > 0.999 * reach
                        seen["cut going out" if out else "ends inside"] += 1
        self.assertEqual(seen["none"] + seen["cut going out"] + seen["ends inside"],
                         6 * 9 * 3 * len(offsets))
        for what, n in seen.items():
            self.assertGreater(n, 100, what)

    def test_the_cases_a_strip_never_reaches_are_the_line_by_line_ones_too(self):
        """A chevron's tip sits upstream of the hole and the lane lies behind it, so no strip drops
        a chevron for being in the lane; made-up lanes do it here. Likewise a line with no length,
        and a chevron on a step too short to point anywhere."""
        b = beam.Beam(4)
        b.phase, b.angle = beam.WARN, 0.9
        d, n = beam.direction(b), beam.across(b)
        points, count = beam.paths(b, [-21.0, -12.0, -3.0, 6.0, 15.0, 24.0, 33.0, 42.0, 51.0], 2.2, ARENA)
        short = np.array([[0.0, 0.0], [5.6 - 5e-7, 0.0], [5.6 + 4e-7, 0.0], [20.0, 0.0]])   # its tip's step
        short = np.concatenate((short, np.repeat(short[-1:], points.shape[1] - 4, axis=0)))
        points = np.concatenate((points, short[None]))
        count = np.append(count, 4)
        self.assertTrue((count >= 2).all())
        step = points[:, 1:] - points[:, :-1]
        dist = np.zeros(points.shape[:2])
        np.cumsum(np.hypot(step[:, :, 0], step[:, :, 1]), axis=1, out=dist[:, 1:])
        along = np.linspace(-80.0, 80.0, 41)
        drawn = dropped = 0
        for lane in (None, (along, np.full(41, 90.0)), (along, np.linspace(0.0, 40.0, 41)),
                     (along + 50.0, np.full(41, 30.0)),
                     (np.linspace(-45.0, -20.0, 41), np.full(41, 25.0))):
            tip, left, right, shown = beam_look._chevrons(points, count, dist, 0.28, d, n, lane)
            for j in range(len(points)):
                strokes = FrozenStrokes()
                frozen_chevron(strokes, points[j, :count[j]], 0.28, d, n, lane)
                self.assertEqual(bool(shown[j]), bool(strokes.a), (j, lane is None))
                if strokes.a:
                    self.assertEqual(strokes.a[0].tobytes(), np.stack([left[j], right[j]]).tobytes())
                    self.assertEqual(strokes.b[0].tobytes(), np.stack([tip[j], tip[j]]).tobytes())
                drawn += bool(strokes.a)
                dropped += not strokes.a and j < len(points) - 1
        self.assertGreater(drawn, 15)
        self.assertGreater(dropped, 15)
        self.assertFalse(shown[-1])                                 # the step too short to point
        nothing = np.zeros((6, 2))                                  # a line with no length
        np.testing.assert_array_equal(beam_look._fall(np.zeros((1, 6)), np.array([2.2], dtype=np.float32))[0],
                                      frozen_fall(nothing, 2.2), strict=True)


class Light(unittest.TestCase):
    """The traced field against render.lens, and against the narrow-band probe of 08-12-2026.

    Wide-beam numbers are both sides at once, on the axis. The game's band is about 2.6 r_s
    wide, so only one side reaches a point. Tolerance is 0.08 on the wide beam where the probe
    named a single number, and the brief's ranges otherwise. The slice at 2.2-2.3 r_s is a
    caustic the table's 0.05 r_s ray spacing does not resolve: the axis reads 0 there, where a
    0.01 spacing gives 0.15-0.20 (09-12-2026). The span limit is not the cause; it changes
    nothing behind the hole. Either way it is far under the burn line, so this test leaves it out.
    """

    def test_the_ray_step_matches_the_black_hole_shader(self):
        self.assertEqual(beam.BOUND_RADIUS, lens.BOUND_RADIUS)
        self.assertEqual(beam.STEP_SCALE, lens.STEP_SCALE)
        self.assertEqual(beam.MIN_STEP, lens.MIN_STEP)
        self.assertEqual(beam.MAX_STEP_FRAC, lens.MAX_STEP_FRAC)
        self.assertEqual(beam.MAX_STEPS, lens.MAX_STEPS)
        bound = lens.BOUND_RADIUS
        for impact in (0.0, 1.5, 2.59, 2.60, 3.0, 5.0):
            pos = np.array([-math.sqrt(bound * bound - impact * impact), impact, 0.0])
            vel = np.array([1.0, 0.0, 0.0])
            status, end, end_vel, steps = beam.trace_ray(pos, vel)
            ray = lens.trace_ray(pos, vel)
            self.assertEqual(status, ray.status, impact)
            self.assertEqual(steps, ray.steps, impact)
            np.testing.assert_allclose(end, ray.pos, atol=1e-9)
            np.testing.assert_allclose(end_vel, ray.vel, atol=1e-9)

    def test_the_field_matches_the_narrow_band_probe(self):
        # A wide beam, both sides, on the axis. The probe: 0.15, 0.24, 0.36 at 2 to 3 r_s,
        # 0.56 at 5, 0.74 at 10, 0.88 at 30. The brief's band at 2 to 3 r_s is 0.13 to 0.35.
        wide = {2.0: 0.15, 2.5: 0.24, 3.0: 0.36, 5.0: 0.56, 10.0: 0.74, 30.0: 0.88}
        got = beam.peak_strength(list(wide), np.zeros(len(wide)), 80.0)
        for i, (u, expect) in enumerate(wide.items()):
            if u <= 3.0:
                self.assertGreater(got[i], 0.10, u)
                self.assertLess(got[i], 0.45, u)
            else:
                self.assertAlmostEqual(got[i], expect, delta=0.08, msg=f"u={u}")
        # The game's band, one side. Under 0.5 on the axis from 5 r_s out; 0.52 to 0.64 at the
        # tube's edge from 3 r_s; still under about 0.5 at 1.8 r_s off the axis, out to 30.
        width = 2.6
        axis = beam.peak_strength([5.0, 10.0, 20.0, 30.0], np.zeros(4), width)
        self.assertTrue((axis < beam.THRESHOLD).all(), axis)
        edge = beam.peak_strength([3.0, 3.0], [1.8, 2.6], width)
        self.assertGreater(edge[0], 0.45)
        self.assertLess(edge[1], 0.75)
        far = beam.peak_strength([10.0, 30.0], [1.8, 1.8], width)
        self.assertTrue((far < 0.55).all(), far)

    def test_a_ship_on_the_axis_behind_the_hole_is_never_burned(self):
        """Sitting still on the axis, 3 to 20 r_s behind the hole, through a sweep across it."""
        w = pulsar_world()
        rs, hull = w.rs, w.hull
        for u in (3.0, 5.0, 10.0, 15.0, 20.0):
            for offset in np.linspace(-beam.WIDTH, beam.WIDTH, 7):
                hold_sweep(w, offset=float(offset))
                w.ship.pos[0] = (u * rs, 0.0)
                w.ship.vel[0] = (0.0, 0.0)
                w.invulnerable = 0.0
                w.hull = hull
                w.step(Actions())
                self.assertEqual(w.hull, hull, f"u={u} offset={offset:.1f}")


class Pilot(unittest.TestCase):
    def test_with_the_beam_off_it_is_the_autopilot(self):
        for seed, pos in ((1, (28.0, 0.0)), (2, (-10.0, 22.0)), (4, (0.0, -30.0))):
            w = World(seed=seed, tuning=Tuning(campaign=False, waves=False))
            w.ship.pos[0] = pos
            self.assertEqual(autopilot(w), autopilot(w, beam=False))
            w.beam.phase = beam.WAIT
            w.beam.timer = 3.0
            self.assertEqual(autopilot(w), autopilot(w, beam=False), f"seed {seed} still waiting")

    def test_at_a_warning_it_heads_out_of_the_strip_or_into_the_shadow(self):
        w = World(seed=1, tuning=Tuning(campaign=False, waves=False))
        w.set_rs(2.1)
        b = w.beam
        b.phase, b.angle = beam.WARN, 0.0
        b.start, b.end = ARENA + beam.WIDTH, -18.0          # light travels +x; safe side is -z
        w.ship.pos[0] = (12.0, 16.0)                        # in the strip, clear of the hole
        w.ship.vel[0] = (0.0, 0.0)
        act = autopilot(w)
        self.assertLess(act.move[1], -0.4)                  # toward the safe side of where it stops
        self.assertTrue(act.boost)
        w.ship.pos[0] = (10.0 * w.rs, 0.0)                 # already in the shadow, on the axis
        w.ship.vel[0] = (0.0, 0.0)
        held = autopilot(w)
        self.assertLess(abs(held.move[1]), 0.35)           # it does not bolt out across the strip
        self.assertGreater(held.move[0], -0.2)            # and it does not turn back into the hole

    def test_it_rides_a_warned_sweep_without_being_burned(self):
        w = World(seed=2, tuning=Tuning(campaign=False, waves=False, invincible=False))
        w.set_rs(2.1)
        w.ship.pos[0] = (18.0, 14.0)
        w.ship.vel[0] = (0.0, 4.0)
        w.invulnerable = 0.0
        w.hull = 3
        b = w.beam
        b.phase, b.timer, b.angle = beam.WARN, beam.WARN_TIME, 0.3
        b.start, b.end = ARENA + beam.WIDTH, -15.0
        self._ride(w)
        w.ship.pos[0] = (10.0 * w.rs, 0.3)              # already in the shadow, a little off the axis
        w.ship.vel[0] = (0.0, 6.0)
        w.invulnerable = 0.0
        w.hull = 3
        b.phase, b.timer = beam.WARN, beam.WARN_TIME
        self._ride(w)

    def _ride(self, w: World) -> None:
        hull = w.hull
        for _ in range(int(8.0 / DT)):
            w.step(autopilot(w))
            self.assertTrue(w.player_alive)
            self.assertEqual(w.hull, hull)
            if w.beam.phase == beam.WAIT:
                break
        self.assertEqual(w.beam.phase, beam.WAIT)


class Tip(unittest.TestCase):
    def test_the_first_warning_brings_a_tip_once(self):
        w, m = World(seed=1), screens.Messages()
        m.feed([Event("beam", ARENA, 0.0, BEAM_SWEEPS)], w, 1.0)
        self.assertEqual(m.tips, [])
        m.feed([Event("beam", ARENA, 0.0, BEAM_WARNS)], w, 2.0)
        m.feed([Event("beam", ARENA, 0.0, BEAM_WARNS)], w, 3.0)
        self.assertEqual([(t.text, t.sub) for t in m.tips], [(screens.BEAM_TIP, screens.BEAM_TIP_SUB)])

    def test_every_tip_fits_the_screen(self):
        for width, height in ((1920, 1080), (1680, 1050), (1280, 720)):
            s = height / 1080.0
            for text in [*screens.TIPS.values(), screens.BEAM_TIP]:
                self.assertLessEqual(font.measure(text, screens.TIP * s), width - 2.0 * screens.MARGIN * s, text)


if __name__ == "__main__":
    unittest.main()
