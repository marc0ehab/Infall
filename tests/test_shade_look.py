"""Checks the Shade's look (render/bosses.py: shade_rows and its part of over_rows), its entries in
the effects' tables, and the campaign win's jump (render/fx.py). Looks only: the pictures are
tools/shoot_shade.py's.

Run from the project folder:
    .venv\\Scripts\\python.exe -m unittest tests.test_shade_look -v
"""
from __future__ import annotations

import pathlib
import sys
import unittest

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from infall.render import bosses as look  # noqa: E402
from infall.render import fx as effects  # noqa: E402
from infall.render import moments, scene  # noqa: E402
from infall.render.fx import Fx  # noqa: E402
from infall.sim import bosses  # noqa: E402
from infall.sim.actions import Actions  # noqa: E402
from infall.sim.kinds import BRUTE, ORBITER, SHADE, WON_JUMPED, WON_WAITING  # noqa: E402
from infall.sim.tuning import DT, Tuning  # noqa: E402
from infall.sim.world import Event, World  # noqa: E402


def sandbox(seed: int = 1) -> World:
    w = World(seed=seed, tuning=Tuning(waves=False, invincible=True))
    w.set_rs(2.2)
    return w


def shade(w: World, x: float = 30.0, z: float = 0.0) -> int:
    k = w.spawn_enemy(SHADE, x, z)
    assert k is not None
    return k


def drawn(shield: float = 1.0, bared: bool = False, left: float = 0.0, flash: float = 0.0,
          time: float = 3.0) -> np.ndarray:
    return look.shade_rows(4.0, -7.0, shield, bared, left, flash, time)


def lit(rows: np.ndarray) -> np.ndarray:
    """The rows that add light (the dark stage and the black heart add none)."""
    return rows[rows[:, 6:9].max(axis=1) > 0.05]


def plates(rows: np.ndarray) -> np.ndarray:
    """The shield's plates: capsules on the shield's ring."""
    r = np.hypot(rows[:, 0] - 4.0, rows[:, 1] + 7.0)
    return rows[(rows[:, 5] == scene.CAPSULE) & (np.abs(r - look.SHIELD_R) < 1e-3)]


def window(rows: np.ndarray) -> np.ndarray:
    """The bare window's segments: capsules on the window's ring."""
    r = np.hypot(rows[:, 0] - 4.0, rows[:, 1] + 7.0)
    return rows[(rows[:, 5] == scene.CAPSULE) & (np.abs(r - look.WINDOW_R) < 1e-3)]


def nearest_light(rows: np.ndarray, cx: float, cz: float) -> np.ndarray:
    """How near each row's light, its glow included, comes to (cx, cz), by sprite.frag's shapes: a
    ring's centre line, or a capsule's (a circle's is its centre); negative if it covers the point."""
    out = np.empty(len(rows))
    for i, (x, z, half_long, half_wide, turn, shape) in enumerate(rows[:, 0:6].astype(float)):
        reach = float(rows[i, 11])
        if shape == scene.RING:
            out[i] = abs(np.hypot(x - cx, z - cz) - half_long) - half_wide - reach
            continue
        assert shape in (scene.CAPSULE, scene.CIRCLE), shape
        a = max(half_long - half_wide, 0.0) if shape == scene.CAPSULE else 0.0
        along = float(np.clip((cx - x) * np.cos(turn) + (cz - z) * np.sin(turn), -a, a))
        line = np.hypot(x + along * np.cos(turn) - cx, z + along * np.sin(turn) - cz)
        out[i] = line - (half_wide if shape == scene.CAPSULE else max(half_long, half_wide)) - reach
    return out


class Rows(unittest.TestCase):
    def assert_rows(self, got: np.ndarray) -> None:
        self.assertEqual(got.dtype, np.float32)
        self.assertEqual(got.ndim, 2)
        self.assertEqual(got.shape[1], 15)
        self.assertTrue(bool(np.isfinite(got).all()))

    def test_every_state_is_float32_rows_of_twelve(self):
        for got in (drawn(), drawn(0.4), drawn(0.01), drawn(1.0, flash=0.08), drawn(0.0, True, 6.0),
                    drawn(0.0, True, 0.4), drawn(0.0, True, 0.0), drawn(0.0, True, 30.0, flash=0.08)):
            self.assert_rows(got)
            self.assertGreater(len(got), 0)

    def test_the_same_moment_draws_the_same_rows(self):
        np.testing.assert_array_equal(drawn(0.6, time=12.5), drawn(0.6, time=12.5))
        np.testing.assert_array_equal(drawn(0.0, True, 2.0, time=12.5), drawn(0.0, True, 2.0, time=12.5))

    def test_a_world_with_a_shade_draws_it_and_one_without_draws_none(self):
        w = sandbox()
        self.assertEqual(len(look.over_rows(w, 1.0, 0.0)), 0)
        self.assertEqual(len(look.under_rows(w, 1.0, 0.0)), 0)
        orbiter = w.spawn_enemy(ORBITER, 40.0, 0.0)
        alone = look.over_rows(w, 1.0, 0.0)
        self.assertEqual(len(look._shade_rows(w, 1.0, 0.0)), 0)       # another boss is not a Shade
        k = shade(w)
        both = look.over_rows(w, 1.0, 0.0)
        own = look._shade_rows(w, 1.0, 0.0)
        self.assert_rows(own)
        self.assertGreater(len(own), 0)
        np.testing.assert_array_equal(both, np.concatenate([alone, own]))   # the Orbiter's rows are as they were
        np.testing.assert_allclose(own[:, 0:2].mean(axis=0), w.enemies.pos[k], atol=0.5)
        w.enemies.kill(np.array([k]))
        np.testing.assert_array_equal(look.over_rows(w, 1.0, 0.0), alone)
        self.assertTrue(w.enemies.alive[orbiter])

    def test_drawing_leaves_the_world_as_it_was(self):
        w = sandbox()
        k = shade(w)
        bosses.burn(w.enemies, np.array([k]), [])
        w.enemies.flash[k] = 0.05
        before = w.digest()
        read = [a.copy() for a in (w.enemies.flash, w.enemies.prev_pos, w.enemies.kind)]   # what the look reads
        look.under_rows(w, 0.5, 1.0)                                                        # that the digest leaves out
        look.over_rows(w, 0.5, 1.0)
        scene.build(w, 0.5, 1.0)
        self.assertEqual(before, w.digest())
        for was, now in zip(read, (w.enemies.flash, w.enemies.prev_pos, w.enemies.kind)):
            np.testing.assert_array_equal(was, now)


class Shield(unittest.TestCase):
    def test_whole_tired_and_bared_draw_differently(self):
        whole, tired, bared = drawn(1.0), drawn(0.5), drawn(0.0, True, 5.0)
        self.assertEqual(len(plates(whole)), look.SHIELD_PLATES)
        self.assertLess(len(plates(tired)), len(plates(whole)))
        self.assertGreater(len(plates(tired)), 0)
        self.assertEqual(len(plates(bared)), 0)
        self.assertEqual(len(window(whole)) + len(window(tired)), 0)
        self.assertGreater(len(window(bared)), 0)

    def test_plates_drop_out_and_thin_as_it_tires(self):
        counts, widths, bright = [], [], []
        for shield in np.linspace(1.0, 0.02, 50):
            on = plates(drawn(float(shield)))
            counts.append(len(on))
            widths.append(float(on[:, 3].max()))
            bright.append(float(on[:, 6:9].max()))
        self.assertTrue(all(b <= a for a, b in zip(counts, counts[1:])))
        self.assertEqual(counts[0], look.SHIELD_PLATES)
        self.assertEqual(counts[-1], 1)                              # some shield left, a plate left
        self.assertTrue(all(b <= a for a, b in zip(widths, widths[1:])))
        self.assertLess(widths[-1], widths[0])
        self.assertLess(bright[-1], bright[0])

    def test_only_a_whole_shield_is_sealed(self):
        def seal(rows: np.ndarray) -> np.ndarray:
            return rows[(rows[:, 5] == scene.RING) & (np.abs(rows[:, 2] - look.SHIELD_R) < 1e-3)]

        self.assertEqual(len(seal(drawn(1.0))), 1)
        self.assertEqual(len(seal(drawn(0.97))), 0)
        self.assertEqual(len(seal(drawn(0.0, True, 3.0))), 0)

    def test_the_ring_turns_with_the_worlds_clock(self):
        self.assertFalse(np.array_equal(plates(drawn(time=1.0))[:, 0:2], plates(drawn(time=1.5))[:, 0:2]))

    def test_a_shot_it_holds_flashes_the_plates_and_ripples(self):
        calm, struck = drawn(0.75), drawn(0.75, flash=0.08)
        self.assertEqual(len(plates(calm)), len(plates(struck)))
        self.assertGreater(float(plates(struck)[:, 6:9].max()), 2.0 * float(plates(calm)[:, 6:9].max()))
        self.assertEqual(len(struck), len(calm) + 1)                 # the ripple
        fading = drawn(0.75, flash=0.02)
        self.assertLess(float(plates(fading)[:, 6:9].max()), float(plates(struck)[:, 6:9].max()))

    def test_its_heart_stays_dark_while_shielded(self):
        """A dark body: nothing drawn over the black heart adds light inside it, glow and all (the
        edge's inward glow is drawn before it, and the heart covers that)."""
        for rows in (drawn(1.0), drawn(0.3), drawn(1.0, flash=0.08)):
            at = np.flatnonzero((rows[:, 5] == scene.CIRCLE) & (rows[:, 9] == 1.0))
            self.assertEqual(len(at), 1)
            over = lit(rows[at[0] + 1:])
            self.assertGreater(len(over), 0)
            self.assertGreater(float(nearest_light(over, 4.0, -7.0).min()), look.SHADE_HEART[0])
        heart = drawn(1.0)
        heart = heart[(heart[:, 5] == scene.CIRCLE) & (heart[:, 9] == 1.0)]
        self.assertEqual(len(heart), 1)
        self.assertLess(float(heart[0, 6:9].max()), 0.05)
        across = scene.one(4.0, -7.0, 1.6, 0.1, 0.3, scene.CAPSULE, (2.0, 2.0, 2.0), 0.0, 0.2, 0.2)
        self.assertLess(float(nearest_light(across, 4.0, -7.0)[0]), 0.0, "a lit streak across it is caught")


class Bared(unittest.TestCase):
    def test_bared_it_burns(self):
        rows = drawn(0.0, True, 5.0)
        core = rows[(rows[:, 5] == scene.CIRCLE) & (rows[:, 9] == 1.0)]
        self.assertEqual(len(core), 1)
        self.assertGreater(float(core[0, 6]), 1.0)                   # hot: red leads...
        self.assertGreater(float(core[0, 6]), float(core[0, 8]) * 2.0)   # ...far over blue
        flames = rows[(rows[:, 5] == scene.CAPSULE)
                      & (np.hypot(rows[:, 0] - 4.0, rows[:, 1] + 7.0) < look.SHIELD_R)]
        self.assertEqual(len(flames), look.FLAMES)

    def test_the_flames_flicker_with_the_clock(self):
        self.assertFalse(np.array_equal(drawn(0.0, True, 5.0, time=1.0), drawn(0.0, True, 5.0, time=1.1)))

    def test_early_and_late_in_the_window_draw_differently(self):
        early, late = drawn(0.0, True, 5.6), drawn(0.0, True, 0.6)
        self.assertEqual(len(window(early)), 6)                      # a segment for each second left
        self.assertEqual(len(window(late)), 1)
        self.assertFalse(np.array_equal(window(early)[0, 6:9], window(late)[0, 6:9]))   # the last ones go red
        self.assertGreater(float(window(late)[0, 6]), 3.0 * float(window(late)[0, 7]))

    def test_the_window_runs_down_without_a_jump(self):
        """The segments' whole length, round ends included, falls at a steady rate as the time runs
        out, to nothing: no dot is left to blink out as each second ends."""
        lengths = []
        for left in np.linspace(8.0, 0.0, 161):
            rows = window(drawn(0.0, True, float(left)))
            lengths.append(float((2.0 * rows[:, 2]).sum()) if len(rows) else 0.0)
        drops = -np.diff(lengths)
        self.assertGreaterEqual(float(drops.min()), -1e-6, "it never grows")
        self.assertLessEqual(float(drops.max()), 1.01 * float(drops.mean()), "nor falls in a jump")
        self.assertEqual(lengths[-1], 0.0)
        self.assertGreater(lengths[0], 7.0 * lengths[len(lengths) - 21])      # 8 s against 1 s

    def test_the_last_segment_fades_its_glow_as_it_goes(self):
        last = window(drawn(0.0, True, 3.0 + 1e-3))[-1]
        self.assertLess(float(last[2]), 0.01)
        self.assertLess(float(last[10]), 0.05)

    def test_a_long_window_shows_no_more_than_its_ring_holds(self):
        self.assertEqual(len(window(drawn(0.0, True, 60.0))), look.WINDOW_MOST)
        self.assertLessEqual(look.WINDOW_MOST * look.WINDOW_STEP, 2.0 * np.pi)

    def test_the_plates_close_back_in_at_the_end(self):
        def closing(left: float) -> np.ndarray:
            rows = drawn(0.0, True, left)
            r = np.hypot(rows[:, 0] - 4.0, rows[:, 1] + 7.0)
            gold = rows[:, 7] > 0.3 * rows[:, 6]                     # gold, not the hurry's red
            return r[(rows[:, 5] == scene.CAPSULE) & (r > look.SHIELD_R - 1e-3) & gold
                     & (np.abs(r - look.WINDOW_R) > 1e-3)]

        self.assertEqual(len(closing(look.SHADE_HURRY + 0.5)), 0)
        far, near = closing(0.9 * look.SHADE_HURRY), closing(0.05)
        self.assertEqual(len(far), look.SHIELD_PLATES)
        self.assertLess(float(near.mean()), float(far.mean()))
        self.assertAlmostEqual(float(near.mean()), look.SHIELD_R, delta=0.1)

    def test_a_shot_that_hurts_it_flashes_the_core(self):
        def core(flash: float) -> np.ndarray:
            rows = drawn(0.0, True, 4.0, flash=flash)
            return rows[(rows[:, 5] == scene.CIRCLE) & (rows[:, 9] == 1.0)][0]

        self.assertGreater(float(core(0.08)[6:9].min()), 3.0)        # white
        self.assertLess(float(core(0.0)[8]), 0.5)
        self.assertGreater(float(core(0.08)[2]), float(core(0.0)[2]))


class InTheWorld(unittest.TestCase):
    def test_it_follows_the_shield_through_a_bare_window(self):
        w = sandbox()
        k = shade(w)
        self.assertEqual(len(plates_at(w, k)), look.SHIELD_PLATES)
        bosses.burn(w.enemies, np.array([k]), [])
        self.assertEqual(len(plates_at(w, k)), 0)
        first = None
        for _ in range(int(60.0 / DT)):
            w.step(Actions())
            if float(bosses.shade_bare_left(w.enemies, [k])[0]) <= look.SHADE_HURRY:
                break                                                # from here the plates close in across its ring
            rows = look._shade_rows(w, 1.0, w.time)
            r = np.hypot(rows[:, 0] - w.enemies.pos[k, 0], rows[:, 1] - w.enemies.pos[k, 1])
            count = int(((rows[:, 5] == scene.CAPSULE) & (np.abs(r - look.WINDOW_R) < 1e-3)).sum())
            first = count if first is None else first
            self.assertLessEqual(count, first)
        self.assertGreater(first, 1)
        for _ in range(int(60.0 / DT)):
            if not bosses.shade_bared(w.enemies, [k])[0]:
                break
            w.step(Actions())
        self.assertTrue(w.enemies.alive[k])
        self.assertFalse(bosses.shade_bared(w.enemies, [k])[0])
        self.assertGreater(len(plates_at(w, k)), 0)                  # its shield is back

    def test_its_body_is_dark_and_a_hit_does_not_whiten_it(self):
        w = sandbox()
        k = shade(w)
        w.enemies.flash[k] = 0.08
        body = scene.enemies(w.enemies, 1.0)
        self.assertEqual(len(body), 1)
        self.assertEqual(float(body[0, 9]), 1.0)
        self.assertLess(float(body[0, 6:9].max()), 0.05)
        self.assertAlmostEqual(float(body[0, 2]), look.SHADE_BODY)

    def test_the_look_reads_only_the_contracts_names(self):
        """Part A may change the Shade's Pool fields and numbers: the look uses the three
        functions, pos and flash (docs/briefs/shade.md, "The contract")."""
        text = (ROOT / "infall" / "render" / "bosses.py").read_text(encoding="utf-8")
        start = text.index("def _shade_rows")
        end = text.index("def _giant_rows")
        for name in ("pool.state", "pool.aux", "pool.timer", "BARE_TIME", "SHADE_TIRES", "SHADE_ORBIT"):
            self.assertNotIn(name, text[start:end], name)


def plates_at(w: World, k: int) -> np.ndarray:
    rows = look._shade_rows(w, 1.0, w.time)
    r = np.hypot(rows[:, 0] - w.enemies.pos[k, 0], rows[:, 1] - w.enemies.pos[k, 1])
    return rows[(rows[:, 5] == scene.CAPSULE) & (np.abs(r - look.SHIELD_R) < 1e-3)]


class Tables(unittest.TestCase):
    def test_its_death_is_violet_not_black(self):
        ring = effects._shock_colour(SHADE)
        self.assertGreater(float(ring[2]), float(ring[0]))           # violet: blue over red over green
        self.assertGreater(float(ring[0]), float(ring[1]))
        sparks = effects.SPARK_LOOK[SHADE]
        self.assertGreater(max(sparks), 1.0)
        self.assertGreater(sparks[2], sparks[0])

    def test_its_kill_and_its_swallow_throw_their_bursts(self):
        for kind in ("kill", "swallow"):
            fx, w = Fx(3), sandbox()
            fx.feed([Event(kind, 12.0, 5.0, float(SHADE), 3000)], w)
            fx.update(w, DT, 1.0)
            over = fx.over(w, 1.0)
            self.assertGreater(len(over), 20)
            self.assertGreater(float(over[:, 6:9].max()), 1.0)

    def test_its_flare_is_a_bosss_under_the_ships(self):
        self.assertGreater(moments.STRENGTH[SHADE], moments.STRENGTH[BRUTE])
        self.assertLess(moments.STRENGTH[SHADE], moments.SHIP_STRENGTH)


class Jump(unittest.TestCase):
    """The campaign win's moment: World raises "won" where the ship was."""

    def start(self, x: float = 18.0, z: float = -9.0) -> tuple[Fx, World]:
        fx, w = Fx(5), sandbox()
        self.assertEqual(len(fx.over(w, 1.0)), 0)
        fx.feed([Event("won", x, z, float(WON_JUMPED))], w)
        return fx, w

    def test_it_starts_on_the_event_and_ends(self):
        fx, w = self.start()
        fx.update(w, DT, 1.0)
        rows = fx.over(w, 1.0)
        self.assertGreater(len(rows), 0)
        self.assertEqual(rows.dtype, np.float32)
        self.assertEqual(rows.shape[1], 15)
        seen = 0.0
        while len(fx.over(w, 1.0)):
            fx.update(w, DT, 1.0)
            seen += DT
            self.assertLess(seen, 3.0)
        self.assertGreater(seen, 0.8 * effects.JUMP_LIFE)
        self.assertLessEqual(seen, effects.JUMP_LIFE + 0.02)
        fx.update(w, 1.0, 1.0)
        self.assertEqual(len(fx.over(w, 1.0)), 0)                    # and it stays ended

    def test_no_other_event_starts_it(self):
        fx, w = Fx(5), sandbox()
        fx.feed([Event("game_over", 3.0, 4.0), Event("wave_clear", 0.0, 0.0, 20.0), Event("sector_clear", 0.0, 0.0, 4.0)], w)
        fx.update(w, DT, 1.0)
        self.assertEqual(len(fx.over(w, 1.0)), 0)

    def test_a_pause_holds_it_and_a_new_run_drops_it(self):
        fx, w = self.start()
        fx.update(w, 0.3, 1.0)
        held = fx.over(w, 1.0).copy()
        fx.update(w, 0.0, 1.0)
        np.testing.assert_array_equal(fx.over(w, 1.0), held)
        fx.reset()
        self.assertEqual(len(fx.over(w, 1.0)), 0)

    def test_it_is_cyan(self):
        fx, w = self.start()
        for _ in range(int(effects.JUMP_LIFE / DT) - 2):
            fx.update(w, DT, 1.0)
            rows = fx.over(w, 1.0)
            self.assertTrue(bool((rows[:, 8] >= rows[:, 6]).all()))      # blue over red in every row
            self.assertTrue(bool((rows[:, 9] == 0.0).all()))             # light only: it darkens nothing

    def test_it_gathers_then_leaves_straight_out_from_the_hole(self):
        fx, w = self.start(18.0, -9.0)
        out = np.array([18.0, -9.0]) / np.hypot(18.0, -9.0)
        gather, reach = [], []
        for _ in range(int(effects.JUMP_LIFE / DT) - 2):
            fx.update(w, DT, 1.0)
            rows = fx.over(w, 1.0)
            rings = rows[(rows[:, 5] == scene.RING) & (np.hypot(rows[:, 0] - 18.0, rows[:, 1] + 9.0) < 1e-3)]
            if len(rings):
                gather.append(float(rings[0, 2]))
            streak = rows[(rows[:, 5] == scene.CAPSULE) & (rows[:, 2] > 10.0)]
            if len(streak):
                # along the way out, and its far end beyond where the ship was
                self.assertAlmostEqual(abs(float(np.cos(streak[0, 4]) * out[0] + np.sin(streak[0, 4]) * out[1])), 1.0,
                                       places=5)
                reach.append(float((streak[0, 0:2] - (18.0, -9.0)) @ out) + float(streak[0, 2]))
        self.assertGreater(len(gather), 5)
        self.assertTrue(all(b < a for a, b in zip(gather, gather[1:])))   # the ring closes: nothing spreads as a kill's does
        self.assertTrue(all(b >= a - 0.02 for a, b in zip(reach, reach[1:])))   # (its round end thins as it fades)
        self.assertGreater(reach[-1], 60.0)                               # out past the wall

    def test_at_the_hole_itself_it_still_leaves(self):
        fx, w = self.start(0.0, 0.0)
        fx.update(w, 0.5, 1.0)
        rows = fx.over(w, 1.0)
        self.assertGreater(len(rows), 0)
        self.assertTrue(bool(np.isfinite(rows).all()))

    def test_it_takes_nothing_from_any_generator_and_leaves_the_world(self):
        fx, w = Fx(5), sandbox()
        before, drew, play = w.digest(), fx.rng.bit_generator.state, w.rng.bit_generator.state
        fx.feed([Event("won", 18.0, -9.0, float(WON_JUMPED))], w)
        fx._update_jump(0.4)
        fx._jump_rows()
        self.assertEqual(before, w.digest())
        self.assertEqual(drew, fx.rng.bit_generator.state)
        self.assertEqual(play, w.rng.bit_generator.state)

    def test_the_real_win_feeds_it(self):
        """World._win raises the event where the ship was; fed as the game feeds it, the jump starts there."""
        w = World(seed=1, tuning=Tuning(start_sector=4))
        w.ship.pos[0] = (22.0, 6.0)
        w._win()
        self.assertEqual([int(e.value) for e in w.events if e.kind == "won"], [WON_JUMPED])
        fx = Fx(1)
        fx.feed(list(w.events), w)
        self.assertTrue(w.won)
        self.assertEqual(fx.jump_pos, (22.0, 6.0))
        fx.update(w, DT, 1.0)
        self.assertGreater(len(fx.over(w, 1.0)), 0)

    def test_a_win_with_no_ship_out_has_no_jump(self):
        """The last ship lost and the next not yet back when the sector is cleared: nothing jumps clear."""
        w = World(seed=1, tuning=Tuning(start_sector=4))
        w.ship.pos[0] = (22.0, 6.0)
        w.ship.kill(0)
        w._win()
        self.assertTrue(w.won)
        self.assertEqual([int(e.value) for e in w.events if e.kind == "won"], [WON_WAITING])
        fx = Fx(1)
        fx.feed(list(w.events), w)
        for _ in range(int(effects.JUMP_LIFE / DT)):
            fx.update(w, DT, 1.0)
            self.assertEqual(len(fx.over(w, 1.0)), 0)


if __name__ == "__main__":
    unittest.main()
