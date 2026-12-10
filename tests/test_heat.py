"""The disk's flares in the simulation and the flare's heat (infall/sim/flares.py), phase 4's second
rule, behind Tuning.heat; and a torn enemy's flare in the look (infall/render/moments.py)."""
from __future__ import annotations

import math
import unittest

import numpy as np

from infall import overlay
from infall.render import moments
from infall.sim import enemies, flares, gravity, tear
from infall.sim.actions import Actions
from infall.sim.kinds import ALL_ENEMY_KINDS, BRUTE, DART, DRONE, ENEMY_KINDS, GIANT, GUNNER, ORBITER, SHADE
from infall.sim.tuning import DT, Tuning
from infall.sim.world import Event, World


def sandbox(heat: bool = True, **kw) -> World:
    """A world with no waves, the ship invincible and far from the hole, the heat on unless told."""
    w = World(seed=4, tuning=Tuning(**{**dict(waves=False, invincible=True, heat=heat), **kw}))
    w.rocks.kill(w.rocks.live())
    return w


def hold(w: World, kind: int, dist: float, angle: float = 0.0) -> int:
    """An enemy at rest `dist` u from the hole."""
    x, z = dist * math.cos(angle), dist * math.sin(angle)
    k = w.spawn_enemy(kind, x, z)
    w.enemies.pos[k] = (x, z)
    w.enemies.vel[k] = 0.0
    return k


def feed_the_hole(w: World, kind: int = DRONE, angle: float = 0.0) -> None:
    """Drop an enemy just inside the swallow radius: the next step swallows it."""
    hold(w, kind, 0.8 * w.swallow_radius, angle)


def light_up(w: World, strength: float = 2.0, age: float = 0.2, fade: float = flares.FADE) -> None:
    """A flare already burning, as if the main hole took something `age` seconds ago."""
    w.flares.append((w.time - age, strength, fade))


class TheFlares(unittest.TestCase):
    def test_the_look_takes_its_numbers_from_the_simulation(self):
        self.assertIs(moments.STRENGTH, flares.STRENGTH)
        self.assertEqual(moments.SHIP_STRENGTH, flares.SHIP_STRENGTH)
        self.assertEqual((moments.FLARE_RISE, moments.FLARE_FADE, moments.FLARE_LIFE),
                         (flares.RISE, flares.FADE, flares.LIFE))
        self.assertEqual(set(flares.STRENGTH), set(ALL_ENEMY_KINDS))
        for age in (-1.0, 0.0, 0.01, 0.03, 0.06, 0.2, 0.8, 2.0, 5.0):
            self.assertEqual(moments.flare_life(age), flares.life(age))
            self.assertEqual(moments.flare_life(age, flares.TORN_FADE), flares.life(age, flares.TORN_FADE))

    def test_a_flares_life_is_what_it_was(self):
        """The curve the look had before it moved here: a smoothstep up over RISE, times exp(-age / FADE)."""
        self.assertEqual((flares.RISE, flares.FADE, flares.LIFE), (0.06, 0.8, 4.0))
        for age in (0.0, 0.015, 0.03, 0.06, 0.1, 0.5, 1.0, 3.0):
            x = min(age / 0.06, 1.0)
            self.assertEqual(flares.life(age), x * x * (3.0 - 2.0 * x) * math.exp(-age / 0.8))
        self.assertEqual(flares.life(-0.1), 0.0)
        self.assertEqual(flares.STRENGTH, {DRONE: 1.0, DART: 0.8, GUNNER: 1.2, BRUTE: 1.8, ORBITER: 2.0, GIANT: 2.0,
                                           SHADE: 2.0})
        self.assertEqual(flares.SHIP_STRENGTH, 2.2)

    def test_a_torn_enemys_flare_is_the_longest_and_the_brightest_of_its_kind(self):
        self.assertGreater(flares.TORN_GAIN, 1.0)
        self.assertGreater(flares.TORN_FADE, flares.FADE)
        for kind in ENEMY_KINDS:
            torn, fed = flares.of("torn", kind), flares.of("swallow", kind)
            self.assertEqual(fed, (flares.STRENGTH[kind], flares.FADE))
            self.assertEqual(torn, (flares.STRENGTH[kind] * flares.TORN_GAIN, flares.TORN_FADE))
            for age in (0.06, 0.3, 1.0, 2.0, 4.0):
                self.assertGreater(torn[0] * flares.life(age, torn[1]), fed[0] * flares.life(age, fed[1]))
        self.assertGreater(flares.of("torn", BRUTE)[0], flares.SHIP_STRENGTH, "a torn brute's is the brightest of all")
        self.assertEqual(flares.of("player_swallowed"), (flares.SHIP_STRENGTH, flares.FADE))
        self.assertIsNone(flares.of("kill", DRONE))
        self.assertGreater(flares.lasts(flares.TORN_FADE), flares.lasts())
        self.assertEqual(flares.lasts(), flares.LIFE)

    def test_the_world_lights_one_for_each_thing_the_main_hole_takes(self):
        w = sandbox(heat=False)                                  # it keeps them with the rule off too
        self.assertEqual(w.flares, [])
        feed_the_hole(w, BRUTE)
        now = w.time
        w.step(Actions())
        self.assertEqual([e.kind for e in w.events if e.kind == "swallow"], ["swallow"])
        self.assertEqual(w.flares, [(now, flares.STRENGTH[BRUTE], flares.FADE)])
        w.ship.pos[0] = (0.5 * w.swallow_radius, 0.0)            # and the ship's own fall
        w.step(Actions())
        self.assertIn("player_swallowed", [e.kind for e in w.events])
        self.assertEqual(w.flares[-1][1:], (flares.SHIP_STRENGTH, flares.FADE))
        self.assertEqual(len(w.flares), 2)

    def test_a_tear_lights_the_longest(self):
        w = World(seed=4, tuning=Tuning(waves=False, invincible=True, tear=True))
        k = hold(w, DRONE, 3.0 * w.rs)
        w.enemies.strain[k] = tear.HOLD[DRONE]
        now = w.time
        w.step(Actions())
        self.assertIn("torn", [e.kind for e in w.events])
        self.assertEqual(w.flares, [(now, flares.STRENGTH[DRONE] * flares.TORN_GAIN, flares.TORN_FADE)])

    def test_their_light_rises_and_fades_as_the_looks_does(self):
        w = sandbox(heat=False)
        m = moments.Moments()
        feed_the_hole(w, GUNNER)
        w.step(Actions())
        m.feed(w.events, w.time - DT, w)                         # the look, on the world's clock for once
        seen = []
        for _ in range(round(1.5 / DT)):
            w.step(Actions())
            mine = flares.light(w.flares, w.time)
            look = sum(f[2] * moments.flare_life(w.time - f[1], f[3]) for f in m.flares)
            self.assertAlmostEqual(mine, look, places=12)
            self.assertAlmostEqual(m.uniforms(w.time)["uRingFlash"], moments.RING_FLASH * mine, places=12)
            seen.append(mine)
        peak = int(np.argmax(seen))
        self.assertAlmostEqual((peak + 1) * DT, flares.RISE, delta=2 * DT)
        self.assertGreater(seen[peak], 0.9 * flares.STRENGTH[GUNNER])
        self.assertTrue(all(a > b for a, b in zip(seen[peak:], seen[peak + 1:])), "then it only fades")
        self.assertLess(seen[-1], 0.2 * seen[peak])

    def test_lights_add_up_and_old_flares_are_dropped(self):
        w = sandbox(heat=False)
        light_up(w, 1.0, 0.3)
        light_up(w, 2.0, 0.3)
        self.assertAlmostEqual(flares.light(w.flares, w.time), 3.0 * flares.life(0.3))
        light_up(w, 1.0, 0.3, flares.TORN_FADE)
        for _ in range(round((flares.LIFE - 0.25) / DT)):
            w.step(Actions())
        self.assertEqual(len(w.flares), 1, "the swallows' are gone; the torn one's is kept twice as long")
        for _ in range(round(flares.LIFE / DT)):
            w.step(Actions())
        self.assertEqual(w.flares, [])

    def test_the_companions_swallows_and_tears_light_none(self):
        w = World(seed=4, tuning=Tuning(waves=False, invincible=True, tear=True, heat=True, rs=2.5))
        w.companion.on, w.companion.strength = True, 1.0
        second = w.second
        k = w.spawn_enemy(DRONE, 0.0, 0.0)
        w.enemies.pos[k] = (second.x, second.z)                  # in the companion: swallowed
        j = w.spawn_enemy(DRONE, 0.0, 0.0)
        w.enemies.pos[j] = (second.x + 0.6 * tear.reach(DRONE, second.rs, w.gm * second.share), second.z)
        w.enemies.strain[j] = tear.HOLD[DRONE]                   # beside it: torn, by its tide
        w.step(Actions())
        self.assertEqual(sorted(e.kind for e in w.events if e.kind in ("swallow", "torn")), ["swallow", "torn"])
        self.assertEqual(w.swallowed, 2)
        self.assertEqual(w.flares, [], "it has no disk")
        m = moments.Moments()
        m.feed(w.events, 0.0, w)
        self.assertEqual((m.flares, m.meals), ([], []))
        i = w.spawn_enemy(DRONE, 0.0, 0.0)                       # torn beside the main hole: lit
        w.enemies.pos[i] = (0.0, 3.0 * w.rs)
        w.enemies.strain[i] = tear.HOLD[DRONE]
        w.step(Actions())
        self.assertIn("torn", [e.kind for e in w.events])
        self.assertEqual(len(w.flares), 1)

    def test_a_tears_flare_goes_to_the_hole_whose_own_tide_is_the_larger_there(self):
        """Nearer the companion, where a swallow would be the companion's, but the main hole's tide wins."""
        w = World(seed=4, tuning=Tuning(waves=False, invincible=True, tear=True, rs=2.5))
        w.companion.on, w.companion.strength = True, 1.0
        second = w.second
        x, z = 0.52 * second.x, 0.52 * second.z
        self.assertFalse(tear.by_companion(second, x, z, w.rs, w.gm))
        w._flare("torn", x, z, DRONE)
        self.assertEqual(len(w.flares), 1)
        w._flare("swallow", x, z, DRONE)                         # a swallow there would be the companion's
        self.assertEqual(len(w.flares), 1)


class TheHeat(unittest.TestCase):
    def test_it_is_off_by_default_and_acts_only_in_the_campaign(self):
        self.assertFalse(Tuning().heat)
        self.assertFalse(flares.heat_on(Tuning()))
        self.assertTrue(flares.heat_on(Tuning(heat=True)))
        self.assertFalse(flares.heat_on(Tuning(heat=True, campaign=False)))

    def test_it_burns_enemies_within_its_reach_and_none_beyond(self):
        w = sandbox(rs=1.5)
        reach = flares.HEAT_REACH * w.rs
        inside = [hold(w, BRUTE, 0.95 * reach, a) for a in (0.0, 2.0, 4.0)]
        outside = [hold(w, BRUTE, 1.05 * reach, a) for a in (1.0, 3.0, 5.0)]
        w.ship.pos[0] = (0.0, -55.0)
        light_up(w, 2.0, 0.2)
        light = flares.light(w.flares, w.time)
        w.step(Actions())
        hp = enemies.STATS[BRUTE].hp
        for k in inside:
            self.assertAlmostEqual(float(w.enemies.hp[k]), hp - flares.HEAT_RATE * light * DT)
            self.assertEqual(float(w.enemies.flash[k]), flares.HEAT_FLASH - DT)      # it shows, as under the lance
        for k in outside:
            self.assertEqual(float(w.enemies.hp[k]), hp)
        self.assertEqual([e.kind for e in w.events if e.kind in ("hit", "kill")], [], "the heat raises no hit events")

    def test_the_reach_grows_with_the_hole(self):
        for rs in (1.0, 2.5):
            w = sandbox(rs=rs)
            k = hold(w, BRUTE, 0.9 * flares.HEAT_REACH * rs)
            w.ship.pos[0] = (0.0, -55.0)
            light_up(w)
            w.step(Actions())
            self.assertLess(float(w.enemies.hp[k]), enemies.STATS[BRUTE].hp)

    def test_by_the_light_times_the_rate(self):
        w = sandbox()
        k = hold(w, BRUTE, 5.0)
        w.ship.pos[0] = (0.0, -55.0)
        feed_the_hole(w, BRUTE, angle=3.0)
        burned = 0.0
        for _ in range(round(flares.lasts() / DT) + 5):
            before = float(w.enemies.hp[k])
            lit = flares.light([f for f in w.flares if w.time - f[0] < flares.lasts(f[2])], w.time)
            w.enemies.pos[k], w.enemies.vel[k] = (5.0, 0.0), 0.0
            w.step(Actions())
            took = before - float(w.enemies.hp[k])
            self.assertAlmostEqual(took, flares.HEAT_RATE * lit * DT if lit >= flares.HEAT_FLOOR else 0.0, places=12)
            burned += took
        self.assertEqual(w.flares, [])
        whole = flares.HEAT_RATE * flares.STRENGTH[BRUTE] * flares.FADE     # the light's whole sum, near enough
        self.assertGreater(burned, 0.8 * whole)
        self.assertLess(burned, whole)

    def test_under_the_floor_it_burns_nothing(self):
        w = sandbox()
        k = hold(w, DART, 4.0)
        w.ship.pos[0] = (0.0, -55.0)
        light_up(w, 0.9 * flares.HEAT_FLOOR / flares.life(0.2), 0.2)
        w.step(Actions())
        self.assertEqual(float(w.enemies.hp[k]), enemies.STATS[DART].hp)

    def test_the_ship_and_the_bosses_take_none(self):
        w = sandbox(invincible=False)
        w.invulnerable = 0.0
        r = 0.6 * flares.HEAT_REACH * w.rs
        w.ship.pos[0] = (r, 0.0)
        w.ship.vel[0] = gravity.prograde(w.ship.pos[:1])[0] * float(gravity.circular_speed(r, w.rs, w.gm))
        hull = w.hull
        events = []
        for _ in range(60):
            light_up(w, 3.0, 0.2)
            w.step(Actions())
            events += [e.kind for e in w.events]
        self.assertEqual(w.hull, hull)
        self.assertNotIn("player_hit", events)
        self.assertTrue(w.player_alive)
        for kind in (SHADE, GIANT, ORBITER):                     # each boss alone, held inside the reach
            w = sandbox()
            w.ship.pos[0] = (0.0, -55.0)
            at = 0.8 * flares.HEAT_REACH * w.rs
            k = hold(w, kind, at)
            hp = float(w.enemies.hp[k])
            for _ in range(60):
                light_up(w, 3.0, 0.2)
                w.enemies.pos[k] = (at, 0.0)
                w.step(Actions())
                self.assertNotIn("kill", [e.kind for e in w.events])
            self.assertTrue(w.enemies.alive[k])
            self.assertEqual(float(w.enemies.hp[k]), hp, kind)
            self.assertIn(k, w.enemies.live())
            self.assertNotIn(k, flares.heated(w.enemies, w.rs))

    def test_what_it_kills_scores_as_a_kill(self):
        w = sandbox()
        k = hold(w, DART, 4.0)
        w.ship.pos[0] = (0.0, -55.0)
        events = []
        for _ in range(240):
            light_up(w, 2.0, 0.2)
            w.enemies.pos[k], w.enemies.vel[k] = (4.0, 0.0), 0.0
            w.step(Actions())
            events += list(w.events)
            if not w.enemies.alive[k]:
                break
        kills = [e for e in events if e.kind == "kill"]
        self.assertEqual(len(kills), 1)
        self.assertEqual((int(kills[0].value), kills[0].points), (DART, enemies.STATS[DART].score))
        self.assertEqual((w.kills, w.score, w.chain, w.swallowed), (1, enemies.STATS[DART].score, 1, 0))
        self.assertNotIn("hit", [e.kind for e in events])

    def test_luring_one_in_scorches_the_next_ones_behind_it(self):
        w = sandbox()
        w.ship.pos[0] = (0.0, -55.0)
        behind = hold(w, DART, 4.0, 1.0)
        feed_the_hole(w, DRONE)
        events = []
        for _ in range(240):
            if w.enemies.alive[behind]:
                w.enemies.pos[behind], w.enemies.vel[behind] = (4.0 * math.cos(1.0), 4.0 * math.sin(1.0)), 0.0
            w.step(Actions())
            events += [(e.kind, int(e.value)) for e in w.events if e.kind in ("swallow", "kill")]
        self.assertEqual(events, [("swallow", DRONE), ("kill", DART)])

    def test_off_or_in_the_classic_game_the_flares_burn_nothing(self):
        for w in (sandbox(heat=False), sandbox(campaign=False)):
            k = hold(w, DART, 4.0)
            w.ship.pos[0] = (0.0, -55.0)
            for _ in range(30):
                light_up(w, 3.0, 0.2)
                w.enemies.pos[k], w.enemies.vel[k] = (4.0, 0.0), 0.0
                w.step(Actions())
            self.assertTrue(w.enemies.alive[k])
            self.assertEqual(float(w.enemies.hp[k]), enemies.STATS[DART].hp)

    def test_the_flares_join_the_digest_only_while_the_heat_is_on(self):
        on, off = sandbox(), sandbox(heat=False)
        self.assertNotEqual(on.digest(), off.digest())
        before = on.digest(), off.digest()
        for w in (on, off):
            light_up(w)
        self.assertNotEqual(on.digest(), before[0])
        self.assertEqual(off.digest(), before[1], "off, a recorded run's digest can't see them")
        classic, plain = sandbox(campaign=False), sandbox(heat=False, campaign=False)
        light_up(classic)
        self.assertEqual(classic.digest(), plain.digest())


class TheTornFlaresLook(unittest.TestCase):
    def setUp(self):
        self.w = World(seed=4, tuning=Tuning(waves=False))
        self.m = moments.Moments()

    def torn(self, kind: int = DRONE) -> Event:
        return Event("torn", 0.0, 3.0 * self.w.rs, float(kind), 150)

    def test_a_torn_lights_a_flare_and_feeds_the_glow(self):
        self.m.feed([self.torn(BRUTE)], 1.0, self.w)
        strength, fade = flares.of("torn", BRUTE)
        self.assertEqual(self.m.flares, [(math.atan2(3.0 * self.w.rs, 0.0), 1.0, strength, fade)])
        self.assertEqual(self.m.meals, [(1.0, strength)])
        u = self.m.uniforms(1.5, self.w.rs)
        self.assertEqual(u["uFlares[0]"], (math.atan2(3.0 * self.w.rs, 0.0), 0.5, strength, moments.FLARE_RADIUS))
        self.assertAlmostEqual(u["uRingFlash"], moments.RING_FLASH * strength * flares.life(0.5, fade))
        self.assertGreater(u["uDiskFlash"], 0.0)
        self.assertLessEqual(u["uDiskFlash"], moments.FEED_CAP)

    def test_with_no_world_it_still_lights(self):
        self.m.feed([self.torn()], 0.0)
        self.assertEqual(len(self.m.flares), 1)

    def test_the_shader_is_told_how_much_longer_it_lasts(self):
        self.m.feed([Event("swallow", 3.0, 0.0, float(DRONE), 100), self.torn()], 0.0, self.w)
        u = self.m.uniforms(0.5)
        self.assertEqual(u["uFlareLinger[0]"], 0.0, "a swallow's: the shader's own fade, exactly as it was")
        linger = u["uFlareLinger[1]"]
        self.assertEqual(linger, 1.0 / flares.FADE - 1.0 / flares.TORN_FADE)
        for age in (0.1, 0.5, 2.0):                              # the shader's line: a swallow's life times exp(age x linger)
            self.assertAlmostEqual(flares.life(age) * math.exp(age * linger), flares.life(age, flares.TORN_FADE), places=12)
        self.assertEqual({k: v for k, v in moments.quiet().items() if "Linger" in k},
                         {f"uFlareLinger[{i}]": 0.0 for i in range(moments.FLARES)})

    def test_it_outlasts_a_swallows_flare_and_then_goes(self):
        self.m.feed([Event("swallow", 3.0, 0.0, float(DRONE), 100), self.torn()], 0.0, self.w)
        self.m.feed([], moments.FLARE_LIFE + 0.1)
        self.assertEqual([f[3] for f in self.m.flares], [flares.TORN_FADE])
        self.m.feed([], flares.lasts(flares.TORN_FADE) + 0.1)
        self.assertEqual(self.m.flares, [])

    def test_a_flare_kept_without_a_fade_is_a_swallows(self):
        self.m.flares.append((0.3, 0.0, 1.0))                   # as tools/hole_sheet.py stages them
        u = self.m.uniforms(0.5)
        self.assertEqual((u["uFlares[0]"], u["uFlareLinger[0]"]), ((0.3, 0.5, 1.0, moments.FLARE_RADIUS), 0.0))
        self.m.feed([], 0.6)
        self.assertEqual(len(self.m.flares), 1)

    def test_the_overlay_pins_a_torn_flare_for_as_long_as_it_shows(self):
        self.m.feed([self.torn(DRONE)], 0.0, self.w)
        age = 3.0                                                # a swallow's would be long under the pin's floor
        strength, fade = flares.of("torn", DRONE)
        self.assertLess(strength * flares.life(age), overlay.FLARE_SHOWN)
        self.assertGreater(strength * flares.life(age, fade), overlay.FLARE_SHOWN)

        class Frame:
            uniforms = self.m.uniforms(age, self.w.rs)
            world = self.w
            spin = 1.0

        self.assertIsNotNone(overlay._pin_flare(Frame))
        Frame.uniforms = {**Frame.uniforms, "uFlareLinger[0]": 0.0}
        self.assertIsNone(overlay._pin_flare(Frame))


if __name__ == "__main__":
    unittest.main()
