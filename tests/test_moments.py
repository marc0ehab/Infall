"""Brief happenings for the black-hole shader (render/moments.py): flares where things fall in,
and the ripple when the hole grows."""
from __future__ import annotations

import math
import pathlib
import re
import unittest

from infall.render import moments
from infall.sim import waves
from infall.sim.kinds import ALL_ENEMY_KINDS, BRUTE, DRONE
from infall.sim.tuning import Tuning
from infall.sim.world import EVENT_KINDS, Event, World

SHADER = pathlib.Path(moments.__file__).resolve().parent / "shaders" / "blackhole.frag"


def swallow(x: float, z: float, kind: int = DRONE) -> Event:
    return Event("swallow", x, z, float(kind), 100)


class Flares(unittest.TestCase):
    def test_quiet_has_every_slot_off(self):
        u = moments.quiet()
        for i in range(moments.FLARES):
            self.assertEqual(u[f"uFlares[{i}]"][1], -1.0, "a negative age is the shader's 'none'")
        self.assertEqual(u["uRingFlash"], 0.0)

    def test_a_swallow_lights_the_gas_at_its_angle(self):
        m = moments.Moments()
        m.feed([swallow(0.0, 2.0, BRUTE)], now=10.0)
        angle, age, strength, radius = m.uniforms(10.25)["uFlares[0]"]
        self.assertAlmostEqual(angle, math.atan2(2.0, 0.0))
        self.assertAlmostEqual(age, 0.25)
        self.assertEqual(strength, moments.STRENGTH[BRUTE])
        self.assertEqual(radius, moments.FLARE_RADIUS)
        self.assertEqual(m.uniforms(10.25)["uFlares[1]"][1], -1.0)

    def test_the_ships_fall_is_the_biggest(self):
        m = moments.Moments()
        m.feed([Event("player_swallowed", 3.0, 0.0)], now=0.0)
        self.assertEqual(m.uniforms(0.1)["uFlares[0]"][2], moments.SHIP_STRENGTH)
        self.assertGreater(moments.SHIP_STRENGTH, max(moments.STRENGTH.values()))
        self.assertEqual(set(moments.STRENGTH), set(ALL_ENEMY_KINDS))      # the bosses too

    def test_other_events_light_nothing(self):
        m = moments.Moments()
        m.feed([Event(kind, 1.0, 1.0, 1.0) for kind in EVENT_KINDS
                if kind not in ("swallow", "player_swallowed", "torn")], now=0.0)
        self.assertEqual(m.flares, [])
        self.assertEqual(m.uniforms(0.1), moments.quiet())

    def test_only_the_newest_are_kept_and_old_ones_go(self):
        m = moments.Moments()
        n = moments.FLARES + 3
        m.feed([swallow(math.cos(0.3 * i), math.sin(0.3 * i)) for i in range(n)], now=0.0)
        self.assertEqual(len(m.flares), moments.FLARES)
        self.assertAlmostEqual(m.flares[0][0], 0.3 * (n - moments.FLARES))
        self.assertAlmostEqual(m.flares[-1][0], 0.3 * (n - 1))
        m.feed([], now=moments.FLARE_LIFE + 0.1)
        self.assertEqual(m.flares, [])

    def test_the_ring_flashes_and_settles(self):
        m = moments.Moments()
        m.feed([swallow(1.0, 0.0)], now=0.0)
        self.assertGreater(m.uniforms(moments.FLARE_RISE)["uRingFlash"], 0.3)
        self.assertLess(m.uniforms(5.0)["uRingFlash"], 0.01)

    def test_a_flare_rises_fast_and_fades_slowly(self):
        life = moments.flare_life
        self.assertEqual(life(-1.0), 0.0)
        self.assertEqual(life(0.0), 0.0)
        self.assertGreater(life(moments.FLARE_RISE), 0.9)
        self.assertLess(life(2.0), life(1.0))
        self.assertLess(life(moments.FLARE_LIFE), 0.01)

    def test_a_reset_forgets_them(self):
        m = moments.Moments()
        m.feed([swallow(1.0, 1.0)], now=0.0)
        m.reset()
        self.assertEqual(m.uniforms(0.1), moments.quiet())


class TheRipple(unittest.TestCase):
    def setUp(self):
        self.world = World(seed=0)
        self.m = moments.Moments()

    def clear(self, wave: int, now: float = 0.0, world: World | None = None) -> None:
        self.m.feed([Event("wave_clear", 0.0, 0.0, float(wave), 500)], now, world or self.world)

    def test_it_starts_with_the_hole_grows_sound(self):
        from infall.audio.cues import RULES
        self.assertEqual(moments.RIPPLE_DELAY, RULES["hole_grows"].delay)
        self.clear(1, now=5.0)
        self.assertEqual(self.m.uniforms(5.0 + moments.RIPPLE_DELAY - 0.01)["uRipple"], moments.quiet()["uRipple"])

    def test_it_spreads_out_and_flares_the_disk(self):
        self.clear(1)
        age = 0.5
        u = self.m.uniforms(moments.RIPPLE_DELAY + age, rs=2.0)
        radius, strength, width = u["uRipple"]
        self.assertAlmostEqual(radius, moments.RIPPLE_SPEED * age / 2.0, msg="measured in r_s")
        self.assertAlmostEqual(width, moments.RIPPLE_WIDTH / 2.0)
        self.assertGreater(strength, 0.5)
        self.assertGreater(u["uDiskFlash"], 0.3)
        self.assertGreater(u["uRingFlash"], 0.5)

    def test_it_ends(self):
        self.clear(1)
        u = self.m.uniforms(moments.RIPPLE_DELAY + moments.RIPPLE_LIFE + 0.1)
        self.assertEqual(u["uRipple"], moments.quiet()["uRipple"])
        self.assertEqual(u["uDiskFlash"], 0.0)

    def test_it_fades_to_nothing_before_it_ends(self):
        """The disk's and the ring's flash ease off over the ripple's last second instead of
        dropping in one frame (they were still 7% and 13% up when it ended)."""
        frame = 1.0 / 60.0
        last = moments.RIPPLE_LIFE - frame
        self.clear(1)
        u = self.m.uniforms(moments.RIPPLE_DELAY + last)
        self.assertLess(u["uDiskFlash"], 1e-3)
        self.assertLess(u["uRingFlash"], 1e-3)
        # From the flash's peak to past the end, 60 frames a second: no frame changes it more than
        # the fade's own steepest step, just after the peak (the end used to drop 12 times that).
        peak = moments.ripple_strength(moments.RIPPLE_RISE)
        scale = {"uDiskFlash": moments.DISK_FLASH, "uRingFlash": moments.GROW_RING_FLASH}
        seen: dict[str, list[float]] = {name: [] for name in scale}
        age = moments.RIPPLE_RISE
        while age < moments.RIPPLE_LIFE + 0.1:
            u = self.m.uniforms(moments.RIPPLE_DELAY + age)
            for name in scale:
                seen[name].append(u[name])
            age += frame
        for name, values in seen.items():
            steepest = scale[name] * peak / moments.RIPPLE_FADE * frame
            biggest = max(abs(b - a) for a, b in zip(values, values[1:]))
            self.assertLess(biggest, 1.01 * steepest, f"{name} changes by {biggest:.4f} in one frame")

    def test_before_its_last_second_it_is_unchanged(self):
        """The ease-off multiplies by exactly 1 until the last RIPPLE_END, so the pictures that
        hole_sheet and check_brightness take (0.3 to 2.5 s in) are as they were."""
        age = 0.0
        while age <= moments.RIPPLE_LIFE - moments.RIPPLE_END:
            self.assertEqual(moments.ripple_strength(age),
                             moments._rise_and_fade(age, moments.RIPPLE_RISE, moments.RIPPLE_FADE))
            age += 0.01

    def test_only_when_the_hole_grows(self):
        capped = next(w for w in range(1, 100) if not waves.grows_after(w))
        self.assertTrue(waves.grows_after(1))
        self.clear(capped)
        self.assertIsNone(self.m.ripple_born, "the hole has stopped growing")
        self.clear(1, world=World(seed=0, tuning=Tuning(waves=False)))
        self.assertIsNone(self.m.ripple_born, "no waves, no growth")
        self.m.feed([Event("wave_clear", 0.0, 0.0, 1.0, 500)], 0.0)
        self.assertIsNone(self.m.ripple_born, "without the world it can't tell")


class TheShaderAgrees(unittest.TestCase):
    """The shader repeats a few of these numbers; they must not drift apart."""

    def setUp(self):
        self.text = SHADER.read_text(encoding="utf-8")

    def test_the_number_of_flares(self):
        self.assertIn(f"const int FLARES = {moments.FLARES};", self.text)

    def test_the_flares_life(self):
        found = re.search(r"smoothstep\(0\.0, ([\d.]+), f\.y\) \* exp\(-f\.y / ([\d.]+)\)", self.text)
        self.assertIsNotNone(found, "flareGlow()'s life line")
        self.assertEqual((float(found.group(1)), float(found.group(2))), (moments.FLARE_RISE, moments.FLARE_FADE))


if __name__ == "__main__":
    unittest.main()
