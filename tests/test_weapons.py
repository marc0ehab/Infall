"""Checks the second weapons' seams (phase 4, step 1a): the button, the charges and their refill, the
weapon pick and the cards after it, that a run without a weapon is what it was, the stand-in pulse
and lance, the event and its cues, the input, the meter, and the autopilot's use of them.

Run from the project folder:
    .venv\\Scripts\\python.exe -m unittest tests.test_weapons -v
"""
import contextlib
import dataclasses
import io
import math
import pathlib
import sys
import types
import unittest
from unittest import mock

import glfw
import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from infall import app, screens  # noqa: E402
from infall.audio import cues, synth, takes  # noqa: E402
from infall.input import bindings, devices  # noqa: E402
from infall.render import scene  # noqa: E402
from infall.render import weapons as weapon_rows  # noqa: E402
from infall.sim import autopilot as pilot  # noqa: E402
from infall.sim import beam, bosses, enemies, lance, pulse, sectors, upgrades, weapons  # noqa: E402
from infall.sim.actions import Actions  # noqa: E402
from infall.sim.autopilot import autopilot  # noqa: E402
from infall.sim.kinds import (BRUTE, DRONE, ORBITER, ROCK_BIG, ROCK_SMALL, SHADE, SLUG, WEAPON_CHARGED,  # noqa: E402
                              WEAPON_EMPTY, WEAPON_LANCE, WEAPON_PULSE)
from infall.sim.tuning import DT, Tuning  # noqa: E402
from infall.sim.world import EVENT_KINDS, Event, World  # noqa: E402

PULSE, LANCE = weapons.PULSE, weapons.LANCE
SIZES = ((1920, 1080), (1680, 1050), (1280, 720), (2560, 1440))

# A campaign, seed 1, on Tuning() (Pilot), flown by the autopilot: World.digest() every 10 game
# seconds (1200 steps) until its first offers, which come at step FIRST_OFFERS. Recorded at b3d64de,
# before the weapons: a run without one must still give exactly these.
FIRST_OFFERS = 8541
BASELINE = (
    "d274b37b8d7d2e88ace9138476f5445c6948f26f",
    "303e1de1585511c930eaeb6d75be5c5579872947",
    "78117d8c4d1cb7923af1bd93317bcf3847843171",
    "fd87afc1668a935ab1ebf84cb17d4eed55497922",
    "7a60b7228db5c6ae452e935d8da5ad648710b427",
    "244373aa67f236bae16116e3187c4522579e5406",
    "fe55c68da83bc73fd35f694c2d5677204bdf3cd5",
)


def armed(weapon: str | None, seed: int = 1, **tuning) -> World:
    """The sandbox (no waves), the ship invincible, starting with this weapon (or none)."""
    return World(seed=seed, tuning=Tuning(waves=False, invincible=True, weapon=weapon, **tuning))


def quick(world: World, until, pick=None, most: int = 200_000) -> list:
    """Step with every enemy removed as it arrives, so the waves clear in seconds, until until(world)
    holds after a step. Returns every step's events."""
    seen = []
    for _ in range(most):
        world.enemies.kill(world.enemies.live())
        world.step(Actions(pick=pick))
        seen.append([(e.kind, e.value) for e in world.events])
        if until(world):
            return seen
    raise AssertionError("it never happened")


def give(world: World, key: str) -> None:
    """Hand the world one card through the pick, as between sectors."""
    world.offers = (key,)
    world.step(Actions(pick=0))


def weapon_events(world: World) -> list[int]:
    return [int(e.value) for e in world.events if e.kind == "weapon"]


def press(world: World, **act) -> list[int]:
    """One step with the weapon's button down, then one with it up. Returns the press's weapon events."""
    world.step(Actions(weapon=True, **act))
    told = weapon_events(world)
    world.step(Actions(**act))
    return told


def fire(world: World) -> list[int]:
    """press, then wait out a live lance, so the next press is a new one and not one while it burns."""
    told = press(world)
    while world.lance_left > 0.0:
        world.step(Actions())
    return told


def put(world: World, kind: int, x: float, z: float) -> int:
    """An enemy at rest at (x, z)."""
    k = world.spawn_enemy(kind, x, z)
    assert k is not None
    world.enemies.pos[k] = (x, z)
    world.enemies.vel[k] = 0.0
    return k


def ship(world: World) -> np.ndarray:
    return world.ship.pos[0].copy()


class Table(unittest.TestCase):
    def test_two_weapons_two_charges_each(self):
        self.assertEqual(weapons.KEYS, ("pulse", "lance"))
        self.assertEqual(upgrades.WEAPONS, weapons.KEYS)
        self.assertEqual(weapons.CHARGES, {PULSE: 2, LANCE: 2})
        self.assertEqual(weapons.REFILL, {PULSE: 8.0, LANCE: 10.0})
        self.assertEqual(weapons.SWALLOW_REFILL, 2.0)

    def test_the_cards_come_after_the_six_and_each_weapon_has_three_improvements(self):
        self.assertEqual(upgrades.CARDS[:6], upgrades.UPGRADES)
        self.assertEqual([c.key for c in upgrades.CARDS[6:8]], list(upgrades.WEAPONS))
        self.assertEqual(len(upgrades.CARDS), 14)
        self.assertEqual(len(upgrades.CARD), 14)                        # keys don't repeat
        for i, card in enumerate(upgrades.CARDS):
            self.assertEqual(upgrades.index_of(card.key), i)
        for weapon in upgrades.WEAPONS:
            self.assertEqual(len(upgrades.IMPROVEMENTS[weapon]), 3)
            self.assertEqual(upgrades.boons_of((weapon,)), upgrades.NONE)        # the card itself changes no Boons

    def test_each_improvement_changes_its_factor(self):
        want = {"pulse_charge": ("charges", 1), "pulse_quick": ("refill", 0.7), "pulse_reach": ("pulse_reach", 1.3),
                "lance_charge": ("charges", 1), "lance_quick": ("refill", 0.7), "lance_power": ("lance_power", 1.5)}
        self.assertEqual(set(want), {c.key for w in upgrades.WEAPONS for c in upgrades.IMPROVEMENTS[w]})
        fields = ("guns", "fire_interval", "knockback", "shot_life", "hull", "boost", "charges", "refill",
                  "pulse_reach", "lance_power")
        for key, (field, value) in want.items():
            b = upgrades.boons_of((key,))
            self.assertAlmostEqual(getattr(b, field), value, msg=key)
            others = [f for f in fields if f != field]
            self.assertEqual([getattr(b, f) for f in others], [getattr(upgrades.NONE, f) for f in others])

    def test_weapon_of(self):
        self.assertIsNone(upgrades.weapon_of(()))
        self.assertIsNone(upgrades.weapon_of(("twin", "rapid")))
        self.assertEqual(upgrades.weapon_of(("twin", "lance", "lance_power")), LANCE)
        self.assertEqual(upgrades.weapon_of(("pulse",)), PULSE)

    def test_the_helpers(self):
        b = upgrades.boons_of(("pulse_charge", "pulse_quick"))
        self.assertEqual(weapons.most_charges(PULSE, upgrades.NONE), 2)
        self.assertEqual(weapons.most_charges(PULSE, b), 3)
        self.assertAlmostEqual(weapons.refill_time(PULSE, b), 5.6)
        self.assertAlmostEqual(weapons.refill_time(LANCE, upgrades.NONE), 10.0)
        self.assertEqual(weapons.filled(PULSE, upgrades.NONE, 0.0), 1.0)         # nothing is refilling
        self.assertAlmostEqual(weapons.filled(PULSE, upgrades.NONE, 2.0), 0.75)
        self.assertAlmostEqual(weapons.filled(LANCE, upgrades.NONE, 10.0), 0.0)


class TheButton(unittest.TestCase):
    def test_a_press_spends_one_charge_and_holding_spends_no_more(self):
        for weapon, fired in ((PULSE, WEAPON_PULSE), (LANCE, WEAPON_LANCE)):
            w = armed(weapon)
            self.assertEqual((w.weapon, w.charges, w.refill, w.weapon_held), (weapon, 2, 0.0, False))
            at = ship(w)
            w.step(Actions(weapon=True))
            told = [e for e in w.events if e.kind == "weapon"]
            self.assertEqual([int(e.value) for e in told], [fired])
            self.assertAlmostEqual(told[0].x, at[0])                    # at the ship, where it was as it fired
            self.assertAlmostEqual(told[0].z, at[1])
            self.assertEqual((w.charges, w.weapon_held), (1, True))
            for _ in range(60):                                         # held: no more
                w.step(Actions(weapon=True))
                self.assertEqual(weapon_events(w), [])
            self.assertEqual(w.charges, 1)
            w.step(Actions())
            self.assertFalse(w.weapon_held)
            w.step(Actions(weapon=True))                                # let go and pressed again: the second
            self.assertEqual((weapon_events(w), w.charges), ([fired], 0))

    def test_a_press_with_none_ready_clicks_dry(self):
        for weapon in weapons.KEYS:
            w = armed(weapon)
            fire(w)
            fire(w)
            self.assertEqual(w.charges, 0)
            at = ship(w)
            w.step(Actions(weapon=True))
            told = [e for e in w.events if e.kind == "weapon"]
            self.assertEqual([int(e.value) for e in told], [WEAPON_EMPTY])
            self.assertAlmostEqual(told[0].x, at[0])
            self.assertEqual(w.charges, 0)
            w.step(Actions(weapon=True))                                # held: one click
            self.assertEqual(weapon_events(w), [])

    def test_nothing_with_no_weapon(self):
        w, same = armed(None), armed(None)
        for _ in range(5):
            w.step(Actions(weapon=True))
            same.step(Actions())
            self.assertEqual([e.kind for e in w.events], [e.kind for e in same.events])
            w.step(Actions())
            same.step(Actions())
        self.assertEqual((w.weapon, w.charges, w.refill, w.lance_left, w.pulse_at), (None, 0, 0.0, 0.0, None))
        self.assertEqual(len(w.lance_points), 0)
        self.assertEqual(w.digest(), same.digest())                     # the button alone changes nothing kept

    def test_nothing_while_the_ship_is_gone(self):
        for weapon in weapons.KEYS:
            w = World(seed=1, tuning=Tuning(waves=False, weapon=weapon))
            w._player_dies("player_died")
            self.assertFalse(w.player_alive)
            self.assertFalse(w.game_over)
            w.step(Actions(weapon=True))
            self.assertEqual((weapon_events(w), w.charges, w.lance_left, w.pulse_at), ([], 2, 0.0, None))
            self.assertTrue(w.weapon_held)
            quick(w, lambda w: w.player_alive, most=2000)               # the button is up when the new ship comes
            w.step(Actions(weapon=True))
            self.assertEqual(len(weapon_events(w)), 1)
            self.assertEqual(w.charges, 1)

    def test_a_button_held_as_the_new_ship_comes_is_not_a_press(self):
        w = World(seed=1, tuning=Tuning(waves=False, weapon=PULSE))
        w._player_dies("player_died")
        for _ in range(2000):
            w.step(Actions(weapon=True))
            self.assertEqual(weapon_events(w), [])
            if w.player_alive:
                break
        self.assertTrue(w.player_alive)
        self.assertEqual(w.charges, 2)

    def test_nothing_after_the_run_ends(self):
        for weapon in weapons.KEYS:
            w = armed(weapon)
            press(w)
            left = w.refill
            w.game_over = True
            for _ in range(20):
                self.assertEqual(press(w), [])
            self.assertEqual((w.charges, w.refill), (1, left))          # nor does the refill run on
            self.assertEqual((w.lance_left > 0.0, len(w.lance_points)), (False, 0))
            for _ in range(4):                                          # nor do the enemies the hole takes
                put(w, DRONE, 0.3, 0.0)                                 # behind the game-over screen hurry it
            w.step(Actions())
            self.assertEqual(w.swallowed, 4)
            self.assertEqual((weapon_events(w), w.charges, w.refill, w.charged_at), ([], 1, left, None))

    def test_a_press_while_the_lance_burns_does_nothing(self):
        w = armed(LANCE)
        w.step(Actions(weapon=True))
        for _ in range(11):
            w.step(Actions())
        left = w.lance_left
        self.assertGreater(left, 0.0)
        w.step(Actions(weapon=True))                                    # pressed again 0.1 s in
        self.assertEqual((weapon_events(w), w.charges), ([], 1))        # no charge spent, and no new lance
        self.assertAlmostEqual(w.lance_left, left - DT)
        while w.lance_left > 0.0:
            w.step(Actions())
        w.step(Actions(weapon=True))                                    # burned out: now a press fires
        self.assertEqual((weapon_events(w), w.charges), ([WEAPON_LANCE], 0))
        w.step(Actions())
        w.step(Actions(weapon=True))                                    # none left, but it still burns: no
        self.assertEqual((weapon_events(w), w.empty_at), ([], None))    # dry click either

    def test_the_lance_ends_with_the_ship(self):
        w = World(seed=1, tuning=Tuning(waves=False, weapon=LANCE))
        w.step(Actions(weapon=True, aim=(1.0, 0.0)))
        self.assertGreater(w.lance_left, 0.0)
        self.assertGreater(len(w.lance_points), 2)                      # the true path has more than the stand-in's 2
        w._player_dies("player_died")
        w.step(Actions())
        self.assertEqual((w.lance_left, len(w.lance_points), w.lance_status), (0.0, 0, ""))


class TheRefill(unittest.TestCase):
    def steps_until_charged(self, w: World, most: int = 5000) -> int:
        for n in range(1, most):
            w.step(Actions())
            if WEAPON_CHARGED in weapon_events(w):
                return n
        raise AssertionError("no charge came back")

    def test_a_charge_comes_back_after_its_refill_time(self):
        for weapon, seconds in ((PULSE, 8.0), (LANCE, 10.0)):
            w = armed(weapon)
            w.step(Actions(weapon=True))
            self.assertAlmostEqual(w.refill, seconds)
            self.assertEqual(self.steps_until_charged(w), round(seconds / DT))
            self.assertEqual((w.charges, w.refill), (2, 0.0))           # full: nothing is refilling
            for _ in range(200):
                w.step(Actions())
                self.assertEqual(weapon_events(w), [])
            self.assertEqual((w.charges, w.refill), (2, 0.0))

    def test_the_charged_event_is_at_the_ship(self):
        w = armed(PULSE)
        w.step(Actions(weapon=True))
        for _ in range(round(8.0 / DT)):
            at = ship(w)
            w.step(Actions(move=(1.0, 0.0)))
        told = [e for e in w.events if e.kind == "weapon"]
        self.assertEqual([int(e.value) for e in told], [WEAPON_CHARGED])
        self.assertAlmostEqual(told[0].x, at[0])
        self.assertAlmostEqual(told[0].z, at[1])

    def test_the_second_charge_fills_after_the_first(self):
        w = armed(PULSE)
        w.step(Actions(weapon=True))
        for _ in range(100):
            w.step(Actions())
        left = w.refill
        w.step(Actions(weapon=True))                                    # the second, while the first refills
        self.assertEqual(w.charges, 0)
        self.assertAlmostEqual(w.refill, left - DT)                     # the refill runs on, not from the start
        self.assertEqual(self.steps_until_charged(w), round(8.0 / DT) - 101)
        self.assertEqual(w.charges, 1)
        self.assertAlmostEqual(w.refill, 8.0, delta=1e-6)               # and the next one starts
        self.assertEqual(self.steps_until_charged(w), round(8.0 / DT))
        self.assertEqual((w.charges, w.refill), (2, 0.0))

    def test_the_quicker_charge(self):
        for weapon, seconds in ((PULSE, 8.0), (LANCE, 10.0)):
            w = armed(weapon)
            give(w, f"{weapon}_quick")
            self.assertEqual(w.taken, [weapon, f"{weapon}_quick"])
            w.step(Actions(weapon=True))
            self.assertAlmostEqual(w.refill, 0.7 * seconds)
            self.assertEqual(self.steps_until_charged(w), round(0.7 * seconds / DT))

    def test_the_quicker_charge_shortens_a_refill_already_running(self):
        w = armed(PULSE)
        w.step(Actions(weapon=True))
        give(w, "pulse_quick")
        self.assertAlmostEqual(w.refill, 5.6 - DT)                      # the new whole, less the pick's own step
        w = armed(PULSE)
        w.step(Actions(weapon=True))
        for _ in range(600):                                            # 5 s in: 3 s left, less than the new whole
            w.step(Actions())
        left = w.refill
        give(w, "pulse_quick")
        self.assertAlmostEqual(w.refill, left - DT)

    def test_one_more_charge(self):
        for weapon, seconds in ((PULSE, 8.0), (LANCE, 10.0)):
            w = armed(weapon)
            give(w, f"{weapon}_charge")
            self.assertEqual(weapons.most_charges(weapon, w.boons), 3)
            self.assertEqual(w.charges, 2)                              # the new one has to fill
            self.assertAlmostEqual(w.refill, seconds - DT)              # from the pick's own step
            self.assertEqual(self.steps_until_charged(w), round(seconds / DT) - 1)
            self.assertEqual((w.charges, w.refill), (3, 0.0))
            for want in (2, 1, 0):
                self.assertEqual(len(fire(w)), 1)
                self.assertEqual(w.charges, want)

    def test_each_swallowed_enemy_brings_it_sooner(self):
        w = armed(PULSE)
        w.step(Actions(weapon=True))
        w.step(Actions())
        left = w.refill
        put(w, DRONE, 0.3, 0.0)                                         # inside the hole
        w.step(Actions())
        self.assertIn("swallow", [e.kind for e in w.events])
        self.assertEqual(w.swallowed, 1)
        self.assertAlmostEqual(w.refill, left - DT - weapons.SWALLOW_REFILL)
        self.assertEqual(self.steps_until_charged(w), round((8.0 - weapons.SWALLOW_REFILL) / DT) - 2)

    def test_a_swallow_past_the_end_is_carried_into_the_next_charge(self):
        w = armed(PULSE)
        press(w)
        press(w)
        self.assertEqual(w.charges, 0)
        w.refill = 0.5
        put(w, DRONE, 0.3, 0.0)
        w.step(Actions())
        self.assertEqual(weapon_events(w), [WEAPON_CHARGED])
        self.assertEqual(w.charges, 1)
        self.assertAlmostEqual(w.refill, 8.0 + 0.5 - DT - weapons.SWALLOW_REFILL)
        w.refill = 0.5                                                  # the last charge: nothing to carry into
        put(w, DRONE, 0.3, 0.0)
        w.step(Actions())
        self.assertEqual((weapon_events(w), w.charges, w.refill), ([WEAPON_CHARGED], 2, 0.0))

    def test_a_swallow_with_nothing_spent_or_no_weapon_does_nothing(self):
        for weapon in (PULSE, None):
            w = armed(weapon)
            put(w, DRONE, 0.3, 0.0)
            w.step(Actions())
            self.assertEqual(w.swallowed, 1)
            self.assertEqual((weapon_events(w), w.refill), ([], 0.0))

    def test_several_charges_can_come_back_in_one_step(self):
        for drones, back, refill in ((5, 2, 6.5 - DT), (9, 3, 0.0)):
            w = armed(PULSE)
            give(w, "pulse_charge")                                     # three at most
            w.charges, w.refill = 0, 0.5
            for _ in range(drones):
                put(w, DRONE, 0.3, 0.0)
            w.step(Actions())                                           # 0.5 - DT - 2 s a drone: past two
            self.assertEqual(w.swallowed, drones)                       # whole refills, or all three
            self.assertEqual(weapon_events(w), [WEAPON_CHARGED] * back)
            self.assertEqual(w.charges, back)
            self.assertAlmostEqual(w.refill, refill)

    def test_it_keeps_when_a_charge_came_back_and_when_a_press_found_none(self):
        w = armed(PULSE)
        self.assertEqual((w.charged_at, w.empty_at), (None, None))
        press(w)
        press(w)
        at = w.time
        w.step(Actions(weapon=True))                                    # none ready: the dry click
        self.assertEqual((weapon_events(w), w.empty_at, w.charged_at), ([WEAPON_EMPTY], at, None))
        w.step(Actions())
        self.steps_until_charged(w)
        self.assertAlmostEqual(w.charged_at, w.time - DT)               # the step it came back in
        digest = w.digest()
        w.charged_at = w.empty_at = None
        self.assertEqual(w.digest(), digest)                            # they only time the HUD's flashes
        w.charged_at, w.empty_at = 1.0, 2.0
        w.give_weapon(LANCE)                                            # a new weapon starts with neither
        self.assertEqual((w.charged_at, w.empty_at), (None, None))


class ThePicks(unittest.TestCase):
    def test_the_first_pick_offers_the_two_weapons_and_draws_nothing(self):
        rng, untouched = np.random.default_rng(7), np.random.default_rng(7)
        for taken in ((), ("twin",), ("twin", "rapid", "heavy", "long", "armour", "afterburner")):
            self.assertEqual(upgrades.offers(rng, taken), ("pulse", "lance"))
        self.assertEqual(rng.bit_generator.state, untouched.bit_generator.state)

    def test_later_picks_come_from_the_six_and_the_weapons_three(self):
        for weapon, other in ((PULSE, LANCE), (LANCE, PULSE)):
            mine = {c.key for c in upgrades.IMPROVEMENTS[weapon]}
            seen = set()
            for seed in range(60):
                got = upgrades.offers(np.random.default_rng(seed), (weapon,))
                self.assertEqual(len(got), 3)
                seen |= set(got)
            self.assertEqual(seen, set(upgrades.BY_KEY) | mine)
            self.assertFalse(seen & ({c.key for c in upgrades.IMPROVEMENTS[other]} | set(upgrades.WEAPONS)))

    def test_taking_a_weapon_card_arms_the_ship(self):
        for n, weapon in enumerate(upgrades.WEAPONS):
            w = World(seed=3)
            quick(w, lambda w: w.offers)
            self.assertEqual(w.offers, ("pulse", "lance"))
            self.assertEqual((w.weapon, w.charges), (None, 0))
            w.step(Actions(pick=n))
            self.assertIn(("upgrade", 6 + n), [(e.kind, int(e.value)) for e in w.events])
            self.assertEqual((w.taken, w.weapon, w.charges, w.refill), ([weapon], weapon, 2, 0.0))
            self.assertEqual(upgrades.weapon_of(w.taken), weapon)
            self.assertEqual(weapon_events(w), [])                      # taking it fires nothing

    def test_the_campaign_gives_a_weapon_and_two_upgrades(self):
        for pick, weapon in ((0, PULSE), (1, LANCE)):
            w = World(seed=3)
            offered = []
            while not w.game_over:
                quick(w, lambda w: w.offers or w.game_over)
                if w.offers:
                    offered.append(w.offers)
                    w.step(Actions(pick=pick))
            self.assertTrue(w.won)
            self.assertEqual(offered[0], upgrades.WEAPONS)
            self.assertEqual([len(o) for o in offered], [2, 3, 3])      # after sectors 1, 2 and 3; sector 4 wins
            self.assertEqual((len(w.taken), w.taken[0]), (3, weapon))
            pool = set(upgrades.BY_KEY) | {c.key for c in upgrades.IMPROVEMENTS[weapon]}
            for cards in offered[1:]:
                self.assertLessEqual(set(cards), pool)
            self.assertLessEqual(set(w.taken[1:]), pool)
            self.assertEqual(len(set(w.taken)), 3)

    def test_endless_has_picks_to_sector_10(self):
        w = World(seed=3, tuning=Tuning(endless=True))
        sizes = {}
        while sectors.number_of(w.director.wave) <= 12:
            quick(w, lambda w: w.offers or sectors.number_of(w.director.wave) > 12)
            if w.offers:
                sizes[sectors.number_of(w.director.wave - 1)] = len(w.offers)
                w.step(Actions(pick=0))
        self.assertEqual(sizes, {1: 2, 2: 3, 3: 3, 4: 3, 5: 3, 6: 3, 7: 3, 8: 3, 9: 2, 10: 1})
        self.assertEqual(len(w.taken), 10)                              # the weapon, the six and its three
        self.assertEqual(set(w.taken), {PULSE} | set(upgrades.BY_KEY) | {c.key for c in upgrades.IMPROVEMENTS[PULSE]})

    def test_tuning_weapon_starts_with_it_and_skips_the_weapon_pick(self):
        for weapon in weapons.KEYS:
            plain = World(seed=3)
            w = World(seed=3, tuning=Tuning(weapon=weapon))
            self.assertEqual((w.weapon, w.charges, w.refill, w.taken), (weapon, 2, 0.0, [weapon]))
            self.assertEqual([e.kind for e in w.events], [e.kind for e in plain.events])     # no event for it
            self.assertEqual(w.rng.bit_generator.state, plain.rng.bit_generator.state)       # and nothing drawn
            self.assertEqual(w.fx_rng.bit_generator.state, plain.fx_rng.bit_generator.state)
            quick(w, lambda w: w.offers)
            self.assertEqual(sectors.number_of(w.director.wave - 1), 1)
            self.assertEqual(len(w.offers), 3)
            self.assertFalse(set(w.offers) & set(upgrades.WEAPONS))

    def test_a_run_that_starts_with_a_weapon_sets_no_best_score(self):
        self.assertTrue(sectors.counts_for_best(Tuning()))
        self.assertTrue(sectors.counts_for_best(Tuning(campaign=False)))
        self.assertTrue(sectors.counts_for_best(Tuning(endless=True)))
        for weapon in weapons.KEYS:
            self.assertFalse(sectors.counts_for_best(Tuning(weapon=weapon)))
            self.assertFalse(sectors.counts_for_best(Tuning(weapon=weapon, campaign=False)))
            self.assertFalse(sectors.counts_for_best(Tuning(weapon=weapon, endless=True)))
        self.assertFalse(sectors.counts_for_best(Tuning(start_sector=2)))        # as before
        self.assertIsNone(Tuning().weapon)

    def test_give_weapon_replaces_the_one_before(self):
        w = armed(PULSE)
        give(w, "pulse_charge")
        give(w, "twin")
        press(w)
        self.assertEqual((w.charges, w.taken), (1, [PULSE, "pulse_charge", "twin"]))
        w.give_weapon(LANCE)
        self.assertEqual(w.taken, ["twin", LANCE])                      # the pulse and its improvement go
        self.assertEqual((w.weapon, w.charges, w.refill, w.boons.charges, w.boons.guns), (LANCE, 2, 0.0, 0, 2))
        self.assertEqual(upgrades.weapon_of(w.taken), w.weapon)
        w.step(Actions(weapon=True, aim=(1.0, 0.0)))
        w.give_weapon(PULSE)                                            # nothing of the lance stays live
        self.assertEqual((w.lance_left, len(w.lance_points), w.charges), (0.0, 0, 2))
        w.give_weapon(PULSE)                                            # the same again: charges full, one card
        self.assertEqual(w.taken, ["twin", PULSE])
        with self.assertRaises(ValueError):
            w.give_weapon("twin")

    def test_a_weapon_card_replaces_a_weapon_the_sandbox_gave(self):
        w = armed(PULSE)
        give(w, "pulse_charge")
        w.offers = (PULSE, LANCE)
        w.step(Actions(pick=1))
        self.assertEqual((w.weapon, w.taken, w.charges), (LANCE, [LANCE], 2))     # the pulse's cards go
        self.assertEqual((upgrades.weapon_of(w.taken), w.boons), (LANCE, upgrades.boons_of([LANCE])))
        w.offers = (PULSE, LANCE)
        w.step(Actions(pick=1))                                         # the one it has: still one card
        self.assertEqual(w.taken, [LANCE])


class NoWeaponNoChange(unittest.TestCase):
    """A run is what it was until a weapon is taken."""

    def test_a_campaign_is_step_for_step_what_it_was_until_its_first_pick(self):
        w = World(seed=1, tuning=Tuning())
        marks = []
        while not w.offers and w.steps < FIRST_OFFERS + 10:
            act = autopilot(w)
            self.assertFalse(act.weapon)
            w.step(act)
            self.assertNotIn("weapon", [e.kind for e in w.events])
            if w.steps % 1200 == 0:
                marks.append(w.digest())
        self.assertEqual(tuple(marks), BASELINE)
        self.assertEqual(w.steps, FIRST_OFFERS)
        self.assertEqual(w.offers, ("pulse", "lance"))                  # they were ("long", "rapid", "twin")
        self.assertEqual((w.score, w.deaths), (22900, 0))
        self.assertEqual((w.weapon, w.taken), (None, []))

    def test_the_digest_holds_the_weapon_only_once_one_is_taken(self):
        a, b = armed(None), armed(None)
        self.assertEqual(a.digest(), b.digest())
        b.weapon_held, b.charges, b.refill, b.lance_left = True, 1, 3.0, 0.2    # no weapon: none of it counts
        self.assertEqual(a.digest(), b.digest())
        a.give_weapon(PULSE)
        b = armed(None)
        self.assertNotEqual(a.digest(), b.digest())
        b.give_weapon(LANCE)
        self.assertNotEqual(a.digest(), b.digest())                     # which weapon
        a, b = armed(PULSE), armed(PULSE)
        self.assertEqual(a.digest(), b.digest())
        for field, value in (("charges", 1), ("refill", 3.0), ("weapon_held", True), ("lance_left", 0.2),
                             ("pulse_at", (0.0, 0.0, 1.5))):
            b = armed(PULSE)
            setattr(b, field, value)
            self.assertNotEqual(a.digest(), b.digest(), field)

    def test_runs_with_a_weapon_repeat(self):
        def run(weapon):
            w = World(seed=5, tuning=Tuning(weapon=weapon, invincible=True))
            fired = 0
            for _ in range(int(60.0 / DT)):
                w.step(autopilot(w))
                fired += len(weapon_events(w))
            return w.digest(), fired

        for weapon in weapons.KEYS:
            self.assertEqual(run(weapon), run(weapon))
        self.assertNotEqual(run(PULSE)[0], run(LANCE)[0])


class ThePulse(unittest.TestCase):
    def test_it_shoves_enemies_away_harder_close_in_and_does_no_damage(self):
        w = armed(PULSE)
        at = ship(w)
        near, far, out = (put(w, DRONE, at[0] + d, at[1]) for d in (3.0, 7.0, pulse.REACH + 1.0))
        up = put(w, BRUTE, at[0], at[1] - 4.0)
        hp = w.enemies.hp.copy()
        told = []
        pulse.burst(at, pulse.reach(w.boons), w.enemies, w.rocks, w.bullets, told)
        self.assertEqual(told, [])
        v = w.enemies.vel
        self.assertGreater(v[near, 0], v[far, 0])
        self.assertGreater(v[far, 0], 0.0)
        self.assertAlmostEqual(v[near, 1], 0.0)                         # straight away from the ship
        np.testing.assert_array_equal(v[out], (0.0, 0.0))               # past the reach: nothing
        self.assertLess(v[up, 1], 0.0)
        self.assertAlmostEqual(v[up, 0], 0.0)
        self.assertAlmostEqual(float(v[near, 0]), pulse.PUSH * (1 - 3.0 / pulse.REACH) * enemies.STATS[DRONE].knockback)
        self.assertAlmostEqual(float(v[up, 1]), -pulse.PUSH * (1 - 4.0 / pulse.REACH) * enemies.STATS[BRUTE].knockback)
        np.testing.assert_array_equal(w.enemies.hp, hp)

    def test_a_press_bursts_at_the_ship(self):
        w = armed(PULSE)
        at = ship(w)
        k = put(w, BRUTE, at[0] + 4.0, at[1])
        hp = float(w.enemies.hp[k])
        time = w.time
        w.step(Actions(weapon=True))
        self.assertEqual(weapon_events(w), [WEAPON_PULSE])
        self.assertGreater(w.enemies.vel[k, 0], 0.5)
        self.assertEqual(float(w.enemies.hp[k]), hp)
        self.assertNotIn("hit", [e.kind for e in w.events])
        self.assertAlmostEqual(w.pulse_at[0], at[0])
        self.assertAlmostEqual(w.pulse_at[1], at[1])
        self.assertAlmostEqual(w.pulse_at[2], time)
        self.assertEqual(w.lance_left, 0.0)

    def test_it_shoves_rocks_big_ones_less(self):
        w = armed(PULSE)
        at = ship(w)
        w.rocks.kill(w.rocks.live())
        w.rocks.spawn(1, pos=(at[0] + 4.0, at[1]), vel=(0.0, 0.0), radius=1.7, hp=3.0, kind=ROCK_BIG)
        w.rocks.spawn(1, pos=(at[0] - 4.0, at[1]), vel=(0.0, 0.0), radius=0.6, hp=1.0, kind=ROCK_SMALL)
        w.rocks.spawn(1, pos=(at[0], at[1] + 2.0), vel=(0.0, 0.0), radius=0.6, hp=1.0, kind=ROCK_SMALL)
        w.rocks.spawn(1, pos=(at[0], at[1] - pulse.REACH - 2.0), vel=(0.0, 0.0), radius=0.6, hp=1.0, kind=ROCK_SMALL)
        big, small, close, out = w.rocks.live()
        hp = w.rocks.hp.copy()
        pulse.burst(at, pulse.reach(w.boons), w.enemies, w.rocks, w.bullets, [])
        v = w.rocks.vel
        self.assertGreater(v[big, 0], 0.0)
        self.assertLess(v[small, 0], 0.0)
        self.assertGreater(abs(v[small, 0]), 2.0 * abs(v[big, 0]))      # the same distance: the big one barely moves
        self.assertGreater(v[close, 1], abs(v[small, 0]))               # closer in: harder
        np.testing.assert_array_equal(v[out], (0.0, 0.0))
        np.testing.assert_array_equal(w.rocks.hp, hp)
        self.assertEqual(w.rocks.count(), 4)

    def test_it_wipes_out_the_slugs_inside_its_reach(self):
        w = armed(PULSE)
        at = ship(w)
        w.bullets.spawn(1, pos=(at[0] + 5.0, at[1]), vel=(0.0, 0.0), radius=0.45, life=4.0, kind=SLUG)
        w.bullets.spawn(1, pos=(at[0], at[1] - 8.0), vel=(0.0, 0.0), radius=0.45, life=4.0, kind=SLUG)
        w.bullets.spawn(1, pos=(at[0] - pulse.REACH - 3.0, at[1]), vel=(0.0, 0.0), radius=0.45, life=4.0, kind=SLUG)
        outside = int(w.bullets.live()[-1])
        w.step(Actions(weapon=True))
        self.assertEqual(w.bullets.live().tolist(), [outside])

    def test_the_wider_pulse_reaches_farther(self):
        self.assertAlmostEqual(pulse.reach(upgrades.NONE), pulse.REACH)
        w = armed(PULSE)
        at = ship(w)
        k = put(w, DRONE, at[0] + pulse.REACH + 1.0, at[1])
        pulse.burst(at, pulse.reach(w.boons), w.enemies, w.rocks, w.bullets, [])
        self.assertEqual(float(w.enemies.vel[k, 0]), 0.0)
        give(w, "pulse_reach")
        self.assertAlmostEqual(pulse.reach(w.boons), 1.3 * pulse.REACH)
        at = ship(w)
        w.enemies.pos[k] = (at[0] + pulse.REACH + 1.0, at[1])
        w.enemies.vel[k] = 0.0
        pulse.burst(at, pulse.reach(w.boons), w.enemies, w.rocks, w.bullets, [])
        self.assertGreater(float(w.enemies.vel[k, 0]), 0.0)

    def test_a_boss_moves_only_by_its_own_hook(self):
        for kind in (ORBITER, SHADE):
            w = armed(PULSE)
            at = ship(w)
            k = put(w, kind, at[0] + 4.0, at[1])
            hp = float(w.enemies.hp[k])
            held = float(w.enemies.aux[k, 0])
            pulse.burst(at, pulse.reach(w.boons), w.enemies, w.rocks, w.bullets, [])
            # Its own rule (bosses.shove; the stand-in gave none). Neither takes a plain enemy's shove.
            # The Orbiter's body is not moved: the orbit it holds drops. The Shade's shield is pushed,
            # and this far past its ring only across its radius (tests/test_pulse.py has the rest).
            pos = w.enemies.pos[k]
            across = np.array([-pos[1], pos[0]]) / float(np.hypot(*pos))
            share = bosses.SHADE_PULSE * across[0] * across if kind == SHADE else np.zeros(2)
            shoved = pulse.PUSH * (1 - 4.0 / pulse.REACH)
            np.testing.assert_allclose(w.enemies.vel[k], share * shoved, atol=1e-12)
            self.assertLess(float(np.hypot(*w.enemies.vel[k])), shoved)
            self.assertAlmostEqual(held - float(w.enemies.aux[k, 0]), bosses.ORBITER_PULSE * shoved if kind == ORBITER else 0.0)
            self.assertEqual(float(w.enemies.hp[k]), hp)
            np.testing.assert_allclose(bosses.shove(w.enemies, np.array([k]), np.array([[3.0, 0.0]]), []),
                                       [share * 3.0], atol=1e-12)

            def hook(pool, idx, push, told):
                self.assertEqual(idx.tolist(), [k])
                self.assertGreater(push[0, 0], 0.0)                     # away from the ship, as an enemy's
                self.assertAlmostEqual(push[0, 0], pulse.PUSH * (1 - 4.0 / pulse.REACH), delta=0.2)
                told.append(("shield", 1.0, 2.0, 0.0))
                return np.array([[2.5, -1.0]])

            with mock.patch.object(bosses, "shove", side_effect=hook) as called:
                w.step(Actions(weapon=True))
            self.assertEqual(called.call_count, 1)
            self.assertIn(("shield", 1.0, 2.0), [(e.kind, e.x, e.z) for e in w.events])   # World raises what it told


class TheLance(unittest.TestCase):
    # The three tests below pinned the seams' straight stand-in. They now pin the true path (Part B of
    # docs/briefs/weapons.md), and keep what the old ones asserted wherever light's path keeps it: the
    # start, the first piece along the aim, the end on the reach's circle, which aims fall in and which
    # go on. tests/test_lance.py holds the path's own checks (against beam.trace_ray, and the edge).
    def test_the_path_leaves_along_the_aim_bends_to_the_hole_and_ends_at_its_reach(self):
        for pos, aim in (((0.0, 40.0), (1.0, 0.0)), ((-20.0, 15.0), (0.3, 1.0)), ((10.0, 10.0), (1.0, 1.0)),
                         ((0.0, 40.0), (0.0, 5.0))):
            points, status = lance.path(pos, aim, 1.5, 60.0)
            self.assertEqual((points.shape[1], status), (2, lance.ENDS))
            self.assertGreaterEqual(len(points), 2)
            np.testing.assert_array_equal(points[0], pos)
            unit = np.array(aim) / math.hypot(*aim)
            side = np.array([-unit[1], unit[0]])
            along = points[1] - points[0]
            self.assertGreater(float(along @ unit), 0.9999 * float(np.hypot(*along)))        # it leaves along the aim
            self.assertAlmostEqual(float(np.hypot(*points[-1])), 60.0)                # and ends on the reach's circle
            off = (points - points[0]) @ side                           # how far each point is off the aim's line
            hole = -float(np.array(pos) @ side)                         # the hole's side of that line
            if abs(hole) < 1e-9:                                        # straight at the hole or away from it:
                np.testing.assert_allclose(off, 0.0, atol=1e-9)         # nothing bends it
                self.assertGreater(len(points), 2)
            else:
                self.assertTrue((off[1:] * hole > 0.0).all())           # every point bent toward the hole,
                self.assertTrue((np.diff(np.abs(off)) > 0.0).all())     # more the farther it goes,
                self.assertLess(float(np.abs(off).max()), 2.0)          # and a wide aim barely bends
        again, _ = lance.path((0.0, 40.0), (1.0, 0.0), 1.5, 30.0 + 40.0)
        self.assertAlmostEqual(float(np.hypot(*again[-1])), 70.0)

    def test_it_falls_in_inside_the_holes_edge(self):
        for rs in (1.0, 2.5):
            points, status = lance.path((0.0, 40.0), (0.0, -1.0), rs, 60.0)
            self.assertEqual(status, lance.FALLS)
            np.testing.assert_allclose(points[:, 0], 0.0, atol=1e-9)                 # straight down the line to it
            r = np.hypot(points[:, 0], points[:, 1])
            self.assertLess(float(r[-1]), rs)                           # its last point is inside the hole...
            self.assertTrue((r[:-1] >= rs).all())                       # ...and it stops there
            self.assertTrue((np.diff(r) < 0.0).all())
            points, status = lance.path((0.0, 40.0), (0.05, -1.0), rs, 60.0)         # a glancing one falls too
            self.assertEqual(status, lance.FALLS)
            self.assertLess(float(np.hypot(*points[-1])), rs)
            _, status = lance.path((0.0, 40.0), (0.2, -1.0), rs, 60.0)               # and one that clears it goes on
            self.assertEqual(status, lance.ENDS)
            # The edge: the stand-in fell in where its straight line came within B_CRIT r_s. Light from
            # 40 u out falls in when its aim line passes within B_CRIT / sqrt(1 + B_CRIT^2 / r0^3) r_s.
            r0 = 40.0 / rs
            edge = beam.B_CRIT / math.sqrt(1.0 + beam.B_CRIT ** 2 / r0 ** 3) * rs
            for d, want in ((0.99 * edge, lance.FALLS), (1.01 * edge, lance.ENDS)):
                s = d / 40.0
                _, status = lance.path((0.0, 40.0), (s, -math.sqrt(1.0 - s * s)), rs, 60.0)
                self.assertEqual(status, want, (rs, d))
        _, status = lance.path((0.0, 40.0), (0.0, 1.0), 2.5, 60.0)                   # away from the hole
        self.assertEqual(status, lance.ENDS)

    def test_the_companion_bends_it_and_can_take_it(self):
        a = lance.path((0.0, 40.0), (1.0, -0.4), 2.0, 60.0)
        self.assertEqual(a[1], lance.ENDS)
        for none in (None, (20.0, 30.0, 0.0)):                          # away, or not yet eased in: one hole's path
            b = lance.path((0.0, 40.0), (1.0, -0.4), 2.0, 60.0, companion=none)
            np.testing.assert_array_equal(a[0], b[0])
            self.assertEqual(a[1], b[1])
        b = lance.path((0.0, 40.0), (1.0, -0.4), 2.0, 60.0, companion=(20.0, 30.0, 1.0))     # 1.9 u off its line
        self.assertEqual(b[1], lance.FALLS)
        self.assertLess(float(np.hypot(*(b[0][-1] - (20.0, 30.0)))), 1.0)           # into the companion itself
        b = lance.path((0.0, 40.0), (1.0, -0.4), 2.0, 60.0, companion=(30.0, 10.0, 1.0))     # well below its line
        self.assertEqual(b[1], lance.ENDS)
        self.assertLess(float(b[0][-1][1]), float(a[0][-1][1]) - 2.0)   # it leaves bent toward the companion

    def test_crossed(self):
        points = np.array([[0.0, 0.0], [10.0, 0.0], [10.0, 10.0]])
        centres = np.array([[5.0, 0.9], [5.0, 1.2], [11.5, 5.0], [-1.5, 0.0], [10.5, 12.0], [5.0, 5.0]])
        got = lance.crossed(points, centres, np.array([1.0, 1.0, 2.0, 1.0, 2.5, 3.0]))
        self.assertEqual(got.tolist(), [True, False, True, False, True, False])
        self.assertEqual(lance.crossed(points, np.zeros((0, 2)), np.zeros(0)).tolist(), [])
        self.assertEqual(lance.crossed(np.zeros((0, 2)), centres, np.ones(6)).tolist(), [False] * 6)

    def test_it_lasts_its_time_and_follows_the_aim(self):
        w = armed(LANCE)
        w.step(Actions(weapon=True, aim=(1.0, 0.0)))
        self.assertEqual(weapon_events(w), [WEAPON_LANCE])
        self.assertEqual((w.lance_points.shape[1], w.lance_status), (2, lance.ENDS))    # the true path: many pieces
        self.assertGreater(len(w.lance_points), 2)
        along = w.lance_points[1] - w.lance_points[0]                   # its first piece is along the aim (the
        self.assertLess(abs(float(along[1])), 0.01 * float(along[0]))   # stand-in's one straight piece was, exactly)
        self.assertGreater(float((w.lance_points[-1] - w.lance_points[0])[0]), 20.0)
        self.assertAlmostEqual(float(np.hypot(*w.lance_points[-1])), lance.REACH)
        steps = 1
        while w.lance_left > 0.0:
            nose = ship(w)                                              # before the step's move...
            w.step(Actions(aim=(0.0, -1.0), move=(1.0, 0.0)))           # the aim turns to the hole: it follows
            steps += 1
            self.assertEqual(w.lance_status, lance.FALLS)
            along = w.lance_points[1] - w.lance_points[0]
            self.assertLess(abs(float(along[0])), 0.01 * abs(float(along[1])))
            self.assertLess(float(along[1]), 0.0)
            self.assertLess(float(np.hypot(*w.lance_points[-1])), w.rs)                      # into the hole
            self.assertLess(float(np.hypot(*(w.lance_points[0] - nose))), lance.NOSE + 1.0)   # ...from the ship's nose
        self.assertEqual(steps, round(lance.TIME / DT))
        self.assertEqual(w.charges, 1)
        w.step(Actions(aim=(0.0, -1.0)))
        self.assertEqual((len(w.lance_points), w.lance_status), (0, ""))            # over: no path
        self.assertNotIn("weapon", [e.kind for e in w.events])

    def fire_at(self, w: World, k: int, off: float = 15.0) -> list:
        """A whole lance east from the ship with enemy k held on its line. Returns every event."""
        seen = []
        for n in range(round(lance.TIME / DT) + 2):
            if w.enemies.alive[k]:
                w.enemies.pos[k] = w.ship.pos[0] + (off, 0.0)
                w.enemies.vel[k] = 0.0
            w.step(Actions(weapon=n == 0, aim=(1.0, 0.0)))
            seen += [(e.kind, int(e.value), e.points) for e in w.events]
        self.assertEqual(w.lance_left, 0.0)
        return seen

    def test_it_kills_a_drone_and_scores_it_as_a_shots_kill(self):
        w = armed(LANCE)
        k = put(w, DRONE, 0.0, 0.0)
        aside = put(w, DRONE, float(w.ship.pos[0, 0]), float(w.ship.pos[0, 1]) + 12.0)       # not on the line
        seen = self.fire_at(w, k)
        self.assertFalse(w.enemies.alive[k])
        self.assertTrue(w.enemies.alive[aside])
        kills = [e for e in seen if e[0] == "kill"]
        shot = World(seed=1, tuning=Tuning(waves=False, invincible=True))           # the same drone, shot
        j = put(shot, DRONE, 0.0, 0.0)
        shot._kill_enemy(j)
        want = [(e.kind, int(e.value), e.points) for e in shot.events if e.kind == "kill"]
        self.assertEqual(kills, want)
        self.assertGreater(kills[0][2], 0)
        self.assertEqual((w.score, w.kills), (shot.score, 1))
        self.assertNotIn("hit", [e[0] for e in seen])                   # it burns 120 times a second: no hit events

    def test_it_takes_about_half_a_brute(self):
        w = armed(LANCE)
        k = put(w, BRUTE, 0.0, 0.0)
        whole = float(w.enemies.hp[k])
        self.assertEqual(whole, 16.0)
        self.fire_at(w, k)
        self.assertTrue(w.enemies.alive[k])
        self.assertAlmostEqual(float(w.enemies.hp[k]), 0.5 * whole, delta=1.0)
        self.assertAlmostEqual(lance.step_damage(w.boons) * round(lance.TIME / DT), lance.DAMAGE * lance.TIME)

    def test_the_hotter_lance_burns_half_as_hard_again(self):
        w = armed(LANCE)
        give(w, "lance_power")
        self.assertAlmostEqual(lance.step_damage(w.boons), 1.5 * lance.step_damage(upgrades.NONE))
        k = put(w, BRUTE, 0.0, 0.0)
        self.fire_at(w, k)
        self.assertAlmostEqual(float(w.enemies.hp[k]), 16.0 - 1.5 * lance.DAMAGE * lance.TIME, delta=1.0)

    def test_it_hurts_the_shade_only_while_bared_and_never_touches_its_shield(self):
        w, twin = armed(LANCE), armed(LANCE)
        k, j = put(w, SHADE, 0.0, 0.0), put(twin, SHADE, 0.0, 0.0)
        whole = float(w.enemies.hp[k])
        seen = self.fire_at(w, k)
        for n in range(round(lance.TIME / DT) + 2):                     # the twin: held the same, no lance
            twin.enemies.pos[j] = twin.ship.pos[0] + (15.0, 0.0)
            twin.enemies.vel[j] = 0.0
            twin.step(Actions(aim=(1.0, 0.0)))
        self.assertEqual(float(w.enemies.hp[k]), whole)                 # shielded: nothing
        self.assertFalse(bool(bosses.shade_bared(w.enemies, k)))
        self.assertNotIn("shield", [e[0] for e in seen])
        np.testing.assert_array_equal(w.enemies.aux[k], twin.enemies.aux[j])        # its shield is as the twin's
        self.assertEqual(int(w.enemies.state[k]), int(twin.enemies.state[j]))
        bosses.burn(w.enemies, np.array([k]), [])                       # the pulsar's sweep bares it
        self.assertTrue(bool(bosses.shade_bared(w.enemies, k)))
        w.give_weapon(LANCE)
        self.fire_at(w, k)
        # The stand-in took the lance's whole damage off a bared Shade, and check_shade missed its
        # floor with it. Its hull takes bosses.LANCE_SHADE of it now (tests/test_lance.py has the rest).
        self.assertAlmostEqual(whole - float(w.enemies.hp[k]), bosses.LANCE_SHADE * lance.DAMAGE * lance.TIME,
                               delta=0.25)
        self.assertLess(bosses.LANCE_SHADE, 1.0)

    def test_the_bosses_hook(self):
        w = armed(LANCE)
        o, s = put(w, ORBITER, 30.0, 0.0), put(w, SHADE, -30.0, 0.0)
        idx, damage = np.array([o, s]), np.array([0.25, 0.25])
        told = []
        self.assertEqual(bosses.lanced(w.enemies, idx, damage, told).tolist(), [0.25, 0.0])
        bosses.burn(w.enemies, np.array([s]), [])
        self.assertEqual(bosses.lanced(w.enemies, idx, damage, told).tolist(), [0.25, 0.25 * bosses.LANCE_SHADE])
        self.assertEqual((told, damage.tolist()), ([], [0.25, 0.25]))

        def hook(pool, idx, damage, told):
            told.append(("shield", 3.0, 4.0, 1.0))
            return np.zeros(len(idx))

        hp = float(w.enemies.hp[o])
        with mock.patch.object(bosses, "lanced", side_effect=hook) as called:
            w.enemies.pos[o] = w.ship.pos[0] + (15.0, 0.0)
            w.step(Actions(weapon=True, aim=(1.0, 0.0)))
        self.assertEqual(called.call_count, 1)
        self.assertEqual(float(w.enemies.hp[o]), hp)                    # a boss loses what its hook says
        self.assertIn(("shield", 3.0, 4.0), [(e.kind, e.x, e.z) for e in w.events])


class TheEvent(unittest.TestCase):
    def test_weapon_is_the_last_event_kind_but_for_the_tears(self):
        self.assertEqual(EVENT_KINDS[-2:], ("weapon", "torn"))             # step 2's "torn" went after it
        self.assertEqual(EVENT_KINDS.index("weapon"), 23)                   # where it has always been
        self.assertEqual(len(set(EVENT_KINDS)), len(EVENT_KINDS))
        self.assertEqual((WEAPON_PULSE, WEAPON_LANCE, WEAPON_CHARGED, WEAPON_EMPTY), (0, 1, 2, 3))

    def test_every_value_has_a_cue_with_a_rule_and_a_sound_in_each_take(self):
        names = [cues.cue_for(Event("weapon", 0.0, 0.0, v)) for v in (WEAPON_PULSE, WEAPON_LANCE, WEAPON_CHARGED,
                                                                      WEAPON_EMPTY)]
        self.assertEqual(names, ["weapon_pulse", "weapon_lance", "weapon_charged", "weapon_empty"])
        for name in names:
            self.assertIn(name, cues.RULES)
            self.assertIn(name, synth.CUES)
            self.assertIn(name, takes.TAKES["B"])
            self.assertTrue(cues.RULES[name].centred)                   # all four happen at the ship
        self.assertIn(cues.EVENT_CUES["weapon"], names)

    def test_take_b_gives_the_four_voices_of_their_own_and_take_a_keeps_the_stand_ins(self):
        from infall.audio import voices
        stand_ins = {"weapon_pulse": "kill_small", "weapon_lance": "spawn", "weapon_charged": "select",
                     "weapon_empty": "pause"}
        self.assertEqual(set(stand_ins), set(cues.PHASE_CUES["weapon"].values()))
        self.assertFalse(hasattr(takes, "WEAPON_STAND_INS"))                    # nothing lays the stand-ins over them
        for name, stand_in in stand_ins.items():
            self.assertIs(synth.CUES[name].make, synth.CUES[stand_in].make)
            self.assertIs(takes.TAKES["B"][name], voices.EVENT_VOICES[name])
            self.assertIsNot(takes.TAKES["B"][name], takes.TAKES["B"][stand_in])

    def test_the_look_draws_only_what_is_live(self):
        w = armed(LANCE)
        none = len(scene.build(w, 1.0, w.time))
        self.assertEqual(len(weapon_rows.rows(w, 1.0, w.time)), 0)
        w.step(Actions(weapon=True, aim=(1.0, 0.0)))
        self.assertGreater(len(weapon_rows.rows(w, 1.0, w.time)), 0)
        self.assertGreater(len(scene.build(w, 1.0, w.time)), none)
        w = armed(PULSE)
        self.assertEqual(len(weapon_rows.rows(w, 1.0, w.time)), 0)
        w.step(Actions(weapon=True))
        self.assertEqual(len(weapon_rows.rows(w, 1.0, w.time)), 3)                  # the wake, the ring, the flash
        self.assertEqual(len(weapon_rows.rows(w, 1.0, w.time + 0.5 * weapon_rows.RING_TIME)), 2)    # the flash is over
        self.assertEqual(len(weapon_rows.rows(w, 1.0, w.time + weapon_rows.RING_TIME + 0.01)), 0)
        self.assertEqual(len(weapon_rows.rows(w, 1.0, w.pulse_at[2] - 0.01)), 0)    # nor before the burst
        self.assertEqual(len(weapon_rows.rows(armed(None), 1.0, 0.0)), 0)


class FakeGlfw:
    """glfw as devices.py uses it, with nothing pressed but what a test presses."""

    def __init__(self, keys=(), mouse=(), pad_buttons=(), right_trigger=-1.0, pad=False):
        self.keys, self.mouse = set(keys), set(mouse)
        self.pad = None
        if pad or pad_buttons or right_trigger > -1.0:
            buttons = [0] * 15
            for b in pad_buttons:
                buttons[b] = 1
            self.pad = types.SimpleNamespace(buttons=buttons, axes=[0.0, 0.0, 0.0, 0.0, -1.0, right_trigger])

    def __getattr__(self, name):                 # the constants
        return getattr(glfw, name)

    def get_key(self, window, key):
        return glfw.PRESS if key in self.keys else glfw.RELEASE

    def get_mouse_button(self, window, button):
        return glfw.PRESS if button in self.mouse else glfw.RELEASE

    def get_cursor_pos(self, window):
        return (100.0, 100.0)

    def joystick_is_gamepad(self, jid):
        return self.pad is not None and jid == glfw.JOYSTICK_1

    def get_gamepad_state(self, jid):
        return self.pad


def poll(**pressed) -> devices.RawInput:
    with mock.patch.object(devices, "glfw", FakeGlfw(**pressed)):
        return devices.Devices(None).poll()


class TheInput(unittest.TestCase):
    def test_nothing_pressed(self):
        for raw in (poll(), poll(pad=True)):
            self.assertEqual((raw.weapon, raw.fire, raw.button, raw.click), (False, False, False, False))
        self.assertFalse(devices.RawInput().weapon)
        self.assertFalse(Actions().weapon)

    def test_e_and_the_right_mouse_button_press_it_and_fire_nothing(self):
        for raw in (poll(keys=[glfw.KEY_E]), poll(mouse=[glfw.MOUSE_BUTTON_RIGHT])):
            self.assertTrue(raw.weapon)
            self.assertEqual((raw.fire, raw.button, raw.click, raw.gamepad), (False, False, False, False))

    def test_the_right_bumper_presses_it_and_no_longer_fires(self):
        raw = poll(pad_buttons=[glfw.GAMEPAD_BUTTON_RIGHT_BUMPER])
        self.assertTrue(raw.weapon)
        self.assertEqual((raw.fire, raw.button), (False, False))        # it used to repeat the trigger's fire
        self.assertTrue(raw.gamepad)

    def test_the_trigger_and_the_other_fire_buttons_still_fire_and_press_no_weapon(self):
        for raw in (poll(right_trigger=0.5), poll(keys=[glfw.KEY_SPACE]), poll(mouse=[glfw.MOUSE_BUTTON_LEFT])):
            self.assertEqual((raw.fire, raw.button, raw.weapon), (True, True, False))
        raw = poll(pad_buttons=[glfw.GAMEPAD_BUTTON_LEFT_BUMPER])
        self.assertEqual((raw.boost, raw.weapon, raw.fire), (True, False, False))

    def test_the_bindings_pass_it_on(self):
        for held in (False, True):
            act = bindings.to_actions(devices.RawInput(weapon=held), (1.0, 0.0), (0.0, -1.0), (0.0, 40.0), None)
            self.assertEqual((act.weapon, act.fire, act.boost), (held, False, False))


def bare_game(**tuning) -> app.Game:
    """A Game without a window or a renderer, in play: enough for on_key."""
    g = object.__new__(app.Game)
    g.window, g.sound, g.settings_path = None, None, None
    g.renderer = types.SimpleNamespace(width=1920, height=1080)
    g.rig = None
    g.tuning = Tuning(**tuning)
    g.world = World(seed=1, tuning=g.tuning)
    g.state = screens.PLAYING
    return g


class TheSandboxKeys(unittest.TestCase):
    def test_8_and_9_arm_the_ship_in_the_sandbox(self):
        g = bare_game(waves=False)
        with contextlib.redirect_stdout(io.StringIO()):
            g.on_key(glfw.KEY_8)
            self.assertEqual((g.world.weapon, g.world.charges), (PULSE, 2))
            g.world.step(Actions(weapon=True))
            g.on_key(glfw.KEY_9)                                        # the other replaces it, its charges full
            self.assertEqual((g.world.weapon, g.world.charges, g.world.taken), (LANCE, 2, [LANCE]))
            g.on_key(glfw.KEY_9)
            self.assertEqual((g.world.weapon, g.world.charges, g.world.taken), (LANCE, 2, [LANCE]))

    def test_they_do_nothing_while_the_waves_are_on(self):
        g = bare_game()
        with contextlib.redirect_stdout(io.StringIO()):
            g.on_key(glfw.KEY_8)
            g.on_key(glfw.KEY_9)
        self.assertEqual((g.world.weapon, g.world.taken), (None, []))

    def test_nor_while_cards_are_on_offer(self):
        g = bare_game(waves=False)
        g.world.offers = (PULSE, LANCE)
        with contextlib.redirect_stdout(io.StringIO()):
            g.on_key(glfw.KEY_8)
            g.on_key(glfw.KEY_9)
        self.assertEqual((g.world.weapon, g.world.taken, g.world.offers), (None, [], (PULSE, LANCE)))


class StubDevices:
    """Input a test sets by hand, for Game.frame to poll."""
    def __init__(self, window):
        self.raw = devices.RawInput()

    def poll(self) -> devices.RawInput:
        return self.raw


def stub_game(**kwargs) -> app.Game:
    """A whole Game in play, with stand-ins for its renderer and its input: no window, no GPU, no sound."""
    renderer = lambda w, h, plane_size=0: types.SimpleNamespace(width=w, height=h, aspect=w / h)   # noqa: E731
    with mock.patch.object(app, "Renderer", renderer), mock.patch.object(app, "Devices", StubDevices):
        return app.Game(None, 1280, 720, start_state=screens.PLAYING, settings_path=None, **kwargs)


def game_frame(g: app.Game, weapon: bool = False) -> list[tuple[str, int]]:
    """One frame with the weapon's button down (or up): the frame's weapon and upgrade events."""
    g.devices.raw = devices.RawInput(weapon=weapon)
    g.frame(1.0 / 60.0, draw=False)
    return [(e.kind, int(e.value)) for e in g.frame_events if e.kind in ("weapon", "upgrade")]


class ThePickGate(unittest.TestCase):
    """Game.frame: a press of the weapon's button on the pick screen is never a shot."""
    def at_the_weapon_pick(self) -> app.Game:
        g = stub_game()
        quick(g.world, lambda w: bool(w.offers))
        for _ in range(600):
            game_frame(g)
            if g.pick_open():
                self.assertEqual(g.world.offers, (PULSE, LANCE))
                return g
        raise AssertionError("the pick screen never opened")

    def test_a_press_on_the_pick_screen_fires_nothing_until_it_is_let_go(self):
        g = self.at_the_weapon_pick()
        self.assertEqual(game_frame(g, True), [])
        g.on_key(glfw.KEY_1)                                            # the pulse, the button still down
        seen = [e for _ in range(30) for e in game_frame(g, True)]
        self.assertEqual(seen, [("upgrade", upgrades.index_of(PULSE))])
        self.assertEqual((g.world.weapon, g.world.charges), (PULSE, 2))
        self.assertEqual(game_frame(g) + game_frame(g, True), [("weapon", WEAPON_PULSE)])

    def test_nor_does_a_press_in_the_frame_its_card_is_taken(self):
        g = self.at_the_weapon_pick()
        g.on_key(glfw.KEY_1)
        self.assertEqual(game_frame(g, True), [("upgrade", upgrades.index_of(PULSE))])
        self.assertEqual(g.world.charges, 2)
        self.assertEqual(game_frame(g) + game_frame(g, True), [("weapon", WEAPON_PULSE)])


def inside(rows: np.ndarray, width: int, height: int) -> bool:
    """Every stroke, with its width, lies inside the image."""
    x, y, r = rows[:, [0, 2]], rows[:, [1, 3]], rows[:, 4:5]
    return bool((x - r >= 0).all() and (x + r <= width).all() and (y - r >= 0).all() and (y + r <= height).all())


class TheScreens(unittest.TestCase):
    def test_the_meter_draws_only_with_a_weapon(self):
        none = armed(None)
        self.assertEqual(screens.weapon_meter(none, 1920, 1080), [])
        plain = screens.play_hud(none, 0, "orbital", 1920, 1080, 0.0)
        for weapon in weapons.KEYS:
            w = armed(weapon)
            meter = screens.cat(screens.weapon_meter(w, 1920, 1080))
            self.assertGreater(len(meter), 0)
            rows = screens.play_hud(w, 0, "orbital", 1920, 1080, 0.0)
            self.assertEqual(len(rows), len(plain) + len(meter))
        b = armed(None)
        b.charges, b.refill = 1, 3.0                                    # no weapon: still nothing
        np.testing.assert_array_equal(screens.play_hud(b, 0, "orbital", 1920, 1080, 0.0), plain)

    def test_the_meter_names_the_weapon_and_shows_a_pip_a_charge(self):
        name_rows = {}
        for weapon in weapons.KEYS:
            w = armed(weapon)
            parts = screens.weapon_meter(w, 1920, 1080)
            self.assertEqual(len(parts), 1 + 2)                         # the name, and two lit pips
            name_rows[weapon] = len(parts[0])
            w.step(Actions(weapon=True))
            for _ in range(round(0.5 * weapons.REFILL[weapon] / DT)):
                w.step(Actions())
            parts = screens.weapon_meter(w, 1920, 1080)
            self.assertEqual(len(parts), 1 + 1 + 2)                     # one lit; one dim with its part come back
            dim, part = parts[2], parts[3]
            self.assertAlmostEqual(float(part[0, 2] - part[0, 0]), 0.5 * float(dim[0, 2] - dim[0, 0]), delta=0.3)
            give(w, f"{weapon}_charge")
            self.assertEqual(len([p for p in screens.weapon_meter(w, 1920, 1080)[1:] if len(p)]), 1 + 2 + 1)
        self.assertEqual(name_rows[PULSE], len(screens.hud.text("PULSE", 0, 0, screens.LABEL, screens.DIM)))
        self.assertEqual(name_rows[LANCE], len(screens.hud.text("LANCE", 0, 0, screens.LABEL, screens.DIM)))

    def test_the_meter_fits_above_the_hull_at_every_size(self):
        for width, height in SIZES:
            for weapon in weapons.KEYS:
                w = armed(weapon)
                give(w, f"{weapon}_charge")
                rows = screens.cat(screens.weapon_meter(w, width, height))
                self.assertTrue(inside(rows, width, height), (width, height))
                s = height / 1080.0
                name = screens.hud.text(weapons.NAMES[weapon], screens.MARGIN * s, 0.0, screens.LABEL * s, screens.DIM)
                pips = screens.MARGIN * s + screens.METER_PIPS * s
                self.assertLess(float((name[:, [0, 2]] + name[:, 4:5]).max()), pips)            # the name clears the pips
                hull_y = height - screens.MARGIN * s - 64 * s
                self.assertLess(float((rows[:, [1, 3]] + rows[:, 4:5]).max()), hull_y - 12 * s)  # and the hull's row

    def test_the_pick_heading(self):
        w = World(seed=3)
        self.assertEqual(screens.pick_heading(w), "CHOOSE AN UPGRADE")
        w.offers = upgrades.WEAPONS
        self.assertEqual(screens.pick_heading(w), "CHOOSE A SECOND WEAPON")
        self.assertEqual(screens.pick_lines(w)[0], "CHOOSE A SECOND WEAPON")
        w.offers = ("twin", "pulse_reach", "armour")
        self.assertEqual(screens.pick_heading(w), "CHOOSE AN UPGRADE")
        self.assertEqual(screens.pick_lines(w)[0], "CHOOSE AN UPGRADE")

    def test_the_pick_hint_names_a_key_for_each_card(self):
        self.assertEqual(screens.pick_hint(2), "1 2 OR CLICK     ARROWS AND ENTER     PAD AND FIRE")    # the weapons
        self.assertEqual(screens.pick_hint(3), "1 2 3 OR CLICK     ARROWS AND ENTER     PAD AND FIRE")
        w = World(seed=3)
        drawn = {}
        for offers in (upgrades.WEAPONS, ("twin", "pulse_reach", "armour")):
            w.offers = offers
            with mock.patch.object(screens, "pick_hint", wraps=screens.pick_hint) as hint:
                screens.pick_hud(w, 0, 1920, 1080, 10.0, 0.0)
            drawn[len(offers)] = [c.args for c in hint.call_args_list]
        self.assertEqual(drawn, {2: [(2,)], 3: [(3,)]})                 # the screen asks for its own count

    def test_the_weapon_pick_and_every_new_card_fit_every_size(self):
        self.assertEqual(set(screens.PICK_ICONS), set(upgrades.CARD))
        w = World(seed=3)
        quick(w, lambda w: w.offers)
        new = [c.key for c in upgrades.CARDS[6:]]
        for width, height in SIZES:
            for offers, taken in ((upgrades.WEAPONS, []), (tuple(new[2:5]), [PULSE]), (tuple(new[5:8]), [LANCE]),
                                  (("twin", "rapid", "heavy"), [LANCE, "lance_charge", "lance_quick", "lance_power"])):
                w.offers, w.taken = offers, list(taken)
                for chosen in range(len(offers)):
                    rows = screens.pick_hud(w, chosen, width, height, 100.0, 0.0)
                    self.assertGreater(len(rows), 0)
                    self.assertTrue(inside(rows, width, height), (width, height, offers))

    def test_the_title_and_the_pause_screen_name_the_button(self):
        self.assertIn("E OR RIGHT CLICK WEAPON", screens.CONTROLS)
        self.assertIn("E OR RIGHT CLICK WEAPON", screens.PAUSE_CONTROLS)
        w = armed(PULSE)
        for width, height in SIZES:
            rows = screens.title_hud(screens.Hangar(), 12345, "orbital", width, height, 0.0)
            self.assertTrue(inside(rows, width, height), (width, height))
            rows = screens.pause_hud(w, 0, "orbital", "north", (50.0, 30.0), width, height, 0.0, "MANTA")
            self.assertTrue(inside(rows, width, height), (width, height))


class ThePilot(unittest.TestCase):
    def test_with_no_weapon_and_none_on_offer_it_is_the_old_pilot(self):
        w = World(seed=2, tuning=Tuning(invincible=True))
        for _ in range(int(30.0 / DT)):
            act = autopilot(w)
            self.assertEqual(act, pilot._fly(w))
            self.assertEqual(autopilot(w, arm=LANCE), act)              # nothing to arm with yet
            self.assertFalse(act.weapon)
            w.step(act)
        w = World(seed=2, tuning=Tuning(invincible=True, start_sector=3))
        self.assertEqual(autopilot(w, 30.0, beam=False, shade=False), pilot._fly(w, 30.0, beam=False, shade=False))
        self.assertEqual(autopilot(w, rocks=False), pilot._fly(w, rocks=False))

    def test_it_takes_the_weapon_it_is_told_to(self):
        w = World(seed=3)
        quick(w, lambda w: w.offers)
        self.assertEqual(w.offers, upgrades.WEAPONS)
        self.assertEqual(autopilot(w).pick, 0)                          # none named: the first, the pulse
        self.assertEqual(autopilot(w, arm=PULSE).pick, 0)
        self.assertEqual(autopilot(w, arm=LANCE).pick, 1)
        w.step(autopilot(w, arm=LANCE))
        self.assertEqual((w.weapon, w.taken), (LANCE, [LANCE]))
        quick(w, lambda w: w.offers)
        self.assertEqual(autopilot(w, arm=LANCE).pick, 0)               # at the later picks, the first card as before
        self.assertEqual(autopilot(w).pick, 0)
        self.assertIsNone(autopilot(World(seed=3), arm=LANCE).pick)

    def test_it_fires_the_pulse_into_a_crowd(self):
        w = armed(PULSE)
        at = ship(w)
        self.assertFalse(autopilot(w).weapon)                           # nothing near
        put(w, DRONE, at[0] + 5.0, at[1])
        put(w, DRONE, at[0] - 5.0, at[1])
        self.assertFalse(autopilot(w).weapon)                           # two: not a crowd
        put(w, DRONE, at[0], at[1] + 5.0)
        self.assertTrue(pulse.wanted(w, Actions()))
        act = autopilot(w)
        self.assertTrue(act.weapon)
        self.assertEqual(dataclass_without_weapon(act), dataclass_without_weapon(pilot._fly(w)))   # flown as before
        w.step(act)
        self.assertEqual((weapon_events(w), w.charges), ([WEAPON_PULSE], 1))
        self.assertFalse(autopilot(w).weapon)                           # it lets go the step after
        w.step(autopilot(w))
        self.assertFalse(w.weapon_held)

    def test_it_fires_the_pulse_at_a_slug_and_at_an_enemy_to_knock_in(self):
        w = armed(PULSE)
        at = ship(w)
        # The slugs fly at the ship now, at a slug's speed: the stand-in pressed for any slug in reach,
        # the pulse for one about to hit (pulse.SLUG_SOON; tests/test_pulse.py has the cases).
        at_ship = w.ship.vel[0] + (-30.0, 0.0)
        w.bullets.spawn(1, pos=(at[0] + pulse.REACH + 3.0, at[1]), vel=at_ship, radius=0.45, life=4.0, kind=SLUG)
        self.assertFalse(autopilot(w).weapon)
        w.bullets.spawn(1, pos=(at[0] + 4.0, at[1] + 6.0), vel=at_ship, radius=0.45, life=4.0, kind=SLUG)
        self.assertFalse(autopilot(w).weapon)                           # in reach, but passing by
        w.bullets.spawn(1, pos=(at[0] + 4.0, at[1]), vel=at_ship, radius=0.45, life=4.0, kind=SLUG)
        self.assertTrue(autopilot(w).weapon)

        # The stand-in pressed for any enemy between the ship and the hole within KNOCK_IN r_s, such as
        # one at rest 5 u from the hole, which falls in by itself. The pulse presses when its shove is
        # what sends the enemy in, so these fly round the hole as the ship does (tests/test_pulse.py
        # plays the cases out).
        def circle(r: float) -> tuple[float, float]:
            return (-math.sqrt(w.gm * r) / (r - w.rs), 0.0)             # the circular speed on the +z axis

        w = armed(PULSE)
        w.ship.pos[0], w.ship.vel[0] = (0.0, 17.0), circle(17.0)
        w.enemies.vel[put(w, DRONE, 0.0, 20.0)] = circle(20.0)          # near, but on the far side from the hole
        self.assertFalse(autopilot(w).weapon)
        w.enemies.vel[put(w, DRONE, 0.0, 14.0)] = circle(14.0)          # between the ship and the hole, close to it
        self.assertLess(14.0, pulse.KNOCK_IN * w.rs)
        self.assertTrue(autopilot(w).weapon)
        self.assertEqual(pulse.reason(w), pulse.KNOCK)
        w = armed(PULSE)
        w.ship.pos[0], w.ship.vel[0] = (0.0, 11.0), circle(11.0)
        put(w, DRONE, 0.0, 5.0)                                         # the stand-in's case: going in by itself
        self.assertFalse(autopilot(w).weapon)

    def test_it_never_presses_without_a_charge_or_two_steps_running(self):
        w = armed(PULSE)
        pressed = []
        for n in range(400):
            at = ship(w)
            w.enemies.kill(w.enemies.live())
            for dx, dz in ((4.0, 0.0), (-4.0, 0.0), (0.0, 4.0), (0.0, -4.0)):
                put(w, DRONE, at[0] + dx, at[1] + dz)
            act = autopilot(w)
            if act.weapon:
                self.assertGreater(w.charges, 0)
                self.assertFalse(w.weapon_held)
                pressed.append(n)
            w.step(act)
            self.assertNotIn(WEAPON_EMPTY, weapon_events(w))
        self.assertEqual(len(pressed), 2)                               # both charges, then it waits for the refill
        self.assertGreaterEqual(pressed[1] - pressed[0], round(pulse.AGAIN / DT))
        self.assertEqual(w.charges, 0)

    def test_it_lets_the_button_go_between_presses(self):
        on, off = True, False
        for weapon, want, left in ((PULSE, [on, off, on, off, off, off], 0),         # then none is left
                                   (LANCE, [on, off, on, off, on, off], 1)):         # the later presses come
            w = armed(weapon)                                                         # while it burns: free
            with mock.patch.dict(pilot.WANTED, {weapon: lambda world, act: True}):     # whatever its test says
                held = []
                for _ in range(6):
                    act = autopilot(w)
                    held.append(act.weapon)
                    w.step(act)
            self.assertEqual((held, w.charges), (want, left))

    def test_it_fires_the_lance_down_a_line_of_enemies(self):
        w = armed(LANCE)
        at = ship(w)
        put(w, DRONE, at[0] + 12.0, at[1])
        act = autopilot(w)
        self.assertFalse(act.weapon)                                    # one: its gun will do
        put(w, DRONE, at[0] + 24.0, at[1])
        act = autopilot(w)
        self.assertTrue(lance.wanted(w, act))
        self.assertTrue(act.weapon)
        w.step(act)
        self.assertEqual(weapon_events(w), [WEAPON_LANCE])
        self.assertFalse(autopilot(w).weapon)                           # let go, and none while one is live
        self.assertFalse(lance.wanted(w, autopilot(w)))
        w3 = armed(LANCE)
        at = ship(w3)
        put(w3, DRONE, at[0] + 12.0, at[1])
        put(w3, DRONE, at[0], at[1] + 12.0)                             # off the line: it doesn't count
        self.assertFalse(autopilot(w3).weapon)
        w2 = armed(LANCE)
        at = ship(w2)
        put(w2, DRONE, at[0] + 12.0, at[1])
        put(w2, DRONE, at[0] - 12.0, at[1])
        self.assertFalse(autopilot(w2).weapon)

    def test_it_fires_the_lance_at_a_bared_shade_only(self):
        w = armed(LANCE)
        at = ship(w)
        k = put(w, SHADE, at[0] + 20.0, at[1])
        act = dataclass_with_aim(autopilot(w), (1.0, 0.0))
        self.assertFalse(lance.wanted(w, act))                          # shielded: light does nothing to it
        self.assertFalse(autopilot(w).weapon)
        bosses.burn(w.enemies, np.array([k]), [])
        self.assertTrue(lance.wanted(w, act))
        act = autopilot(w)                                              # the Shade pilot aims at it bared
        self.assertTrue(act.weapon)
        o = armed(LANCE)
        put(o, ORBITER, float(o.ship.pos[0, 0]) + 20.0, float(o.ship.pos[0, 1]))
        self.assertFalse(lance.wanted(o, dataclass_with_aim(Actions(), (1.0, 0.0))))     # never the Orbiter

    def test_it_never_presses_while_the_ship_is_gone_or_the_run_is_over(self):
        for weapon in weapons.KEYS:
            w = World(seed=1, tuning=Tuning(waves=False, weapon=weapon))
            at = ship(w)
            for dx in (6.0, 12.0, 18.0):
                put(w, DRONE, at[0] + dx, at[1])
            w.bullets.spawn(1, pos=(at[0] + 3.0, at[1] + 3.0), vel=w.ship.vel[0] + (-21.0, -21.0), radius=0.45,
                            life=4.0, kind=SLUG)                        # flying at the ship, about to hit (the pulse's case)
            self.assertTrue(autopilot(w).weapon)
            w.game_over = True
            self.assertFalse(autopilot(w).weapon)
            w.game_over = False
            self.assertTrue(autopilot(w).weapon)
            w._player_dies("player_died")
            self.assertFalse(w.player_alive)
            self.assertFalse(autopilot(w).weapon)


def dataclass_without_weapon(act: Actions) -> Actions:
    return dataclasses.replace(act, weapon=False)


def dataclass_with_aim(act: Actions, aim) -> Actions:
    return dataclasses.replace(act, aim=aim)


if __name__ == "__main__":
    unittest.main()
