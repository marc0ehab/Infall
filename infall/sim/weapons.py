"""The second weapons: the table they share, and the rules of their charges.

A run has at most one second weapon (World.weapon), taken on a card after its first sector
(upgrades.py), on a button of its own (Actions.weapon). It holds charges, not ammo: a press spends
one, a spent one refills on its own in a few seconds, and each enemy that falls into the hole
takes SWALLOW_REFILL seconds off the wait. With none left the button gives a dry click.

What each weapon does is in its own module: pulse.py (the shove pulse) and lance.py (the
light-path lance). This one holds only what the World, the HUD and the cards all read. Every
number is a proposal the user judges in play. (docs/plans/phase-4.md, step 1)

    weapons.most_charges(PULSE, world.boons)   # 2, or 3 with the pulse's more-charge card
    weapons.refill_time(LANCE, world.boons)    # 10.0 s, or 7.0 with its quicker-charge card
"""
from __future__ import annotations

PULSE = "pulse"       # the shove pulse (pulse.py)
LANCE = "lance"       # the light-path lance (lance.py)
KEYS = (PULSE, LANCE)                    # the order the weapon cards are offered in
NAMES = {PULSE: "PULSE", LANCE: "LANCE"}     # what the HUD's meter calls each

CHARGES = {PULSE: 2, LANCE: 2}           # whole charges a weapon holds, before its more-charge card
REFILL = {PULSE: 8.0, LANCE: 10.0}       # s for one spent charge to come back, before its quicker-charge card
SWALLOW_REFILL = 2.0                     # s each enemy the hole takes cuts from the refill, carried into the next charge


def most_charges(weapon: str, boons) -> int:
    """The most charges this weapon holds in a run with these Boons (upgrades.Boons)."""
    return CHARGES[weapon] + boons.charges


def refill_time(weapon: str, boons) -> float:
    """The seconds one charge of this weapon takes to come back in a run with these Boons."""
    return REFILL[weapon] * boons.refill


def filled(weapon: str, boons, refill: float) -> float:
    """How far the charge now refilling has come, 0 to 1, with `refill` seconds still to go (the
    HUD's meter). 1 when nothing is refilling."""
    whole = refill_time(weapon, boons)
    if refill <= 0.0 or whole <= 0.0:
        return 1.0
    return min(max(1.0 - refill / whole, 0.0), 1.0)
