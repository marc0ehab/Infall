"""The upgrades: between the campaign's sectors the player picks one of three, and it lasts the run.

Each upgrade changes a factor the World holds for the run (World.boons), never the Tuning: every
run gets a new World on the same Tuning, so a change there would carry into the next run. The
offers come from the world's play generator and the pick arrives through Actions.pick, so a run
still repeats for a seed. (docs/plans/phase-3.md, "Upgrades")

The second weapons come on cards too (phase 4, step 1; weapons.py): the first pick of a run without
a weapon offers the two weapon cards, and the player takes one. Every later pick offers up to three
of the six upgrades and the three improvements of the weapon taken. So the campaign gives the
weapon and two upgrades, and endless has a pick after every sector up to the tenth.

The list and its numbers are proposals the user judges in play. A run can take each card once.
UPGRADES and BY_KEY stay the six upgrades; CARDS and CARD hold every card, the six first, so the
"upgrade" event's value for the six is what it was.

    offers(rng, ())                    # ("pulse", "lance"): the weapon pick, nothing drawn
    offers(rng, ("pulse",))            # e.g. ("long", "pulse_reach", "armour"): three keys, in the order drawn
    boons_of(("twin", "rapid"))        # Boons(guns=2, fire_interval=0.8, ...)
    weapon_of(("lance", "twin"))       # "lance"
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Sequence

import numpy as np

from .weapons import KEYS, LANCE, PULSE


@dataclass(frozen=True)
class Boons:
    """What the upgrades taken so far do, as the World reads it. All at their defaults: none taken."""
    guns: int = 1                 # shots fired side by side
    fire_interval: float = 1.0    # times Tuning.fire_interval
    knockback: float = 1.0        # times each enemy kind's knockback
    shot_life: float = 1.0        # times Tuning.shot_life
    hull: int = 0                 # hull points added to Tuning.hull
    boost: float = 1.0            # times Tuning.boost_thrust
    charges: int = 0              # charges added to the second weapon's (weapons.CHARGES)
    refill: float = 1.0           # times the second weapon's refill time (weapons.REFILL)
    pulse_reach: float = 1.0      # times the shove pulse's reach (pulse.REACH)
    lance_power: float = 1.0      # times the lance's damage (lance.DAMAGE)


NONE = Boons()


@dataclass(frozen=True)
class Upgrade:
    key: str          # never changes meaning: World.taken, the digest, tests and tools name upgrades by it
    name: str         # what the pick screen calls it
    blurb: str        # one short line saying what it does
    effect: tuple     # (Boons field, value) pairs: a float multiplies the field, an int adds to it


UPGRADES: tuple[Upgrade, ...] = (
    Upgrade("twin", "TWIN GUNS", "TWO SHOTS SIDE BY SIDE", (("guns", 1),)),
    Upgrade("rapid", "RAPID FIRE", "FIRE 25% FASTER", (("fire_interval", 0.8),)),
    Upgrade("heavy", "HEAVY SHOTS", "HITS KNOCK ENEMIES TWICE AS FAR", (("knockback", 2.0),)),
    Upgrade("long", "LONG SHOTS", "SHOTS FLY 40% LONGER", (("shot_life", 1.4),)),
    Upgrade("armour", "ARMOUR", "ONE MORE HULL POINT", (("hull", 1),)),
    Upgrade("afterburner", "AFTERBURNER", "BOOST 30% STRONGER", (("boost", 1.3),)),
)
BY_KEY: dict[str, Upgrade] = {u.key: u for u in UPGRADES}
OFFERS = 3                    # how many the player chooses between
TWIN_GAP = 0.45               # u from the aim line to each of the twin guns' shots

# The second weapons (phase 4, step 1). A weapon card's key is its weapon's (weapons.KEYS); it has no
# effect on the Boons: taking it sets World.weapon. Names and blurbs are proposals, each short enough
# for a card at 1280x720.
WEAPONS: tuple[str, ...] = KEYS             # the two weapon keys, in the order their cards are offered
WEAPON_CARDS: tuple[Upgrade, ...] = (
    Upgrade(PULSE, "SHOVE PULSE", "A RING SHOVES ALL NEAR YOU AWAY", ()),
    Upgrade(LANCE, "LIGHT LANCE", "LIGHT THAT BENDS ROUND THE HOLE", ()),
)
# Each weapon's three improvements, offered with the six once that weapon is taken: more charge,
# quicker charge, and one of its own
IMPROVEMENTS: dict[str, tuple[Upgrade, ...]] = {
    PULSE: (
        Upgrade("pulse_charge", "PULSE CELL", "ONE MORE PULSE CHARGE", (("charges", 1),)),
        Upgrade("pulse_quick", "PULSE COILS", "PULSE CHARGES 30% SOONER", (("refill", 0.7),)),
        Upgrade("pulse_reach", "WIDE PULSE", "THE PULSE REACHES 30% FARTHER", (("pulse_reach", 1.3),)),
    ),
    LANCE: (
        Upgrade("lance_charge", "LANCE CELL", "ONE MORE LANCE CHARGE", (("charges", 1),)),
        Upgrade("lance_quick", "LANCE COILS", "LANCE CHARGES 30% SOONER", (("refill", 0.7),)),
        Upgrade("lance_power", "HOT LANCE", "THE LANCE BURNS 50% HARDER", (("lance_power", 1.5),)),
    ),
}
# Every card, the six first: a card's place here is the "upgrade" event's value
CARDS: tuple[Upgrade, ...] = UPGRADES + WEAPON_CARDS + tuple(c for w in WEAPONS for c in IMPROVEMENTS[w])
CARD: dict[str, Upgrade] = {c.key: c for c in CARDS}


def index_of(key: str) -> int:
    """A card's place in CARDS (the "upgrade" event's value): for the six upgrades, their place in
    UPGRADES; the weapon cards and the improvements come after them."""
    return next(i for i, c in enumerate(CARDS) if c.key == key)


def weapon_of(taken: Sequence[str]) -> str | None:
    """The second weapon among these cards (a run takes at most one), or None."""
    return next((key for key in taken if key in WEAPONS), None)


def boons_of(taken: Sequence[str]) -> Boons:
    """The run's Boons after taking these cards, in order. A weapon card changes none of them."""
    b = NONE
    for key in taken:
        for field, v in CARD[key].effect:
            now = getattr(b, field)
            b = replace(b, **{field: now + v if isinstance(v, int) else now * v})
    return b


def offers(rng: np.random.Generator, taken: Sequence[str]) -> tuple[str, ...]:
    """The cards a pick offers a run that has taken these. With no weapon among them: the two
    weapon cards, pulse first, and nothing is drawn from rng. With one: up to OFFERS keys of the six
    upgrades and that weapon's three improvements not taken yet, drawn with rng (the world's play
    generator), in the order drawn; fewer when fewer are left, none once all are taken."""
    weapon = weapon_of(taken)
    if weapon is None:
        return WEAPONS
    left = [c.key for c in UPGRADES + IMPROVEMENTS[weapon] if c.key not in taken]
    if not left:
        return ()
    picks = rng.choice(len(left), size=min(OFFERS, len(left)), replace=False)
    return tuple(left[int(i)] for i in picks)
