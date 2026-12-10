"""The four difficulty levels, and the Tuning each one plays with.

Pilot is the game as it was first tuned: every factor is 1, so a Pilot run is step for step
the same as a run with a plain Tuning(). The others scale Pilot's numbers. The factors live in
Tuning (its "Difficulty" fields), so World, the wave director and the enemies read them like
any other number, and the grey-box could change them live.

    tuning = difficulty.tuning_for(difficulty.VETERAN)              # a fresh Tuning
    tuning = difficulty.tuning_for(difficulty.VETERAN, base_tuning)  # keeps the base's other numbers
"""
from __future__ import annotations

import dataclasses
from dataclasses import dataclass

from .tuning import Tuning


@dataclass(frozen=True)
class Difficulty:
    key: str                # stored in Tuning.difficulty, and the key for best scores
    name: str               # what the screens show
    blurb: str              # the line under the title's menu
    lives: int              # ships, counting the first
    hull: int               # hits each ship takes
    wave_size: float        # x each wave's threat budget, so roughly x the enemies per wave
    group_gap: float        # x the seconds between a wave's groups
    enemy_speed: float      # x the engines and cruise speeds of drones, darts and brutes
    gunner_fire: float      # x how often gunners fire
    slug_speed: float       # x how fast their slugs fly
    hole_growth: float      # x how much the hole grows from one wave to the next (the cap stays)
    score: float            # x every score, and x the points between extra ships


# Every number that sets the levels. Pilot must stay all ones (tests check it).
CADET = Difficulty("cadet", "CADET", "5 ships, 4 hull. Fewer, slower enemies. Score ×0.5",
                   lives=5, hull=4, wave_size=0.7, group_gap=1.3, enemy_speed=0.85, gunner_fire=0.6,
                   slug_speed=0.85, hole_growth=0.5, score=0.5)
PILOT = Difficulty("pilot", "PILOT", "3 ships, 3 hull. The game as designed. Score ×1",
                   lives=3, hull=3, wave_size=1.0, group_gap=1.0, enemy_speed=1.0, gunner_fire=1.0,
                   slug_speed=1.0, hole_growth=1.0, score=1.0)
VETERAN = Difficulty("veteran", "VETERAN", "3 ships, 2 hull. Bigger, faster waves. Score ×1.5",
                     lives=3, hull=2, wave_size=1.4, group_gap=0.8, enemy_speed=1.15, gunner_fire=1.5,
                     slug_speed=1.2, hole_growth=1.25, score=1.5)
EVENT_HORIZON = Difficulty("event_horizon", "EVENT HORIZON", "1 ship, 1 hull. No second chances. Score ×3",
                           lives=1, hull=1, wave_size=1.8, group_gap=0.6, enemy_speed=1.3, gunner_fire=2.0,
                           slug_speed=1.35, hole_growth=1.5, score=3.0)

LEVELS = (CADET, PILOT, VETERAN, EVENT_HORIZON)     # easiest first; the title's menu order
DEFAULT = PILOT


def by_key(key: str) -> Difficulty:
    """The level with this key; an unknown key gives Pilot."""
    for level in LEVELS:
        if level.key == key:
            return level
    return DEFAULT


def tuning_for(level: Difficulty, base: Tuning | None = None) -> Tuning:
    """A copy of base (or a fresh Tuning) set up for this level."""
    base = base or Tuning()
    return dataclasses.replace(
        base, difficulty=level.key, lives=level.lives, hull=level.hull,
        extra_life_every=int(round(Tuning.extra_life_every * level.score)),   # from the default, so it never compounds
        wave_size_scale=level.wave_size, group_gap_scale=level.group_gap,
        enemy_speed_scale=level.enemy_speed, gunner_fire_scale=level.gunner_fire,
        slug_speed_scale=level.slug_speed, hole_growth_scale=level.hole_growth, score_scale=level.score)
