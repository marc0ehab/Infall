"""The campaign: four sectors of waves around the one hole, then a win, or endless.

A run in the campaign (Tuning.campaign, on by default) fights its waves in sectors of
WAVES_PER_SECTOR. Each sector brings its own hazard around the same hole, and its last wave
closes it: brutes, as the waves' every-fifth-wave rule gives, or a boss. Clearing the fourth
sector wins the run (the title's CAMPAIGN mode). With Tuning.endless on (its ENDLESS mode) the
sectors come round again instead, endlessly, while the waves keep climbing; a run started past
the fourth sector (--sector 5) is endless either way. The hole is the same all run and grows
with the run's wave count, as in the classic game. (docs/plans/phase-3.md)

Everything here is worked out from a wave number, so the campaign adds no state to World:
director.wave is the wave being fought, or the next one between waves.

Tuning.campaign = False is the classic game, the endless waves of phases 1 and 2, kept step for
step as they were: the tools' --classic runs repeat their recorded figures.

    sectors.number_of(7)    # 2: wave 7 is in the run's second sector
    sectors.sector_of(7)    # DEBRIS
    sectors.first_wave(3)   # 11: --sector 3 starts here
"""
from __future__ import annotations

from dataclasses import dataclass

from .kinds import ENEMY_NAMES, GIANT, ORBITER, SHADE


@dataclass(frozen=True)
class Sector:
    key: str                  # never changes meaning: tests and tools name sectors by it
    name: str                 # what the banners and the HUD show
    boss: int | None = None   # the enemy kind that closes the sector in place of the brutes (kinds.BOSS_KINDS)


QUIET = Sector("quiet", "THE QUIET HOLE")
DEBRIS = Sector("debris", "THE DEBRIS BELT", boss=ORBITER)
PULSAR = Sector("pulsar", "THE PULSAR", boss=SHADE)
COMPANION = Sector("companion", "THE COMPANION", boss=GIANT)
SECTORS = (QUIET, DEBRIS, PULSAR, COMPANION)     # the campaign's order; endless goes round them again
BOSS_NAMES = tuple(ENEMY_NAMES[s.boss] for s in SECTORS if s.boss is not None)   # the campaign's bosses, in order
                                                                                   # (python -m infall --boss NAME)

WAVES_PER_SECTOR = 5    # a proposal the user judges in play. With 5, each sector's last wave is also a
                        # brute wave (waves.BRUTE_EVERY), so sector 1 is the classic game's waves 1-5
SECTOR_BREAK = 6.0      # seconds from a sector's last wave being cleared to the next sector's first wave


def number_of(wave: int) -> int:
    """The run's sector number for a wave: 1 for waves 1-5, 2 for 6-10, and so on. From 5 on, it is
    endless."""
    return (max(1, int(wave)) - 1) // WAVES_PER_SECTOR + 1


def sector_of(wave: int) -> Sector:
    """The sector a wave is fought in."""
    return at(number_of(wave))


def at(number: int) -> Sector:
    """The sector with this run number: SECTORS in turn, round and round."""
    return SECTORS[(max(1, int(number)) - 1) % len(SECTORS)]


def wave_in_sector(wave: int) -> int:
    """1 for a sector's first wave, up to WAVES_PER_SECTOR for its last."""
    return (max(1, int(wave)) - 1) % WAVES_PER_SECTOR + 1


def first_wave(number: int) -> int:
    """The first wave of the sector with this run number."""
    return (max(1, int(number)) - 1) * WAVES_PER_SECTOR + 1


def closes_sector(wave: int) -> bool:
    """Whether this wave is its sector's last."""
    return wave_in_sector(wave) == WAVES_PER_SECTOR


def endless(number: int) -> bool:
    """Whether the sector with this run number comes after the campaign's four."""
    return int(number) > len(SECTORS)


def label(number: int) -> str:
    """What the screens call the sector with this run number: SECTOR 1 to SECTOR 4, then ENDLESS."""
    return "ENDLESS" if endless(number) else f"SECTOR {int(number)}"


def wins(tuning, number: int) -> bool:
    """Whether clearing the sector with this run number wins the run: the campaign's last, unless
    the run is endless (Tuning.endless). A run started past it never clears it, so it goes on."""
    return tuning.campaign and not tuning.endless and int(number) == len(SECTORS)


def boss_of(wave: int) -> int | None:
    """The boss that closes the campaign's sector with this wave, if it is the sector's last wave and
    the sector has one; None otherwise. The classic game has none (World asks only in the campaign)."""
    return sector_of(wave).boss if closes_sector(wave) else None


def sector_of_boss(name: str) -> int:
    """The number of the campaign's sector that a boss (one of BOSS_NAMES) closes: where
    python -m infall --boss NAME starts every run, at that sector's last wave (Tuning.start_at_boss)."""
    for number, sector in enumerate(SECTORS, 1):
        if sector.boss is not None and ENEMY_NAMES[sector.boss] == name:
            return number
    raise ValueError(f"no sector of the campaign has a boss called {name!r}")


def counts_for_best(tuning) -> bool:
    """Whether a run with this Tuning may set a best score: not one started past the first sector
    (python -m infall --sector N) or at a boss (Tuning.start_at_boss, --boss), which skipped part of
    the run, nor one that starts with a second weapon (Tuning.weapon, --weapon), which a run has to
    earn, nor one with a rule's switch on (Tuning.tear or Tuning.heat, --tear or --heat). The classic
    game has no sectors."""
    if tuning.tear or tuning.heat:
        return False
    return tuning.weapon is None and (not tuning.campaign or (tuning.start_sector <= 1 and not tuning.start_at_boss))
