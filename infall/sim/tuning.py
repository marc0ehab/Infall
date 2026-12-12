"""Every number that sets how the game plays, in one place, so the grey-box can change them live.

Units are world units (u) and seconds. The hole starts with a Schwarzschild radius r_s of
1 u and can grow. The play plane is (x, z): x points east (screen right with the north-up
camera) and z points south (screen down), so north is -z.
"""
from __future__ import annotations

from dataclasses import dataclass

STEP_RATE = 120          # simulation steps per second (fixed)
DT = 1.0 / STEP_RATE

# Flight models the grey-box can switch between (proposals; the user judges them in play)
NEWTONIAN = "newtonian"  # no drag: real orbits and slingshots, harder to steer
ARCADE = "arcade"        # drag toward standing still: easy to steer, the hole is a current
ORBITAL = "orbital"      # drag toward the local circular orbit: let go and you settle into orbit
FLIGHT_MODELS = (ORBITAL, ARCADE, NEWTONIAN)


@dataclass
class Tuning:
    # The hole
    rs: float = 1.0                  # Schwarzschild radius at the start
    light_speed: float = 90.0        # the game's c in u/s; gravity is GM = c^2 r_s / 2
    gravity_scale: float = 1.0       # 0 turns gravity off (for tests)
    swallow_factor: float = 1.5      # anything closer than this x r_s is swallowed
    near_factor: float = 6.0         # closer than this x r_s, bodies move in substeps
    substeps: int = 8
    feed_growth: float = 0.0         # r_s gained per enemy swallowed (a proposal; off; sandbox only for now)
    hole_growth_rate: float = 0.2    # r_s per second while the hole grows between waves

    # The arena: a soft wall pushes the player back inside
    arena_radius: float = 60.0
    wall_push: float = 40.0          # u/s^2 for each u past the wall

    # The player's ship
    flight: str = ORBITAL
    thrust: float = 45.0             # u/s^2
    boost_thrust: float = 110.0
    arcade_drag: float = 1.2         # per second
    orbital_drag: float = 0.8        # per second
    orbital_assist_min: float = 4.0  # x r_s: no orbit assist closer than this
    ship_radius: float = 1.0
    hull: int = 3
    invulnerable_time: float = 1.5
    respawn_time: float = 1.5
    respawn_radius: float = 40.0

    # Shots
    fire_interval: float = 0.09
    shot_speed: float = 80.0
    shot_life: float = 1.6
    shot_radius: float = 0.35
    shot_gravity: float = 1.0        # 1 = shots fall like everything else

    # Enemies: how each kind flies and what it's worth is in sim/enemies.py (STATS)
    enemy_cap: int = 128
    bullet_gravity: float = 1.0      # 1 = enemy shots fall like everything else

    # The run: waves, lives and score
    waves: bool = True               # False is the sandbox: no waves, and the hole keeps the size you set
    lives: int = 3
    extra_life_every: int = 25_000   # points
    chain_per_level: int = 8         # kills in a row without being hit for each step up of the multiplier
    max_multiplier: int = 5
    swallow_bonus: float = 1.5       # an enemy lured into the hole scores this x its kill score
    wave_clear_bonus: int = 250      # x the wave number
    invincible: bool = False         # the hull takes no damage (tests and demos); the hole still swallows

    # The campaign (sim/sectors.py): the waves come in sectors, each with its own hazard, and clearing
    # the fourth wins the run. False is the classic game, the endless waves of phases 1 and 2, kept
    # step for step.
    campaign: bool = True
    start_sector: int = 1            # the run starts at this sector's first wave (python -m infall --sector N)
    start_at_boss: bool = False      # ...or at its last wave, its boss's, with the sector's hazard laid out all the
                                     # same (python -m infall --boss NAME); such a run sets no best score
    endless: bool = False            # the title's ENDLESS mode: past the fourth sector the sectors come round
                                     # again, with no win (sectors.wins)
    weapon: str | None = None        # a second weapon the run starts with (weapons.KEYS), its charges full, for
                                     # tools and demos (python -m infall --weapon); such a run sets no best score
    # Phase 4's two rules, each behind a switch that stays off until the user turns it on. Each acts only
    # in the campaign; a run with either on sets no best score (python -m infall --tear, --heat).
    tear: bool = False               # the tides tear apart an enemy that skims a hole (sim/tear.py)
    heat: bool = False               # a bright flare burns the enemies near the hole (sim/flares.py)

    # Difficulty: sim/difficulty.py sets these, with lives, hull and extra_life_every. 1 is Pilot,
    # the game as first tuned.
    difficulty: str = "pilot"        # which level (difficulty.LEVELS) these came from
    wave_size_scale: float = 1.0     # x each wave's threat budget
    group_gap_scale: float = 1.0     # x the seconds between a wave's groups
    enemy_speed_scale: float = 1.0   # x drone, dart and brute engines and the dart's cruise speeds
    gunner_fire_scale: float = 1.0   # x how often gunners fire
    slug_speed_scale: float = 1.0    # x how fast slugs fly
    hole_growth_scale: float = 1.0   # x how much the hole grows per wave (the 2.5x cap stays)
    score_scale: float = 1.0         # x every score

    # Particles (sparks, exhaust); they feel gravity too
    particle_cap: int = 8192
