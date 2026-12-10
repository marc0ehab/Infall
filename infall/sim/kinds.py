"""Ids shared by the simulation, the wave director and the renderer.

They are stored in Pool.kind and Pool.state, so an id must never change meaning: add new ones
at the end.
"""
from __future__ import annotations

# Enemies (Pool.kind in World.enemies)
DRONE = 0     # chases the ship with weak engines, so it is easy to lure into the hole
DART = 1      # keeps its distance, winds up, then dashes at the ship
GUNNER = 2    # holds a circular orbit and fires slow shots that fall around the hole
BRUTE = 3     # big and tough, and rams; the player's shots push it, so it can be shoved into the hole
ENEMY_KINDS = (DRONE, DART, GUNNER, BRUTE)     # the waves' kinds
# Bosses (phase 3): each closes a sector in place of the brutes (sectors.Sector.boss)
ORBITER = 4   # sector 2's: holds an orbit above the innermost stable one; hits knock it lower until it falls in
GIANT = 5     # sector 4's: a hulk on a long orbit; tides tear its armour off, baring the core you shoot
SHADE = 6     # sector 3's: hides from the pulsar's beam in the hole's shadow; only the light strips its shield
BOSS_KINDS = (ORBITER, GIANT, SHADE)
ALL_ENEMY_KINDS = ENEMY_KINDS + BOSS_KINDS
ENEMY_NAMES = {DRONE: "drone", DART: "dart", GUNNER: "gunner", BRUTE: "brute", ORBITER: "orbiter", GIANT: "giant",
               SHADE: "shade"}

# Enemy shots (Pool.kind in World.bullets)
SLUG = 0      # the gunner's slow shot
BULLET_KINDS = (SLUG,)

# Rocks (Pool.kind in World.rocks): the debris belt of sector 2 (debris.py)
ROCK_BIG = 0      # breaks into smaller rocks
ROCK_SMALL = 1    # shatters
ROCK_KINDS = (ROCK_BIG, ROCK_SMALL)

# A boss's phases, the "boss" event's value
BOSS_ARRIVES = 0  # it has come in
BOSS_FALLS = 1    # it is beaten (the Orbiter: knocked below the innermost stable orbit, so it falls in;
                  # the Giant: its core is shot through, and World raises this just before its kill)

# The pulsar's beam (beam.py), sector 3's hazard: the "beam" event's value
BEAM_WARNS = 0    # its warning lines are up: a sweep is coming
BEAM_SWEEPS = 1   # the sweep has begun

# The Shade's shield (bosses.py): the "shield" event's value
SHIELD_DOWN = 0   # a sweep caught it out of the hole's shadow and burned its shield off: shots hurt it now
SHIELD_UP = 1     # its shield is back

# The campaign's win (World._win): the "won" event's value
WON_WAITING = 0   # no ship was out: the last one was lost and the next not yet in, so none jumps clear
WON_JUMPED = 1    # the ship jumped clear and left the world

# The second weapon (World._use_weapon, weapons.py): the "weapon" event's value
WEAPON_PULSE = 0    # the shove pulse burst, at the ship
WEAPON_LANCE = 1    # the light-path lance fired, at the ship
WEAPON_CHARGED = 2  # a spent charge came back
WEAPON_EMPTY = 3    # the button was pressed with no charge ready: the dry click

# A dart's behaviour states (Pool.state). The renderer draws a warning line during the wind-up.
# During DART_WINDUP and DART_DASH, Pool.aux holds the dart's unit dash direction (x, z).
DART_CRUISE, DART_WINDUP, DART_DASH, DART_RECOVER = 0, 1, 2, 3
