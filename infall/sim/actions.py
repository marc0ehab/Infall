"""What the player asks for in one simulation step. The simulation reads nothing else.

Input devices, scripted test runs and (later) replays all produce Actions. Directions are
already on the plane, in world axes (x east, z south), so the simulation never needs to know
where the camera is.
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass
class Actions:
    move: tuple[float, float] = (0.0, 0.0)   # thrust direction on the plane, length 0..1
    aim: tuple[float, float] | None = None   # unit direction to shoot in; None keeps the last one
    fire: bool = False
    boost: bool = False
    pick: int | None = None                  # between sectors: the upgrade chosen, its place in World.offers
    weapon: bool = False                     # the second weapon's button, held. The world acts on its press
                                             # (held now, not the step before), so holding it spends one charge


NOTHING = Actions()
