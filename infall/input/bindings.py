"""Screen-relative input to plane-relative Actions.

Screen directions become plane directions through the camera's ground axes (screen right and
screen up laid flat on the plane). With the north-up camera those are simply east (+x) and
north (-z). Mouse aim is the direction from the ship to the plane point under the cursor.
"""
from __future__ import annotations

import math

from ..sim.actions import Actions
from .devices import RawInput


def on_plane(screen: tuple[float, float], ground_right, ground_up) -> tuple[float, float]:
    sx, sy = screen
    return (sx * ground_right[0] + sy * ground_up[0], sx * ground_right[1] + sy * ground_up[1])


def to_actions(raw: RawInput, ground_right, ground_up, ship_pos, aim_point) -> Actions:
    """aim_point: the plane point under the mouse (world units), or None."""
    aim = None
    if raw.aim_stick is not None:
        aim = on_plane(raw.aim_stick, ground_right, ground_up)
    elif aim_point is not None:
        dx, dz = aim_point[0] - float(ship_pos[0]), aim_point[1] - float(ship_pos[1])
        if math.hypot(dx, dz) > 0.5:
            aim = (dx, dz)
    return Actions(move=on_plane(raw.move, ground_right, ground_up), aim=aim, fire=raw.fire, boost=raw.boost,
                   weapon=raw.weapon)
