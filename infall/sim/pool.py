"""Fixed-size arrays for one kind of object (structure of arrays).

Slot i is in use when alive[i]. Systems update whole arrays at once with numpy, using
live() or boolean masks, instead of looping over objects in Python.
"""
from __future__ import annotations

import numpy as np


class Pool:
    def __init__(self, capacity: int):
        self.capacity = capacity
        self.alive = np.zeros(capacity, dtype=bool)
        self.pos = np.zeros((capacity, 2))         # (x, z) on the plane, world units
        self.vel = np.zeros((capacity, 2))
        self.prev_pos = np.zeros((capacity, 2))    # at the previous step, for drawing between steps
        self.angle = np.zeros(capacity)            # heading in radians: (cos, sin) = (x, z) direction
        self.prev_angle = np.zeros(capacity)
        self.radius = np.zeros(capacity)           # collision radius
        self.age = np.zeros(capacity)              # seconds since spawned
        self.life = np.full(capacity, np.inf)      # removed when age reaches this
        self.hp = np.zeros(capacity)
        self.kind = np.zeros(capacity, dtype=np.int16)
        self.flash = np.zeros(capacity)            # seconds of hit flash left
        # Free for each kind's behaviour to use (an enemy's phase, its clock, a target or direction)
        self.state = np.zeros(capacity, dtype=np.int16)
        self.timer = np.zeros(capacity)
        self.aux = np.zeros((capacity, 2))
        # The tides' strain on an enemy (sim/tear.py, 1/s); used only while Tuning.tear is on
        self.strain = np.zeros(capacity)

    def spawn(self, n: int, pos, vel=0.0, angle=0.0, radius=0.0, life=np.inf, hp=0.0, kind=0,
              state=0, timer=0.0, aux=0.0) -> np.ndarray:
        """Take up to n free slots and fill them; returns their indices (fewer if full)."""
        idx = np.flatnonzero(~self.alive)[:n]
        k = idx.size
        if k == 0:
            return idx
        self.alive[idx] = True
        self.pos[idx] = np.broadcast_to(pos, (n, 2))[:k]
        self.vel[idx] = np.broadcast_to(vel, (n, 2))[:k]
        self.prev_pos[idx] = self.pos[idx]
        self.angle[idx] = np.broadcast_to(angle, (n,))[:k]
        self.prev_angle[idx] = self.angle[idx]
        self.radius[idx] = np.broadcast_to(radius, (n,))[:k]
        self.age[idx] = 0.0
        self.life[idx] = np.broadcast_to(life, (n,))[:k]
        self.hp[idx] = np.broadcast_to(hp, (n,))[:k]
        self.kind[idx] = np.broadcast_to(kind, (n,))[:k]
        self.flash[idx] = 0.0
        self.state[idx] = np.broadcast_to(state, (n,))[:k]
        self.timer[idx] = np.broadcast_to(timer, (n,))[:k]
        self.aux[idx] = np.broadcast_to(aux, (n, 2))[:k]
        self.strain[idx] = 0.0
        return idx

    def kill(self, idx) -> None:
        self.alive[idx] = False

    def live(self) -> np.ndarray:
        return np.flatnonzero(self.alive)

    def count(self) -> int:
        return int(np.count_nonzero(self.alive))

    def remember(self) -> None:
        """Keep this step's positions and headings before the next step moves them."""
        self.prev_pos[:] = self.pos
        self.prev_angle[:] = self.angle
