"""Which circles touch: the player's shots against enemies, and enemies and their shots against the ship.

A plain test of every pair. At the counts the game reaches (tens of shots against tens of
enemies) it takes about 0.1 ms a step. With 1,024 shots against 128 enemies it would take
about 2 ms (measured 06-12-2026), and that is when a grid would start to pay off.
"""
from __future__ import annotations

import numpy as np

_EMPTY = np.zeros(0, dtype=np.intp)


def pairs(a_pos: np.ndarray, a_rad: np.ndarray, b_pos: np.ndarray, b_rad: np.ndarray
          ) -> tuple[np.ndarray, np.ndarray]:
    """Every (i, j) where circle i of a overlaps circle j of b, sorted by i, then j.

    Circles overlap when the distance between their centres is less than the sum of their radii.
    """
    if len(a_pos) == 0 or len(b_pos) == 0:
        return _EMPTY, _EMPTY
    d = a_pos[:, None, :] - b_pos[None, :, :]
    reach = a_rad[:, None] + b_rad[None, :]
    hit = np.einsum("ijk,ijk->ij", d, d) < reach * reach
    i, j = np.nonzero(hit)
    return i, j


def nearest_per_a(i: np.ndarray, j: np.ndarray, a_pos: np.ndarray, b_pos: np.ndarray
                  ) -> tuple[np.ndarray, np.ndarray]:
    """From pairs(), keep one b for each a: the nearest (on a tie, the lower j). Sorted by i."""
    if i.size == 0:
        return i, j
    d = a_pos[i] - b_pos[j]
    dist2 = np.einsum("ij,ij->i", d, d)
    order = np.lexsort((j, dist2, i))          # by i, then distance, then j
    i, j = i[order], j[order]
    first = np.ones(i.size, dtype=bool)
    first[1:] = i[1:] != i[:-1]
    return i[first], j[first]
